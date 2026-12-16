"""Lower CPU-owner optimizer calculations independently of collective boundaries."""
from __future__ import annotations

from bisect import bisect_left
from typing import Any, Callable, Mapping, Sequence

from ...core.graph import Lane, TaskContext
from ..state.layout import BucketLayout
from ..state.optimizer_buckets import CpuOptimizerBucket


def respect_publication_order(
    groups: tuple[CpuOptimizerBucket, ...],
    reduction_orders: Mapping[str, int], publication_orders: Sequence[int],
) -> tuple[CpuOptimizerBucket, ...]:
    """A work bucket cannot make an early publication wait on a later collective."""
    if not groups or max(reduction_orders.values()) < min(publication_orders):
        return groups
    boundaries = sorted(publication_orders)
    phases = {source: bisect_left(boundaries, order) for source, order in reduction_orders.items()}
    by_phase: dict[int, list[CpuOptimizerBucket]] = {}
    for work in groups:
        keys_by_phase: dict[int, list[str]] = {}
        for region, source in zip(work.regions, work.sources):
            keys_by_phase.setdefault(phases[source], []).append(region.key)
        for phase, keys in keys_by_phase.items():
            part = (work if len(keys_by_phase) == 1 else
                    work.subset(keys, id=f"{work.id}/part{phase}"))
            by_phase.setdefault(phase, []).append(part)
    # Window predecessors must also be ready before each group's publication.
    return tuple(work for phase in sorted(by_phase) for work in by_phase[phase])


def lower_cpu_update(
    view: BucketLayout | CpuOptimizerBucket, *, store: Any, add: Callable[..., str],
    prefix: str, has_transform: bool, ready: Sequence[str], commit: Sequence[str],
    acceptance_id: str | None, cleanup: list[str],
) -> str:
    def prepare(ctx: TaskContext) -> Any:
        coefficient = ctx.get(acceptance_id) if acceptance_id is not None else 1.0
        return store.prepare_cpu_update(view, coefficient, ctx=ctx)

    # Start ready Muon transfers early even when a single CPU worker also
    # has fused AdamW work queued. Both algorithms keep independent edges.
    priority = 1 if isinstance(view, CpuOptimizerBucket) else 0
    source = add(f"{prefix}/cpu_prepare", Lane.CPU, prepare, ready, priority=priority)
    retire = ()
    if has_transform:
        loaded = add(f"{prefix}/transform_load", Lane.H2D,
            lambda ctx, src=source: store.load_cpu_transform(ctx.get(src), ctx), (source,))
        computed = add(f"{prefix}/transform_compute", Lane.AUX_COMPUTE,
            lambda ctx: store.compute_cpu_transform(ctx.get(loaded), ctx, bucket=view), (loaded,))
        source = add(f"{prefix}/transform_copy", Lane.D2H,
            lambda ctx: store.copy_cpu_transform(ctx.get(computed), ctx), (computed,))
        retired = add(f"{prefix}/transform_retire", Lane.CPU,
            lambda ctx: store.retire_cpu_transform(ctx.get(source)), (source,), priority=20)
        cleanup.append(retired)
        retire = (retired,)
    return add(f"{prefix}/cpu_apply", Lane.CPU,
        lambda ctx: store.apply_cpu_update(ctx.get(source), ctx=ctx, bucket=view),
        (source, *retire, *commit))


def lower_cpu_optimizer_work(
    groups: Sequence[CpuOptimizerBucket], *, store: Any, add: Callable[..., str],
    phase: str, reductions: Mapping[str, str], acceptance_id: str | None,
    reader_releases: Mapping[str, Sequence[str]], commit_dependencies: Sequence[str],
    window: int, version: Callable[[TaskContext], int], cleanup: list[str],
) -> dict[str, list[str]]:
    """Join independent owner updates only at each source bucket's publication."""
    by_source: dict[str, list[str]] = {}
    applies_by_kind: dict[str, list[str]] = {}
    accepted = (acceptance_id,) if acceptance_id is not None else ()
    for work in groups:
        previous = applies_by_kind.setdefault(work.kind, [])
        # Muon owns its host output until CPU apply. Publication has a separate
        # window and can wait on other algorithms updating the same weight buffer.
        slot = (previous[-window],) if len(previous) >= window else ()
        ready = (phase, *(reductions[source] for source in work.source_buckets), *accepted, *slot)
        commit = (*(reader for key in work.keys for reader in reader_releases[key]), *commit_dependencies)
        prefix = f"optimizer_work/{work.id}"
        if work.route == "direct":
            def apply(ctx: TaskContext, work=work) -> int:
                coefficient = ctx.get(acceptance_id) if acceptance_id is not None else 1.0
                return store.apply_cpu_adamw(work, version(ctx), coefficient, ctx)

            applied = add(f"{prefix}/adamw_apply", Lane.CPU, apply, (*ready, *commit))
        elif work.route == "transform":
            applied = lower_cpu_update(work, store=store, add=add, prefix=prefix, has_transform=True,
                                       ready=ready, commit=commit, acceptance_id=acceptance_id, cleanup=cleanup)
        else:
            raise ValueError(f"Unknown CPU optimizer work route {work.route!r}")
        previous.append(applied)
        for source in work.source_buckets:
            by_source.setdefault(source, []).append(applied)
    return by_source
