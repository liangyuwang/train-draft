"""Shared lowering of owner-sharded optimizer and publication work.

This compiler appends ordinary tasks to an existing training graph. It never
runs a nested executor, initializes a process group, or imports PyTorch while
compiling. The same lowering is used by a local block sequence and by PP stages.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, Sequence

from ..core.communication import CommunicationCall
from ..runtime.distributed import Communicator
from ..runtime.weights import Residency
from ..core.graph import Lane, Task, TaskContext, TaskGraph
from .state import ParameterStore


class UpdateConfig(Protocol):
    optimizer_window: int
    check_finite: bool
    max_grad_norm: float | None


@dataclass(frozen=True)
class _Settings:
    optimizer_window: int
    check_finite: bool
    max_grad_norm: float | None

    @classmethod
    def snapshot(cls, config: UpdateConfig) -> _Settings:
        window = config.optimizer_window
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError("Optimizer window must be a positive integer")
        if not isinstance(config.check_finite, bool):
            raise ValueError("check_finite must be a bool")
        maximum = config.max_grad_norm
        if maximum is not None and (
            isinstance(maximum, bool) or not isinstance(maximum, (int, float))
            or not math.isfinite(maximum) or maximum <= 0
        ):
            raise ValueError("Gradient norm bound must be positive and finite")
        return cls(window, config.check_finite, maximum)


@dataclass(frozen=True)
class UpdateGraphPlan:
    commits: tuple[str, ...]
    cleanup: tuple[str, ...]
    manifest: tuple[CommunicationCall, ...]
    reduction_ids: Mapping[str, str]
    publication_ids: Mapping[str, str]
    statistics_id: str | None
    acceptance_id: str | None


def _task_ids(values: Sequence[str], label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{label} must be a sequence of task ids")
    result = tuple(values)
    if any(not isinstance(value, str) or not value for value in result):
        raise ValueError(f"{label} must contain nonempty task ids")
    return tuple(dict.fromkeys(result))


class UpdateGraphBuilder:
    """Compile reduction, offloaded updates and replica publication together.

    ``last_backward`` names the *last contribution* for each local parameter,
    including every repeated/shared use. ``reader_releases`` must cover all
    leases for the old version. Commit dependencies may add a PP version fence
    without unnecessarily delaying optimizer-state prefetch or speculative GPU
    work. Reduction dependencies can add a shared prerequisite when required.

    A caller integrating P2P and collectives supplies globally agreed order IDs
    under ``reduce/{key}``, ``statistics`` and ``publish/{key}``. Otherwise the
    default ordering is all reductions, optional statistics, then publications.
    Only local keys (and statistics when enabled) need custom entries. Keys are
    processed in the supplied order to bound optimizer/publication windows;
    custom communication order must be compatible with those slot lifetimes.

    This compiler uses SUM and counts only owner gradients in global statistics.
    Loss normalization and choosing actual replica groups remain caller duties.
    """

    def __init__(
        self, store: ParameterStore, keys: Sequence[str], parameter_order: Sequence[str],
        config: UpdateConfig, communicator: Communicator | None,
        parameter_groups: Mapping[str, str], version: int, *, prefix: str = "step0",
        communication_orders: Mapping[str, int] | None = None,
    ) -> None:
        self.store = store
        if isinstance(keys, (str, bytes)) or isinstance(parameter_order, (str, bytes)):
            raise ValueError("Parameter orders must be sequences of keys")
        self.keys = tuple(keys)
        self.parameter_order = tuple(parameter_order)
        if any(not isinstance(key, str) or not key for key in (*self.keys, *self.parameter_order)):
            raise ValueError("Parameter keys must be nonempty strings")
        if len(set(self.keys)) != len(self.keys) or len(set(self.parameter_order)) != len(self.parameter_order):
            raise ValueError("Parameter orders must contain unique keys")
        if set(self.keys) - set(self.parameter_order) or set(self.keys) - set(store.entries):
            raise ValueError("Every local key must exist in the store and global parameter order")
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError("Version must be a nonnegative integer")
        if not isinstance(prefix, str) or not prefix or prefix.endswith("/"):
            raise ValueError("Task prefix must be nonempty and must not end with '/'")
        self.settings = _Settings.snapshot(config)
        self.communicator = communicator
        self.parameter_groups = MappingProxyType(dict(parameter_groups))
        self.version = version
        self.prefix = prefix
        index = {key: position for position, key in enumerate(self.parameter_order)}
        required = [token for key in self.keys for token in (f"reduce/{key}", f"publish/{key}")]
        if self.settings.check_finite or self.settings.max_grad_norm is not None:
            required.append("statistics")
        if communication_orders is None:
            orders = {
                **{f"reduce/{key}": index[key] for key in self.keys},
                **{f"publish/{key}": len(index) + 1 + index[key] for key in self.keys},
                "statistics": len(index),
            }
        else:
            orders = dict(communication_orders)
            if set(required) - orders.keys():
                raise ValueError(f"Missing communication orders: {sorted(set(required) - orders.keys())}")
        values = [orders[token] for token in required]
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
            raise ValueError("Communication orders must be nonnegative integers")
        if len(set(values)) != len(values):
            raise ValueError("Local communication order IDs must be unique")
        self.orders = MappingProxyType(orders)
        local_publications = set()
        for key in self.keys:
            owner = store.entries[key].spec.owner_rank
            if communicator is None:
                if owner != store.rank:
                    raise ValueError("Remote owners require a communicator")
                local_publications.add(key)
            else:
                if key not in self.parameter_groups:
                    raise ValueError(f"Missing replica group for {key}")
                group, _ = communicator.groups.resolve(self.parameter_groups[key])
                if store.rank not in group.ranks or owner not in group.ranks:
                    raise ValueError(f"Parameter {key} owner and local rank must belong to its replica group")
                if len(group.ranks) == 1:
                    local_publications.add(key)
        self.local_publications = frozenset(local_publications)

    def build(
        self, graph: TaskGraph, *, begin_id: str, last_backward: Mapping[str, str],
        reader_releases: Mapping[str, Sequence[str]],
        commit_dependencies: Sequence[str] = (), reduction_dependencies: Sequence[str] = (),
    ) -> UpdateGraphPlan:
        """Append a validated update subgraph; do not mutate ``graph`` on failure."""
        commit_dependencies = _task_ids(commit_dependencies, "Commit dependencies")
        reduction_dependencies = _task_ids(reduction_dependencies, "Reduction dependencies")
        releases: dict[str, tuple[str, ...]] = {}
        external = [begin_id, *commit_dependencies, *reduction_dependencies]
        for key in self.keys:
            if key not in last_backward or key not in reader_releases:
                raise ValueError(f"Missing last-use metadata for {key}")
            releases[key] = _task_ids(reader_releases[key], f"Readers for {key}")
            external.extend((last_backward[key], *releases[key]))
        external_ids = _task_ids(external, "External dependencies")
        if set(external_ids) - graph.tasks.keys():
            raise ValueError(f"Unknown update dependency tasks: {sorted(set(external_ids) - graph.tasks.keys())}")
        pending = TaskGraph()

        def add(
            name: str, lane: Lane, action: Callable[[TaskContext], Any],
            dependencies: Sequence[str] = (), *, order: int | None = None, priority: int = 0,
        ) -> str:
            task_id = f"{self.prefix}/{name}"
            pending.add(Task(task_id, lane, action, tuple(dict.fromkeys(dependencies)), priority,
                             communication_order=order))
            return task_id

        manifest: list[CommunicationCall] = []
        reductions: dict[str, str] = {}
        publications: dict[str, str] = {}
        cleanup: list[str] = []
        for key in self.keys:
            entry = self.store.entries[key]

            def reduce(ctx: TaskContext, key: str = key) -> Any:
                gradient = self.store.gradient(key)
                if self.communicator is not None:
                    return self.communicator.reduce_to_owner(
                        ctx, gradient, group=self.parameter_groups[key],
                        owner=self.store.entries[key].spec.owner_rank,
                    )
                return gradient

            order = self.orders[f"reduce/{key}"]
            reductions[key] = add(f"reduce/{key}", Lane.COMM, reduce,
                                  (last_backward[key], *reduction_dependencies), order=order)
            if self.communicator is not None:
                manifest.append(CommunicationCall(order, self.parameter_groups[key], "reduce",
                    tuple(entry.gradient.shape), "float32", root=entry.spec.owner_rank))

        norm_id: str | None = None
        acceptance_id: str | None = None
        if self.settings.check_finite or self.settings.max_grad_norm is not None:
            def statistics(ctx: TaskContext) -> Any:
                import torch

                values = torch.zeros(2, dtype=torch.float64, device=self.store.device)
                for key in self.keys:
                    entry = self.store.entries[key]
                    if entry.spec.owner_rank == self.store.rank:
                        values[0].add_(torch.linalg.vector_norm(entry.gradient, dtype=torch.float64).square())
                        values[1].add_((~torch.isfinite(entry.gradient)).any().to(torch.float64))
                return values

            stats = add("gradient_statistics", Lane.COMPUTE, statistics,
                        (begin_id, *reductions.values(), *reduction_dependencies))

            def reduce_statistics(ctx: TaskContext) -> Any:
                value = ctx.get(stats)
                return self.communicator.all_reduce(ctx, value) if self.communicator else value

            norm_id = add("global_statistics", Lane.COMM, reduce_statistics, (stats,),
                          order=self.orders["statistics"])
            if self.communicator is not None:
                manifest.append(CommunicationCall(self.orders["statistics"], "world", "all_reduce_sum", (2,), "float64"))

            def copy_statistics(ctx: TaskContext, source: str = norm_id) -> Any:
                import torch

                host = torch.empty(2, dtype=torch.float64, pin_memory=self.store.device.type == "cuda")
                host.copy_(ctx.get(source), non_blocking=True)
                ctx.retain(host)
                return host

            host_stats = add("statistics_host", Lane.D2H, copy_statistics, (norm_id,))

            def accept(ctx: TaskContext) -> None:
                norm_square, bad = ctx.get(host_stats).tolist()
                if bad or not math.isfinite(norm_square):
                    raise FloatingPointError("Nonfinite global gradients; no CPU master update was committed")

            acceptance_id = add("accept_gradients", Lane.CPU, accept, (host_stats,))

        commits: list[str] = []
        for position, key in enumerate(self.keys):
            entry = self.store.entries[key]
            slot_deps = (
                (commits[position - self.settings.optimizer_window],)
                if position >= self.settings.optimizer_window else (begin_id,)
            )
            update_deps: tuple[str, ...] = slot_deps
            if entry.spec.owner_rank == self.store.rank:
                staged = add(f"optimizer/{key}/stage", Lane.CPU,
                             lambda ctx, key=key: self.store.stage_optimizer(key), slot_deps)
                loaded = add(f"optimizer/{key}/load", Lane.H2D,
                             lambda ctx, source=staged: self.store.load_optimizer(ctx.get(source), ctx), (staged,))
                input_release = add(f"optimizer/{key}/input_release", Lane.CPU,
                                    lambda ctx, source=staged: ctx.get(source).release(),
                                    (loaded, staged), priority=20)
                cleanup.append(input_release)
                gpu_deps = [loaded, reductions[key]]
                if self.settings.max_grad_norm is not None and norm_id is not None:
                    gpu_deps.append(norm_id)

                def compute(ctx: TaskContext, key: str = key, source: str = loaded) -> Any:
                    if self.settings.max_grad_norm is not None:
                        import torch

                        coefficient = (
                            self.settings.max_grad_norm / (ctx.get(norm_id)[0].sqrt() + 1e-12)
                        ).clamp(max=1)
                        self.store.gradient(key).mul_(coefficient.to(torch.float32))
                    return self.store.compute_update(key, ctx.get(source), ctx)

                computed = add(f"optimizer/{key}/compute", Lane.OPTIMIZER, compute, gpu_deps)
                copied = add(f"optimizer/{key}/copy", Lane.D2H,
                             lambda ctx, source=computed: self.store.copy_update_to_cpu(ctx.get(source), ctx),
                             (computed, input_release))
                apply_deps = [copied, *releases[key], *commit_dependencies]
                if acceptance_id is not None:
                    apply_deps.append(acceptance_id)
                applied = add(f"optimizer/{key}/apply", Lane.CPU,
                              lambda ctx, source=copied: self.store.apply_update(ctx.get(source)), apply_deps)
                update_deps = (applied,)
            elif acceptance_id is not None:
                update_deps = (*slot_deps, acceptance_id)

            publication_deps = (*update_deps, *releases[key], *commit_dependencies)
            if key in self.local_publications and entry.spec.residency == Residency.STREAMED:
                committed = add(f"publish/{key}/commit", Lane.CPU,
                                lambda ctx, key=key: self.store.commit_local_publication(key, self.version + 1),
                                publication_deps)
                publications[key] = committed
                commits.append(committed)
                continue

            staged_pub = add(f"publish/{key}/stage", Lane.CPU,
                             lambda ctx, key=key: self.store.publication_stage(key, self.version + 1),
                             publication_deps)
            loaded_pub = add(f"publish/{key}/load", Lane.H2D,
                             lambda ctx, source=staged_pub: self.store.load_publication(ctx.get(source), ctx),
                             (staged_pub,))
            pub_release = add(f"publish/{key}/input_release", Lane.CPU,
                              lambda ctx, source=staged_pub: ctx.get(source).release(),
                              (staged_pub, loaded_pub), priority=20)
            cleanup.append(pub_release)

            if key in self.local_publications:
                committed = add(f"publish/{key}/commit", Lane.CPU,
                                lambda ctx, key=key, source=loaded_pub: self.store.commit_local_publication(
                                    key, self.version + 1, ctx.get(source)),
                                (loaded_pub, pub_release))
                publications[key] = committed
                commits.append(committed)
                continue

            def publish(ctx: TaskContext, key: str = key, source: str = loaded_pub) -> Any:
                tensor = ctx.get(source)
                if self.communicator is not None:
                    self.communicator.broadcast(ctx, tensor, group=self.parameter_groups[key],
                                                owner=self.store.entries[key].spec.owner_rank)
                return tensor

            order = self.orders[f"publish/{key}"]
            published = add(f"publish/{key}/broadcast", Lane.COMM, publish, (loaded_pub,), order=order)
            publications[key] = published
            if self.communicator is not None:
                manifest.append(CommunicationCall(order, self.parameter_groups[key], "broadcast",
                    tuple(entry.backing.shape), entry.spec.dtype, root=entry.spec.owner_rank))
            copied_pub = add(f"publish/{key}/copy", Lane.D2H,
                            lambda ctx, key=key, source=published: self.store.copy_publication_to_cpu(
                                key, self.version + 1, ctx.get(source), ctx),
                            (published, pub_release))
            commits.append(add(f"publish/{key}/commit", Lane.CPU,
                               lambda ctx, source=copied_pub: self.store.commit_publication(ctx.get(source)),
                               (copied_pub,)))

        combined = graph.copy()
        for task in pending.tasks.values():
            combined.add(task)
        combined.validate()
        for task in pending.tasks.values():
            graph.add(task)
        return UpdateGraphPlan(
            tuple(commits), tuple(cleanup), tuple(sorted(manifest, key=lambda call: call.order)),
            MappingProxyType(reductions), MappingProxyType(publications), norm_id, acceptance_id,
        )
