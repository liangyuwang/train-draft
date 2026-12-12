"""Owner-local optimizer work planning over the registered parameter views."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace

from ..optimizers.config import OptimizerConfig
from ..optimizers.registry import builtin_calculation, get_optimizer
from .layout import DEFAULT_OPTIMIZER_GROUP_BYTES, BucketLayout, ParameterRegion


@dataclass(frozen=True)
class CpuOptimizerBucket:
    """Compact scratch geometry plus the source of each reduced gradient."""

    id: str
    kind: str
    replicated: bool
    regions: tuple[ParameterRegion, ...]
    sources: tuple[str, ...]

    @classmethod
    def pack(cls, id: str, kind: str, replicated: bool,
             items: Iterable[tuple[str, ParameterRegion]]) -> CpuOptimizerBucket:
        regions, sources = [], []
        offset = 0
        for source, region in items:
            regions.append(replace(region, offset_elements=offset))
            sources.append(source)
            offset += region.numel
        return cls(id, kind, replicated, tuple(regions), tuple(sources))

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(region.key for region in self.regions)

    @property
    def source_buckets(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.sources))

    @property
    def numel(self) -> int:
        last = self.regions[-1]
        return last.offset_elements + last.numel

    def subset(self, keys: Iterable[str], *, id: str) -> CpuOptimizerBucket:
        selected = set(keys)
        return self.pack(id, self.kind, self.replicated,
                         ((source, region) for source, region in zip(self.sources, self.regions)
                          if region.key in selected))


def _work_chunks(items: list[tuple[str, ParameterRegion]], target_bytes: int) -> Iterator[list]:
    start, size = 0, 0
    for index, (_, region) in enumerate(items):
        width = 4 * region.numel
        if size and size + width > target_bytes:
            yield items[start:index]
            start, size = index, 0
        size += width
    yield items[start:]


def plan_cpu_optimizer_work(
    buckets: Iterable[BucketLayout], rank: int, config_for_key: Callable[[str], OptimizerConfig | None],
    *, compiled: bool = False, target_bytes: int = DEFAULT_OPTIMIZER_GROUP_BYTES,
    muon_target_bytes: int | None = None,
) -> tuple[CpuOptimizerBucket, ...]:
    """Group complete FP32 owner updates within one replica and stage domain."""
    if compiled:
        return ()
    domains: dict[tuple, list[tuple[str, ParameterRegion]]] = {}
    eligible: dict[str, bool] = {}
    for bucket in buckets:
        if (rank not in bucket.owner_ranks or bucket.optimizer_unit is not None or
                not (bucket.gradient_residency == "cpu" or bucket.host_gradient_reduction) or
                (bucket.master_weight_residency, bucket.optimizer_state_residency) != ("cpu", "cpu")):
            continue
        kinds = []
        for key in bucket.keys:
            config = config_for_key(key)
            if config is None:
                break
            kind = config.kind
            if kind not in eligible:
                rule = builtin_calculation(kind, commit=True)
                eligible[kind] = rule is not None and get_optimizer(config) is rule.algorithm and rule.matches()
            if not eligible[kind]:
                break
            kinds.append(kind)
        else:
            for kind, region in zip(kinds, bucket.regions):
                domain = (bucket.stage, bucket.group, bucket.owner_ranks, kind)
                domains.setdefault(domain, []).append((bucket.id, region))

    work = []
    counts: Counter[str] = Counter()
    for (_, _, owners, kind), items in domains.items():
        limit = muon_target_bytes if kind == "muon" and muon_target_bytes is not None else target_bytes
        for chunk in _work_chunks(items, limit):
            work.append(CpuOptimizerBucket.pack(f"{kind}/{counts[kind]}", kind, len(owners) > 1, chunk))
            counts[kind] += 1
    return tuple(work)


def cpu_adamw_split(
    bucket: BucketLayout, config_for_key: Callable[[str], OptimizerConfig | None], *, compiled: bool = False,
) -> tuple[BucketLayout | None, BucketLayout | None]:
    """Select ordinary CPU-master/state AdamW and pack each calculation's transfers."""
    if (compiled or bucket.optimizer_unit is not None or bucket.master_weight_residency != "cpu"
            or bucket.optimizer_state_residency != "cpu"):
        return None, bucket
    selected = {key for key in bucket.keys if getattr(config_for_key(key), "kind", None) == "adamw"}
    if not selected or not builtin_calculation("adamw").matches():
        return None, bucket
    if len(selected) == len(bucket.keys):
        return bucket, None

    def subset(include: bool) -> BucketLayout:
        regions, offset = [], 0
        for region in bucket.regions:
            if (region.key in selected) == include:
                regions.append(replace(region, offset_elements=offset))
                offset += region.numel
        return replace(bucket, keys=tuple(region.key for region in regions), regions=tuple(regions), numel=offset)

    return subset(True), subset(False)
