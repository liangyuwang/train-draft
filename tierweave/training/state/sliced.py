"""Valid AdamW field intervals in one equal-width, rank-ordered transfer."""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from .layout import BucketLayout, BucketLayoutPlan, ParameterRegion, PersistentBufferSpec


_MOMENTS = ("first_moment", "second_moment")


@dataclass(frozen=True)
class SlicedRegion:
    """[start, stop) is key-local. offset is relative to this rank's segment."""

    key: str
    start: int
    stop: int
    offset: int

    @property
    def numel(self) -> int:
        return self.stop - self.start


@dataclass(frozen=True)
class SlicedPlan:
    """Bucket order packs the wire. Only valid intersections occupy persistent storage."""

    group: str
    ranks: tuple[int, ...]
    buckets: tuple[BucketLayout, ...]
    numel: int
    width: int
    _regions: Mapping[int, tuple[SlicedRegion, ...]] = field(repr=False, compare=False)

    def slices(self, rank: int) -> tuple[SlicedRegion, ...]:
        return self._regions[rank]

    def valid_numel(self, rank: int) -> int:
        parts = self.slices(rank)
        return parts[-1].offset + parts[-1].numel if parts else 0

    def buffers(self, rank: int) -> tuple[PersistentBufferSpec, ...]:
        """Replace the layout's whole-owner master and state buffers on this rank."""
        length = self.valid_numel(rank)
        if not length:
            return ()
        regions = tuple(ParameterRegion(p.key, p.offset, p.numel, (p.numel,)) for p in self.slices(rank))
        return tuple(PersistentBufferSpec(
            f"sliced/{rank}/" + (f"state/{name}" if name else "master"),
            "state" if name else "master", "float32", length, (rank,), regions,
            state_name=name, location="device",
        ) for name in (None, *_MOMENTS))


def plan_sliced(group: str, plan: BucketLayoutPlan) -> SlicedPlan:
    """Walk the keys and the rank cuts once, without materializing padded elements."""
    replica = next((spec for spec in plan.groups if spec.name == group), None)
    if (replica is None or replica.size < 2 or plan.optimizer_plan is not None
            or any(stages != (0,) for stages in plan.rank_stages.values())
            or set(replica.ranks) != set(plan.state_bytes_by_rank)):
        raise ValueError(f"Sliced group {group!r} requires one stage and one full replica group")
    for bucket in plan.buckets:
        if (bucket.group != group or bucket.stage != 0 or bucket.optimizer_owners
                or bucket.optimizer_unit is not None or not bucket.device_publication
                or bucket.optimizer_state_residency != "device"
                or bucket.effective_gradient_reduction_device != "device"
                or bucket.dtype != "float32" or bucket.grad_storage_dtype != "float32"):
            raise ValueError(f"Sliced bucket {bucket.id!r} requires resident device FP32 fields in {group!r}")
    for parameter in plan.parameters:
        if set(parameter.state_names) != set(_MOMENTS):
            raise ValueError(f"Sliced parameter {parameter.key!r} requires direct AdamW moments")
    numel = sum(bucket.numel for bucket in plan.buckets)
    width = (numel + replica.size - 1) // replica.size
    parts: dict[int, list[SlicedRegion]] = {rank: [] for rank in replica.ranks}
    cursor = 0
    for bucket in plan.buckets:
        for region in bucket.regions:
            start = 0
            while start < region.numel:
                index, offset = divmod(cursor + start, width)
                stop = min(region.numel, start + width - offset)
                parts[replica.ranks[index]].append(SlicedRegion(region.key, start, stop, offset))
                start = stop
            cursor += region.numel
    return SlicedPlan(group, replica.ranks, plan.buckets, numel, width,
                      MappingProxyType({rank: tuple(values) for rank, values in parts.items()}))
