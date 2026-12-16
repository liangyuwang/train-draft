"""Valid AdamW fields in equal-width transfers by logical stage and replica group."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Mapping

from ...core.communication import GroupSpec
from .layout import BucketLayout, BucketLayoutPlan, ParameterRegion, PersistentBufferSpec


_MOMENTS = ("first_moment", "second_moment")


@dataclass(frozen=True)
class SlicedRegion:
    """[start, stop) is key-local. offset is within the transfer or packed arena."""

    key: str
    start: int
    stop: int
    offset: int

    @property
    def numel(self) -> int:
        return self.stop - self.start


@dataclass(frozen=True)
class SlicedTransfer:
    """One RS/AG pair. The local wire segment starts at zero on every rank."""

    stage: int
    group: str
    ranks: tuple[int, ...]
    buckets: tuple[BucketLayout, ...]
    numel: int
    width: int
    _regions: Mapping[int, tuple[SlicedRegion, ...]] = field(repr=False, compare=False)
    _offsets: Mapping[int, int] = field(repr=False, compare=False)

    def slices(self, rank: int) -> tuple[SlicedRegion, ...]:
        return self._regions[rank]

    def valid_numel(self, rank: int) -> int:
        parts = self.slices(rank)
        return parts[-1].offset + parts[-1].numel if parts else 0

    def offset(self, rank: int) -> int:
        """Start of this transfer's valid elements in the rank's packed master."""
        return self._offsets[rank]


@dataclass(frozen=True)
class SlicedPlan:
    """Pack all local transfers into one master and two moments, omitting wire padding."""

    transfers: tuple[SlicedTransfer, ...]
    ranks: tuple[int, ...]
    _local: Mapping[int, tuple[SlicedTransfer, ...]] = field(repr=False, compare=False)
    _regions: Mapping[int, tuple[SlicedRegion, ...]] = field(repr=False, compare=False)

    def for_rank(self, rank: int) -> tuple[SlicedTransfer, ...]:
        return self._local[rank]

    def cpu_master(self, rank: int) -> bool:
        return self.for_rank(rank)[0].buckets[0].master_weight_residency == "cpu"

    def cpu_moments(self, rank: int) -> bool:
        return self.for_rank(rank)[0].buckets[0].optimizer_state_residency == "cpu"

    def slices(self, rank: int) -> tuple[SlicedRegion, ...]:
        return self._regions[rank]

    def valid_numel(self, rank: int) -> int:
        parts = self.slices(rank)
        return parts[-1].offset + parts[-1].numel if parts else 0

    def optimizer_slices(self, rank: int) -> dict[str, Any]:
        """Keep the original v4 record for a single transfer, including empty owners."""
        segments, regions = [], {}
        for transfer in self.for_rank(rank):
            order = [key for bucket in transfer.buckets for key in bucket.keys]
            regions.update(dict.fromkeys(order))
            segments.append({"stage": transfer.stage, "group": transfer.group, "ranks": list(transfer.ranks),
                             "numel": transfer.numel, "width": transfer.width, "order": order})
        regions.update({part.key: [part.start, part.stop] for part in self.slices(rank)})
        if len(self.transfers) == 1:
            segment = segments[0]
            del segment["stage"]
            return {**segment, "regions": regions}
        return {"segments": segments, "regions": regions}

    def buffers(self, rank: int) -> tuple[PersistentBufferSpec, ...]:
        """Replace the layout's whole-owner master and state buffers on this rank."""
        length = self.valid_numel(rank)
        if not length:
            return ()
        regions = tuple(ParameterRegion(p.key, p.offset, p.numel, (p.numel,)) for p in self.slices(rank))
        fields = []
        for name in (None, *_MOMENTS):
            cpu = self.cpu_moments(rank) if name else self.cpu_master(rank)
            fields.append(PersistentBufferSpec(
                f"sliced/{rank}/" + (f"state/{name}" if name else "master"),
                "state" if name else "master", "float32", length, (rank,), regions,
                state_name=name, location="cpu" if cpu else "device", cpu_locations=(rank,) if cpu else (),
            ))
        return tuple(fields)

    def cpu_bytes_by_location(self, plan: BucketLayoutPlan) -> dict[int, int]:
        """Keep private backing at its original endpoint and charge valid fields locally."""
        result: dict[int, int] = {}
        for buffer in plan.buffers:
            if buffer.location == "cpu" and buffer.kind not in {"master", "state"}:
                for rank in buffer.cpu_locations:
                    result[rank] = result.get(rank, 0) + buffer.nbytes
        for rank in self.ranks:
            fields = int(self.cpu_master(rank)) + 2 * int(self.cpu_moments(rank))
            result[rank] = result.get(rank, 0) + 4 * fields * self.valid_numel(rank)
        return result

    def cpu_bytes_by_domain(self, plan: BucketLayoutPlan) -> dict[str, int]:
        result: dict[str, int] = {}
        if plan.topology is not None:
            for rank, size in self.cpu_bytes_by_location(plan).items():
                name = plan.topology.cpu_domain(rank).id
                result[name] = result.get(name, 0) + size
        return result


def plan_sliced_transfers(buckets: tuple[BucketLayout, ...], groups: tuple[GroupSpec, ...]) -> SlicedPlan:
    """Cut each stage and group independently in first-bucket order, including on restore."""
    replicas = {group.name: group.ranks for group in groups}
    grouped: dict[tuple[int, str], list[BucketLayout]] = {}
    for bucket in buckets:
        members = replicas.get(bucket.group, ())
        if (len(members) < 2 or bucket.owner_rank not in members or bucket.optimizer_owners
                or bucket.optimizer_unit is not None or bucket.residency != "resident"
                or bucket.gradient_residency != "device"
                or bucket.effective_gradient_reduction_device != "device"
                or bucket.dtype != "float32" or bucket.grad_storage_dtype != "float32"):
            raise ValueError(f"Sliced bucket {bucket.id!r} requires replicated resident FP32 weights and device gradients")
        grouped.setdefault((bucket.stage, bucket.group), []).append(bucket)

    ranks = tuple(sorted({rank for group in groups for rank in group.ranks}))
    local: dict[int, list[SlicedTransfer]] = {rank: [] for rank in ranks}
    packed: dict[int, list[SlicedRegion]] = {rank: [] for rank in ranks}
    totals = dict.fromkeys(ranks, 0)
    transfers = []
    placements = {}
    for (stage, group), items in grouped.items():
        members = replicas[group]
        fields = {(b.master_weight_residency, b.optimizer_state_residency) for b in items}
        if len(fields) != 1 or any(placements.setdefault(rank, fields) != fields for rank in members):
            raise ValueError("Sliced master and moment placement must each be uniform across all buckets on a rank")
        numel = sum(bucket.numel for bucket in items)
        width = (numel + len(members) - 1) // len(members)
        parts: dict[int, list[SlicedRegion]] = {rank: [] for rank in members}
        offsets = {rank: totals[rank] for rank in members}
        cursor = 0
        for bucket in items:
            for region in bucket.regions:
                start = 0
                while start < region.numel:
                    index, offset = divmod(cursor + start, width)
                    stop = min(region.numel, start + width - offset)
                    rank = members[index]
                    part = SlicedRegion(region.key, start, stop, offset)
                    parts[rank].append(part)
                    packed[rank].append(replace(part, offset=totals[rank]) if offsets[rank] else part)
                    totals[rank] += part.numel
                    start = stop
                cursor += region.numel
        transfer = SlicedTransfer(stage, group, members, tuple(items), numel, width,
            MappingProxyType({rank: tuple(values) for rank, values in parts.items()}), MappingProxyType(offsets))
        transfers.append(transfer)
        for rank in members:
            local[rank].append(transfer)
    if any(not values for values in local.values()):
        raise ValueError("Sliced optimizer layout requires at least one transfer per rank")
    return SlicedPlan(tuple(transfers), ranks,
                      MappingProxyType({rank: tuple(values) for rank, values in local.items()}),
                      MappingProxyType({rank: tuple(values) for rank, values in packed.items()}))


def plan_optimizer_partition(optimizer_partition: str, plan: BucketLayoutPlan | None) -> SlicedPlan | None:
    """Walk the keys and the rank cuts once, without materializing padded elements."""
    if type(optimizer_partition) is not str or optimizer_partition not in {"bucket", "sliced"}:
        raise ValueError("optimizer_partition must be 'bucket' or 'sliced'")
    if optimizer_partition == "bucket":
        return None
    if plan is None:
        raise ValueError("Sliced transfer requires an explicit layout_plan")
    if plan.optimizer_plan is not None:
        raise ValueError("Sliced optimizer fields require direct AdamW")
    for parameter in plan.parameters:
        if set(parameter.state_names) != set(_MOMENTS):
            raise ValueError(f"Sliced parameter {parameter.key!r} requires direct AdamW moments")
    sliced = plan_sliced_transfers(plan.buckets, plan.groups)
    if plan.topology is not None:
        required = sliced.cpu_bytes_by_domain(plan)
        for domain in plan.topology.cpu_domains:
            size = required.get(domain.id, 0)
            if domain.capacity_bytes is not None and size > domain.capacity_bytes:
                raise ValueError(f"Sliced CPU memory domain {domain.id!r} requires {size} persistent bytes, "
                                 f"capacity is {domain.capacity_bytes}")
    if plan.state_memory_limits is not None:
        for rank, limit in plan.state_memory_limits.items():
            required = sum(buffer.nbytes for buffer in sliced.buffers(rank))
            if required > limit:
                raise ValueError(f"Sliced optimizer state requires {required} bytes on rank {rank}, limit {limit}")
    return sliced
