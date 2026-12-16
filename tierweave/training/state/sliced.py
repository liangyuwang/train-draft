"""Valid optimizer fields in equal-width transfers by logical stage and replica group."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from types import MappingProxyType
from typing import Any, Mapping

from ...core.communication import GroupSpec
from ..optimizers import OptimizerConfig, OptimizerUnitLayout
from ..optimizers.runtime import plain_optimizer_settings
from .hybrid import HybridShardGroups
from .layout import BucketLayout, BucketLayoutPlan, ParameterRegion, PersistentBufferSpec
from .sliced_optimizer import SlicedOptimizerPlan, plan_sliced_optimizer_tasks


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
    hybrid: HybridShardGroups | None = None

    @property
    def shard_degree(self) -> int:
        return self.hybrid.width if self.hybrid else len(self.ranks)

    @property
    def padded_numel(self) -> int:
        return self.width * self.shard_degree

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
    """Pack each persistent field independently, omitting wire padding and unrelated keys."""

    transfers: tuple[SlicedTransfer, ...]
    ranks: tuple[int, ...]
    _local: Mapping[int, tuple[SlicedTransfer, ...]] = field(repr=False, compare=False)
    _regions: Mapping[int, tuple[SlicedRegion, ...]] = field(repr=False, compare=False)
    state_names: Mapping[str, tuple[str, ...]]
    unit_layouts: Mapping[str, OptimizerUnitLayout]
    muon_keys: frozenset[str]
    optimizer_tasks: SlicedOptimizerPlan | None = None
    weight_partition: str = "replicated"
    _by_key: Mapping[str, SlicedTransfer] = field(default_factory=dict, repr=False, compare=False)

    def validate_config(self, key: str, config: OptimizerConfig) -> None:
        name = "Muon" if key in self.muon_keys else "AdamW"
        if not plain_optimizer_settings(config) or config.kind != name.lower():
            raise ValueError(f"Sliced parameter {key!r} requires direct {name}")

    def for_rank(self, rank: int) -> tuple[SlicedTransfer, ...]:
        return self._local[rank]

    def for_key(self, key: str) -> SlicedTransfer:
        """Sharded weights gather one parameter at a time, even within a bucket."""
        return self._by_key[key]

    def width(self, key: str) -> int:
        return self.for_key(key).width

    def local_region(self, rank: int, key: str) -> SlicedRegion | None:
        transfer = self.for_key(key)
        parts = transfer.slices(rank)
        return replace(parts[0], offset=transfer.offset(rank)) if parts else None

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
        units = {key: asdict(self.unit_layouts[key]) for key in regions if key in self.unit_layouts}
        result = {"regions": regions}
        if self.weight_partition == "sharded":
            result["weight_partition"] = "sharded"
            first = self.transfers[0]
            if first.hybrid is not None:
                result["hybrid_groups"] = {first.group: first.hybrid.to_dict()}
        if units:
            result["unit_layouts"] = units
        if len(self.transfers) == 1:
            segment = segments[0]
            del segment["stage"]
            return {**segment, **result}
        return {"segments": segments, **result}

    def buffers(self, rank: int) -> tuple[PersistentBufferSpec, ...]:
        """Replace the layout's whole-owner master and state buffers on this rank."""
        by_name: dict[str | None, list[ParameterRegion]] = {}
        for part in self.slices(rank):
            for name in (None, *self.state_names[part.key]):
                regions = by_name.setdefault(name, [])
                offset = regions[-1].offset_elements + regions[-1].numel if regions else 0
                regions.append(ParameterRegion(part.key, offset, part.numel, (part.numel,)))
        fields = []
        for name, regions in by_name.items():
            cpu = self.cpu_moments(rank) if name else self.cpu_master(rank)
            length = regions[-1].offset_elements + regions[-1].numel
            fields.append(PersistentBufferSpec(
                f"sliced/{rank}/" + (f"state/{name}" if name else "master"),
                "state" if name else "master", "float32", length, (rank,), tuple(regions),
                state_name=name, location="cpu" if cpu else "device", cpu_locations=(rank,) if cpu else (),
            ))
        return tuple(fields)

    def persistent_buffers(self, rank: int) -> tuple[PersistentBufferSpec, ...]:
        """Sharded FP32 compute uses the committed master. Only its gradient needs another arena."""
        if self.weight_partition != "sharded":
            raise ValueError("Replicated compute buffers belong to the bucket layout")
        fields = self.buffers(rank)
        if not fields:
            return ()
        gradient = replace(fields[0], id=f"sliced/{rank}/gradient", kind="gradient")
        return (*fields, gradient)

    def cpu_bytes_by_location(self, plan: BucketLayoutPlan) -> dict[int, int]:
        """Keep private backing at its original endpoint and charge valid fields locally."""
        if self.weight_partition == "sharded":
            return {}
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


def validate_sharded_buckets(buckets: tuple[BucketLayout, ...], *, packed: bool) -> None:
    if packed or len({b.stage for b in buckets}) != 1:
        raise ValueError("Sharded weights require a single stage without parameter_layouts")
    if any(b.master_weight_residency != "device" or b.optimizer_state_residency != "device" for b in buckets):
        raise ValueError("Sharded weights require device FP32 AdamW or Muon")


def plan_sliced_transfers(
    buckets: tuple[BucketLayout, ...], groups: tuple[GroupSpec, ...], *,
    state_names: Mapping[str, tuple[str, ...]], unit_layouts: Mapping[str, OptimizerUnitLayout],
    weight_partition: str = "replicated",
    hybrid_groups: Mapping[str, HybridShardGroups] | None = None,
) -> SlicedPlan:
    """Cut each stage and group independently in first-bucket order, including on restore."""
    shapes = {p.key: p.shape for bucket in buckets for p in bucket.regions}
    if state_names.keys() != shapes.keys():
        raise ValueError("Sliced optimizer fields must cover the declared parameter keys")
    muon = frozenset(key for key, names in state_names.items() if names == ("momentum",))
    hybrid = None
    if hybrid_groups is not None:
        if weight_partition != "sharded" or muon:
            raise ValueError("Hybrid groups require sharded weights and direct AdamW")
        if (not isinstance(hybrid_groups, Mapping) or len(hybrid_groups) != 1
                or hybrid_groups.keys() != {bucket.group for bucket in buckets}):
            raise ValueError("hybrid_groups must declare exactly one full parent group for all buckets")
        name, hybrid = next(iter(hybrid_groups.items()))
        if not isinstance(hybrid, HybridShardGroups):
            raise TypeError("hybrid_groups must map parent names to HybridShardGroups")
        registered = {group.name: group for group in groups}
        if name not in registered:
            raise ValueError(f"Unknown hybrid parent group {name!r}")
        hybrid.validate(registered[name])
        for group in (*hybrid.shards, *hybrid.replicas):
            if registered.get(group.name, group) != group:
                raise ValueError(f"Hybrid group {group.name!r} differs from its registered declaration")
    if not isinstance(unit_layouts, Mapping) or set(unit_layouts) - muon:
        raise ValueError("sliced_unit_layouts must map sliced Muon keys to OptimizerUnitLayout values")
    for key, shape in shapes.items():
        if key in muon:
            if len(shape) != 2:
                raise ValueError(f"Sliced Muon requires a two-dimensional matrix for {key!r}")
            if key in unit_layouts:
                layout = unit_layouts[key]
                if not isinstance(layout, OptimizerUnitLayout):
                    raise TypeError("sliced_unit_layouts values must be OptimizerUnitLayout instances")
                layout.batch_shape(shape)
        elif set(state_names[key]) != set(_MOMENTS):
            raise ValueError(f"Sliced parameter {key!r} requires direct AdamW moments or Muon momentum")
    if muon and any(b.master_weight_residency != "device" or b.optimizer_state_residency != "device"
                    for b in buckets):
        raise ValueError("Sliced Muon requires device masters and state for all buckets")
    replicas = {group.name: group.ranks for group in groups}
    # A physical expert can be unique while the dense weights still shard.
    allow_local = weight_partition == "sharded" and not muon and hybrid is None
    grouped: dict[tuple[int, str, str | None], list[BucketLayout]] = {}
    for bucket in buckets:
        members = replicas.get(bucket.group, ())
        if ((len(members) < 2 and not allow_local) or bucket.owner_rank not in members or bucket.optimizer_owners
                or bucket.optimizer_unit is not None or bucket.residency != "resident"
                or bucket.gradient_residency != "device"
                or bucket.effective_gradient_reduction_device != "device"
                or bucket.dtype != "float32" or bucket.grad_storage_dtype != "float32"):
            raise ValueError(f"Sliced bucket {bucket.id!r} requires replicated resident FP32 weights and device gradients")
        if weight_partition == "sharded":
            for region in bucket.regions:
                view = replace(bucket, keys=(region.key,), numel=region.numel,
                               regions=(replace(region, offset_elements=0),))
                grouped[bucket.stage, bucket.group, region.key] = [view]
        else:
            grouped.setdefault((bucket.stage, bucket.group, None), []).append(bucket)

    ranks = tuple(sorted({rank for group in groups for rank in group.ranks}))
    local: dict[int, list[SlicedTransfer]] = {rank: [] for rank in ranks}
    packed: dict[int, list[SlicedRegion]] = {rank: [] for rank in ranks}
    totals = dict.fromkeys(ranks, 0)
    transfers = []
    by_key = {}
    placements = {}
    for (stage, group, key), items in grouped.items():
        members = replicas[group]
        fields = {(b.master_weight_residency, b.optimizer_state_residency) for b in items}
        if len(fields) != 1 or any(placements.setdefault(rank, fields) != fields for rank in members):
            raise ValueError("Sliced master and moment placement must each be uniform across all buckets on a rank")
        numel = sum(bucket.numel for bucket in items)
        degree = hybrid.width if hybrid else len(members)
        width = (numel + degree - 1) // degree
        parts: dict[int, list[SlicedRegion]] = {rank: [] for rank in members}
        offsets = {rank: totals[rank] for rank in members}
        cursor = 0
        for bucket in items:
            for region in bucket.regions:
                start = 0
                while start < region.numel:
                    index, offset = divmod(cursor + start, width)
                    stop = min(region.numel, start + width - offset)
                    part = SlicedRegion(region.key, start, stop, offset)
                    owners = hybrid.replicas[index].ranks if hybrid else (members[index],)
                    for rank in owners:
                        parts[rank].append(part)
                        packed[rank].append(replace(part, offset=totals[rank]) if offsets[rank] else part)
                        totals[rank] += part.numel
                    start = stop
                cursor += region.numel
        transfer = SlicedTransfer(stage, group, members, tuple(items), numel, width,
            MappingProxyType({rank: tuple(values) for rank, values in parts.items()}), MappingProxyType(offsets), hybrid)
        transfers.append(transfer)
        if key is not None:
            by_key[key] = transfer
        for rank in members:
            local[rank].append(transfer)
    if allow_local and any(not any(len(t.ranks) > 1 for t in values) for values in local.values()):
        raise ValueError("Sharded weights require a replicated transfer on every rank")
    if any(not values for values in local.values()):
        raise ValueError("Sliced optimizer layout requires at least one transfer per rank")
    return SlicedPlan(tuple(transfers), ranks,
                      MappingProxyType({rank: tuple(values) for rank, values in local.items()}),
                      MappingProxyType({rank: tuple(values) for rank, values in packed.items()}),
                      MappingProxyType({k: v if k in muon else _MOMENTS for k, v in state_names.items()}),
                      MappingProxyType(dict(unit_layouts)), muon, weight_partition=weight_partition,
                      _by_key=MappingProxyType(by_key))


def plan_optimizer_partition(
    optimizer_partition: str, plan: BucketLayoutPlan | None, *,
    sliced_unit_layouts: Mapping[str, OptimizerUnitLayout] | None = None,
    weight_partition: str = "replicated",
    hybrid_groups: Mapping[str, HybridShardGroups] | None = None,
) -> SlicedPlan | None:
    """Walk the keys and the rank cuts once, without materializing padded elements."""
    if type(optimizer_partition) is not str or optimizer_partition not in {"bucket", "sliced"}:
        raise ValueError("optimizer_partition must be 'bucket' or 'sliced'")
    if type(weight_partition) is not str or weight_partition not in {"replicated", "sharded"}:
        raise ValueError("weight_partition must be 'replicated' or 'sharded'")
    if weight_partition == "sharded" and optimizer_partition != "sliced":
        raise ValueError("weight_partition='sharded' requires optimizer_partition='sliced'")
    if hybrid_groups is not None and weight_partition != "sharded":
        raise ValueError("hybrid_groups require weight_partition='sharded'")
    if optimizer_partition == "bucket":
        if sliced_unit_layouts is not None:
            raise ValueError("sliced_unit_layouts require optimizer_partition='sliced'")
        return None
    if plan is None:
        raise ValueError("Sliced transfer requires an explicit layout_plan")
    if plan.optimizer_plan is not None:
        raise ValueError("Sliced optimizer fields require direct AdamW or Muon without managed optimizer tasks")
    if weight_partition == "sharded":
        validate_sharded_buckets(plan.buckets, packed=bool(plan.parameter_layouts))
    sliced = plan_sliced_transfers(plan.buckets, plan.groups,
        state_names={p.key: p.state_names for p in plan.parameters},
        unit_layouts={} if sliced_unit_layouts is None else sliced_unit_layouts,
        weight_partition=weight_partition, hybrid_groups=hybrid_groups)
    if sliced.muon_keys:
        tasks = plan_sliced_optimizer_tasks(sliced, plan.groups, group_bytes=plan.optimizer_group_bytes)
        sliced = replace(sliced, optimizer_tasks=tasks)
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
