"""Immutable packed-storage and bucket ownership contracts, without tensors.

All offsets are element offsets in the containing buffer's declared dtype.
Communication buckets and persistent optimizer shards have separate identities;
neither defines a model block or changes a parameter's numerical shape.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any

from .communication import GroupSpec
from .parameters import ParameterPlacement
from .precision import DEFAULT_WEIGHT_DTYPE, DEFAULT_GRAD_STORAGE_DTYPE
from .topology import MemoryDomain, ResourceTopology


_DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}
_BUFFER_KINDS = {"backing", "gradient", "resident", "master", "state"}


def _integer(value: Any, name: str, *, positive: bool = False) -> int:
    if type(value) is not int or value < int(positive):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer")
    return value


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _tuple(value: Any, name: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be an ordered sequence")
    return tuple(value)


def _shape(value: Any) -> tuple[int, ...]:
    result = _tuple(value, "shape")
    for dimension in result:
        _integer(dimension, "shape dimension", positive=True)
    return result


def _residency(value: Any) -> str:
    if value not in ("resident", "streamed"):
        raise ValueError("residency must be 'resident' or 'streamed'")
    return "resident" if value == "resident" else "streamed"


def _gradient_residency(value: Any) -> str:
    if value not in ("device", "cpu"):
        raise ValueError("gradient_residency must be 'device' or 'cpu'")
    return value


def _component_storage(
    residency: str, gradient_residency: str, master_weight_residency: str,
    optimizer_state_residency: str, grad_storage_dtype: str,
) -> None:
    for name, value in (("master_weight_residency", master_weight_residency),
                        ("optimizer_state_residency", optimizer_state_residency)):
        if value not in {"cpu", "device"}:
            raise ValueError(f"{name} must be 'cpu' or 'device'")
    if master_weight_residency == "device" and residency != "resident":
        raise ValueError("Device master weights require resident compute weights")
    if grad_storage_dtype not in {"float32", "bfloat16"}:
        raise ValueError("grad_storage_dtype must be 'float32' or 'bfloat16'")
    if gradient_residency == "cpu" and grad_storage_dtype != "float32":
        raise ValueError("CPU gradients require float32 storage")


def _seconds(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("optimizer_seconds must be finite and nonnegative or None")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError("optimizer_seconds must be finite and nonnegative") from error
    if not math.isfinite(result) or result < 0:
        raise ValueError("optimizer_seconds must be finite and nonnegative")
    return result


@dataclass(frozen=True)
class ParameterLayoutSpec:
    """One indivisible optimization unit; owner_rank optionally constrains it.

    State names describe FP32 state tensors with the same shape as the unit.
    Master storage is counted separately. Unknown timing remains None. A model
    adapter is responsible for assigning shared aliases one key and deriving
    ready_order from all uses of that key.
    """

    key: str
    shape: tuple[int, ...]
    stage: int
    group: str
    dtype: str = DEFAULT_WEIGHT_DTYPE
    residency: str = "resident"
    state_names: tuple[str, ...] = ("momentum",)
    owner_rank: int | None = None
    optimizer_seconds: float | None = None
    ready_order: int = 0
    gradient_residency: str = "device"
    master_weight_residency: str = "cpu"
    optimizer_state_residency: str = "cpu"
    grad_storage_dtype: str = DEFAULT_GRAD_STORAGE_DTYPE

    def __post_init__(self) -> None:
        _text(self.key, "parameter key")
        _text(self.group, "parameter group")
        _integer(self.stage, "stage")
        _integer(self.ready_order, "ready_order")
        if self.owner_rank is not None:
            _integer(self.owner_rank, "owner_rank")
        if self.dtype not in _DTYPE_BYTES:
            raise ValueError("Unsupported compute dtype")
        names = _tuple(self.state_names, "state_names")
        for name in names:
            _text(name, "state name")
        if len(set(names)) != len(names):
            raise ValueError("State names must be unique")
        object.__setattr__(self, "shape", _shape(self.shape))
        object.__setattr__(self, "state_names", names)
        object.__setattr__(self, "residency", _residency(self.residency))
        object.__setattr__(self, "gradient_residency", _gradient_residency(self.gradient_residency))
        object.__setattr__(self, "optimizer_seconds", _seconds(self.optimizer_seconds))
        _component_storage(self.residency, self.gradient_residency, self.master_weight_residency,
                           self.optimizer_state_residency, self.grad_storage_dtype)

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def owner_state_bytes(self) -> int:
        """FP32 master plus declared FP32 optimizer states across both locations."""
        return self.numel * 4 * (1 + len(self.state_names))

    @property
    def owner_cpu_state_bytes(self) -> int:
        """The owner storage charged to coherent CPU-domain capacity."""
        return self.numel * 4 * (int(self.master_weight_residency == "cpu") +
                                len(self.state_names) * int(self.optimizer_state_residency == "cpu"))

    @property
    def owner_device_state_bytes(self) -> int:
        return self.owner_state_bytes - self.owner_cpu_state_bytes


@dataclass(frozen=True)
class ParameterRegion:
    key: str
    offset_elements: int
    numel: int
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        _text(self.key, "region parameter key")
        _integer(self.offset_elements, "offset_elements")
        _integer(self.numel, "numel", positive=True)
        shape = _shape(self.shape)
        if math.prod(shape) != self.numel:
            raise ValueError("Region numel must match its complete parameter shape")
        object.__setattr__(self, "shape", shape)


@dataclass(frozen=True)
class PersistentBufferSpec:
    """One logical arena visible on the declared ranks.

    CPU gradient/backing arenas in a hierarchical plan are shared within each
    selected accumulation intersection. cpu_locations maps each consumer to
    its planned CPU endpoint; the plan normalizes omitted locations.
    """

    id: str
    kind: str
    dtype: str
    numel: int
    ranks: tuple[int, ...]
    regions: tuple[ParameterRegion, ...]
    state_name: str | None = None
    location: str | None = None
    cpu_locations: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _text(self.id, "buffer id")
        if self.kind not in _BUFFER_KINDS or self.dtype not in _DTYPE_BYTES:
            raise ValueError("Unsupported buffer kind or dtype")
        _integer(self.numel, "buffer numel", positive=True)
        ranks = _tuple(self.ranks, "buffer ranks")
        for rank in ranks:
            _integer(rank, "buffer rank")
        if not ranks or len(set(ranks)) != len(ranks):
            raise ValueError("Buffer ranks must be nonempty and unique")
        regions = _tuple(self.regions, "buffer regions")
        if not regions or any(not isinstance(region, ParameterRegion) for region in regions):
            raise ValueError("Buffers require ParameterRegion entries")
        if len({region.key for region in regions}) != len(regions):
            raise ValueError("A buffer cannot contain a parameter twice")
        end = 0
        for region in regions:
            if region.offset_elements < end:
                raise ValueError("Buffer regions must be ordered and nonoverlapping")
            end = region.offset_elements + region.numel
        if end > self.numel:
            raise ValueError("Region exceeds buffer capacity")
        if self.kind == "state":
            _text(self.state_name, "state buffer name")
        elif self.state_name is not None:
            raise ValueError("Only state buffers have a state_name")
        location = self.location
        if location is None:
            location = "device" if self.kind in {"gradient", "resident"} else "cpu"
        if location not in {"cpu", "device"}:
            raise ValueError("Buffer location must be 'cpu' or 'device'")
        if self.kind not in {"gradient", "master", "state"} and location != (
            "device" if self.kind == "resident" else "cpu"
        ):
            raise ValueError("Only gradient, master and state buffers have configurable placement")
        if self.kind in {"master", "state"} and self.dtype != "float32":
            raise ValueError("Master and optimizer state buffers require float32 storage")
        if self.kind == "gradient" and (self.dtype not in {"float32", "bfloat16"}
                                        or (location == "cpu" and self.dtype != "float32")):
            raise ValueError("Gradient buffers require float32 storage on CPU or float32/bfloat16 on device")
        cpu_locations = _tuple(self.cpu_locations, "CPU allocation locations")
        if location == "cpu":
            if cpu_locations and len(cpu_locations) != len(ranks):
                raise ValueError("CPU allocation locations must align with buffer ranks")
            for target in cpu_locations:
                _integer(target, "CPU allocation rank")
                if target not in ranks:
                    raise ValueError("CPU allocation targets must belong to the buffer ranks")
        elif cpu_locations:
            raise ValueError("Device buffers cannot declare CPU allocation locations")
        object.__setattr__(self, "ranks", ranks)
        object.__setattr__(self, "regions", regions)
        object.__setattr__(self, "location", location)
        object.__setattr__(self, "cpu_locations", cpu_locations)

    @property
    def nbytes(self) -> int:
        return self.numel * _DTYPE_BYTES[self.dtype]

    def cpu_location(self, rank: int) -> int:
        """Planned CPU endpoint, independent of optimizer/collective ownership."""
        _integer(rank, "CPU allocation consumer rank")
        if self.location != "cpu" or rank not in self.ranks:
            raise KeyError(rank)
        return rank if not self.cpu_locations else self.cpu_locations[self.ranks.index(rank)]


@dataclass(frozen=True)
class BucketLayout:
    """One complete-unit, single-owner communication bucket.

    Regions are relative to this bucket; persistent buffer regions use the
    containing arena's absolute offsets. The wire shape is always flat.
    """

    id: str
    keys: tuple[str, ...]
    group: str
    stage: int
    owner_rank: int
    dtype: str
    residency: str
    numel: int
    regions: tuple[ParameterRegion, ...]
    gradient_residency: str = "device"
    master_weight_residency: str = "cpu"
    optimizer_state_residency: str = "cpu"
    grad_storage_dtype: str = DEFAULT_GRAD_STORAGE_DTYPE

    def __post_init__(self) -> None:
        _text(self.id, "bucket id")
        _text(self.group, "bucket group")
        _integer(self.stage, "bucket stage")
        _integer(self.owner_rank, "bucket owner")
        _integer(self.numel, "bucket numel", positive=True)
        if self.dtype not in _DTYPE_BYTES:
            raise ValueError("Unsupported bucket dtype")
        keys = _tuple(self.keys, "bucket keys")
        for key in keys:
            _text(key, "bucket parameter key")
        regions = _tuple(self.regions, "bucket regions")
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("Bucket keys must be nonempty and unique")
        if any(not isinstance(region, ParameterRegion) for region in regions):
            raise TypeError("Bucket regions must contain ParameterRegion entries")
        if tuple(region.key for region in regions) != keys:
            raise ValueError("Bucket regions must match its ordered keys")
        end = 0
        for region in regions:
            if region.offset_elements != end:
                raise ValueError("Bucket regions must be contiguous without padding")
            end += region.numel
        if end != self.numel:
            raise ValueError("Bucket capacity must match its regions")
        object.__setattr__(self, "keys", keys)
        object.__setattr__(self, "regions", regions)
        object.__setattr__(self, "residency", _residency(self.residency))
        object.__setattr__(self, "gradient_residency", _gradient_residency(self.gradient_residency))
        _component_storage(self.residency, self.gradient_residency, self.master_weight_residency,
                           self.optimizer_state_residency, self.grad_storage_dtype)

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.numel,)

    @property
    def wire_shape(self) -> tuple[int, ...]:
        return self.shape


@dataclass(frozen=True)
class OptimizerShardLayout:
    id: str
    group: str
    stage: int
    owner_rank: int
    bucket_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _text(self.id, "shard id")
        _text(self.group, "shard group")
        _integer(self.stage, "shard stage")
        _integer(self.owner_rank, "shard owner")
        ids = _tuple(self.bucket_ids, "shard bucket ids")
        for identifier in ids:
            _text(identifier, "shard bucket id")
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Shard bucket ids must be nonempty and unique")
        object.__setattr__(self, "bucket_ids", ids)


@dataclass(frozen=True)
class BucketHierarchy:
    """Shared-memory contributors and one representative per accumulation intersection.

    ``local_groups`` retains its original API name but means the intersection
    of the bucket's replica group and a selected accumulation group inside a
    coherent CPU memory domain, not a physical host.
    Representatives own its partial sum, not necessarily the optimizer state.
    The global bucket owner must be one representative.
    """

    bucket_id: str
    local_groups: tuple[GroupSpec, ...]
    representatives: tuple[int, ...]

    def __post_init__(self) -> None:
        _text(self.bucket_id, "hierarchy bucket id")
        groups = _tuple(self.local_groups, "local groups")
        representatives = _tuple(self.representatives, "representatives")
        if not groups or len(groups) != len(representatives):
            raise ValueError("Each accumulation intersection needs one local group and representative")
        seen: set[int] = set()
        for group, representative in zip(groups, representatives):
            if not isinstance(group, GroupSpec):
                raise TypeError("Local groups must be GroupSpec entries")
            _integer(representative, "representative")
            if representative not in group.ranks or seen.intersection(group.ranks):
                raise ValueError("Local groups must be disjoint and contain their representative")
            if group.ranks != tuple(sorted(group.ranks)):
                raise ValueError("Local ranks must be sorted")
            seen.update(group.ranks)
        object.__setattr__(self, "local_groups", groups)
        object.__setattr__(self, "representatives", representatives)

    def local_group(self, rank: int) -> GroupSpec:
        for group in self.local_groups:
            if rank in group.ranks:
                return group
        raise KeyError(rank)

    def representative(self, rank: int) -> int:
        for group, representative in zip(self.local_groups, self.representatives):
            if rank in group.ranks:
                return representative
        raise KeyError(rank)

    @property
    def representative_group(self) -> GroupSpec:
        ranks = tuple(sorted(self.representatives))
        return GroupSpec("cpu/reduce/" + ",".join(map(str, ranks)), "cpu_dp", ranks)


@dataclass(frozen=True)
class BucketLayoutPlan:
    """Complete immutable ownership and allocation manifest for every rank.

    VPP layouts explicitly declare the logical stages hosted by each physical
    replica rank. An omitted mapping retains the single-stage-per-rank contract.
    All persistent-storage accounting always aggregates by physical rank.
    """

    parameters: tuple[ParameterLayoutSpec, ...]
    groups: tuple[GroupSpec, ...]
    buckets: tuple[BucketLayout, ...]
    shards: tuple[OptimizerShardLayout, ...]
    buffers: tuple[PersistentBufferSpec, ...]
    state_bytes_by_rank: Mapping[int, int]
    seconds_by_rank: Mapping[int, float | None]
    rank_hosts: Mapping[int, int] = field(default_factory=dict)
    hierarchies: tuple[BucketHierarchy, ...] = ()
    topology: ResourceTopology | None = None
    rank_stages: Mapping[int, tuple[int, ...]] = field(default_factory=dict)
    _region_index: Mapping[tuple[str, str, str | None], tuple[PersistentBufferSpec, ParameterRegion]] = field(
        init=False, repr=False, compare=False)
    _bucket_index: Mapping[str, BucketLayout] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        fields = (("parameters", ParameterLayoutSpec), ("groups", GroupSpec),
                  ("buckets", BucketLayout), ("shards", OptimizerShardLayout),
                  ("buffers", PersistentBufferSpec))
        for name, kind in fields:
            values = _tuple(getattr(self, name), name)
            if not values or any(not isinstance(value, kind) for value in values):
                raise ValueError(f"{name} must contain nonempty {kind.__name__} entries")
            object.__setattr__(self, name, values)
        parameters = {item.key: item for item in self.parameters}
        groups = {item.name: item for item in self.groups}
        buckets = {item.id: item for item in self.buckets}
        if len(parameters) != len(self.parameters) or len(groups) != len(self.groups):
            raise ValueError("Parameter keys and group names must be unique")
        if len(buckets) != len(self.buckets):
            raise ValueError("Bucket ids must be unique")
        if len(set(self.parameter_order)) != len(self.parameter_order) or set(self.parameter_order) != set(parameters):
            raise ValueError("Buckets must partition the complete parameter registry")
        if not isinstance(self.rank_stages, Mapping):
            raise TypeError("rank_stages must map physical ranks to hosted logical stages")
        hosted_stages: dict[int, tuple[int, ...]] = {}
        for rank, values in self.rank_stages.items():
            _integer(rank, "stage rank")
            stages = _tuple(values, "hosted stages")
            if not stages:
                raise ValueError("Every rank must host at least one logical PP stage")
            for stage in stages:
                _integer(stage, "logical stage")
            if len(set(stages)) != len(stages):
                raise ValueError("A rank's logical PP stages must be unique")
            hosted_stages[rank] = tuple(sorted(stages))
        if hosted_stages and set(hosted_stages) != {rank for group in self.groups for rank in group.ranks}:
            raise ValueError("Hosted stages must cover exactly the declared replica-group ranks")
        object.__setattr__(self, "rank_stages", MappingProxyType(hosted_stages))
        owners: dict[str, int] = {}
        stages_by_rank: dict[int, int] = {}
        for bucket in self.buckets:
            if bucket.group not in groups or bucket.owner_rank not in groups[bucket.group].ranks:
                raise ValueError("Bucket owner must belong to its declared replica group")
            for rank in groups[bucket.group].ranks:
                if hosted_stages:
                    if bucket.stage not in hosted_stages[rank]:
                        raise ValueError("Bucket's logical PP stage is not hosted by a replica rank")
                elif stages_by_rank.setdefault(rank, bucket.stage) != bucket.stage:
                    raise ValueError("A replica rank cannot span multiple PP stages")
            for region in bucket.regions:
                spec = parameters[region.key]
                if (spec.stage, spec.group, spec.dtype, spec.residency, spec.shape, spec.gradient_residency,
                    spec.master_weight_residency, spec.optimizer_state_residency, spec.grad_storage_dtype) != (
                    bucket.stage, bucket.group, bucket.dtype, bucket.residency, region.shape, bucket.gradient_residency,
                    bucket.master_weight_residency, bucket.optimizer_state_residency, bucket.grad_storage_dtype
                ) or spec.owner_rank not in (None, bucket.owner_rank):
                    raise ValueError("Bucket differs from a parameter's placement or owner constraint")
                owners[spec.key] = bucket.owner_rank
        object.__setattr__(self, "_bucket_index", MappingProxyType({
            key: bucket for bucket in self.buckets for key in bucket.keys
        }))
        if len({shard.id for shard in self.shards}) != len(self.shards):
            raise ValueError("Shard ids must be unique")
        assigned = []
        for shard in self.shards:
            for identifier in shard.bucket_ids:
                bucket = buckets.get(identifier)
                if bucket is None or (bucket.group, bucket.stage, bucket.owner_rank) != (
                    shard.group, shard.stage, shard.owner_rank
                ):
                    raise ValueError("Shard buckets must share group, stage and owner")
                assigned.append(identifier)
        if len(assigned) != len(set(assigned)) or set(assigned) != set(buckets):
            raise ValueError("Optimizer shards must partition all buckets")
        if len({buffer.id for buffer in self.buffers}) != len(self.buffers):
            raise ValueError("Buffer ids must be unique")
        actual_regions: set[tuple[str, str, str | None]] = set()
        region_index = {}
        for buffer in self.buffers:
            if buffer.kind == "backing" and len({parameters[region.key].gradient_residency
                                                for region in buffer.regions if region.key in parameters}) > 1:
                raise ValueError("A backing arena cannot mix shared CPU-gradient and private device-gradient storage")
            for region in buffer.regions:
                spec = parameters.get(region.key)
                if spec is None or spec.shape != region.shape:
                    raise ValueError("Buffer region has an unknown parameter or wrong shape")
                identity = (region.key, buffer.kind, buffer.state_name)
                if identity in actual_regions:
                    raise ValueError("A parameter cannot have duplicate persistent storage")
                actual_regions.add(identity)
                region_index[identity] = (buffer, region)
                expected_dtype = (spec.dtype if buffer.kind in {"backing", "resident"} else
                                  spec.grad_storage_dtype if buffer.kind == "gradient" else "float32")
                expected_ranks = ((owners[spec.key],) if buffer.kind in {"master", "state"}
                                  else groups[spec.group].ranks)
                expected_location = (spec.gradient_residency if buffer.kind == "gradient" else
                                     spec.master_weight_residency if buffer.kind == "master" else
                                     spec.optimizer_state_residency if buffer.kind == "state" else
                                     "device" if buffer.kind == "resident" else "cpu")
                if (buffer.dtype != expected_dtype or buffer.ranks != expected_ranks
                        or buffer.location != expected_location):
                    raise ValueError("Buffer dtype, location or ranks differ from parameter placement")
        expected_regions = set()
        for spec in self.parameters:
            for kind in ("backing", "gradient", "master"):
                expected_regions.add((spec.key, kind, None))
            if spec.residency == "resident":
                expected_regions.add((spec.key, "resident", None))
            expected_regions.update((spec.key, "state", name) for name in spec.state_names)
        if actual_regions != expected_regions:
            raise ValueError("Buffers must describe exactly the required persistent storage")
        object.__setattr__(self, "_region_index", MappingProxyType(region_index))
        # Runtime narrows a bucket directly from the containing arena. Validate
        # that this is safe rather than merely checking each view in isolation.
        for bucket in self.buckets:
            for kind in ("backing", "gradient", *(("resident",) if bucket.residency == "resident" else ())):
                first_buffer, first_region = self.region(bucket.keys[0], kind)
                for relative in bucket.regions:
                    buffer, absolute = self.region(relative.key, kind)
                    if buffer.id != first_buffer.id or absolute.offset_elements != (
                        first_region.offset_elements + relative.offset_elements
                    ):
                        raise ValueError("Each bucket must occupy one contiguous region of its persistent arena")
            for key in bucket.keys:
                backing, weight_region = self.region(key, "backing")
                gradient, grad_region = self.region(key, "gradient")
                if backing.numel != gradient.numel or weight_region.offset_elements != grad_region.offset_elements:
                    raise ValueError("Backing and gradient arenas must have the same logical element layout")
        ranks = {rank for group in self.groups for rank in group.ranks}
        if set(self.state_bytes_by_rank) != ranks or set(self.seconds_by_rank) != ranks:
            raise ValueError("Rank costs must cover exactly the declared replica-group ranks")
        state_bytes = dict(self.state_bytes_by_rank)
        for rank, size in state_bytes.items():
            _integer(rank, "cost rank")
            _integer(size, "state bytes")
        expected_bytes = {rank: 0 for rank in ranks}
        for buffer in self.buffers:
            if buffer.kind in {"master", "state"}:
                expected_bytes[buffer.ranks[0]] += buffer.nbytes
        if state_bytes != expected_bytes:
            raise ValueError("Owner state accounting differs from the actual buffer capacities")
        seconds = {rank: _seconds(value) for rank, value in self.seconds_by_rank.items()}
        object.__setattr__(self, "state_bytes_by_rank", MappingProxyType(state_bytes))
        object.__setattr__(self, "seconds_by_rank", MappingProxyType(seconds))
        if not isinstance(self.rank_hosts, Mapping):
            raise TypeError("rank_hosts must map ranks to physical host ids")
        hosts = dict(self.rank_hosts)
        for rank, host in hosts.items():
            _integer(rank, "host rank")
            _integer(host, "host id")
        topology = self.topology
        if topology is not None and not isinstance(topology, ResourceTopology):
            raise TypeError("topology must be a ResourceTopology")
        if topology is None and hosts:
            legacy = ResourceTopology.from_hosts(hosts)
            topology = ResourceTopology(hosts, (*legacy.cpu_domains, *(
                MemoryDomain(f"rank/{rank}", (rank,)) for rank in sorted(ranks - hosts.keys())
            )))
        if topology is not None:
            if set(hosts) - set(topology.ranks) or any(
                rank in topology.rank_hosts and topology.rank_hosts[rank] != host for rank, host in hosts.items()
            ):
                raise ValueError("rank_hosts differs from topology physical metadata")
            hosts = {**topology.rank_hosts, **hosts}
            if dict(topology.rank_hosts) != hosts:
                topology = replace(topology, rank_hosts=hosts)
            if ranks - set(topology.ranks):
                raise ValueError("Topology must cover every participating rank")
        object.__setattr__(self, "topology", topology)
        hierarchies = _tuple(self.hierarchies, "hierarchies")
        if any(not isinstance(item, BucketHierarchy) for item in hierarchies):
            raise TypeError("hierarchies must contain BucketHierarchy entries")
        by_bucket = {item.bucket_id: item for item in hierarchies}
        cpu_buckets = {bucket.id: bucket for bucket in self.buckets if bucket.gradient_residency == "cpu"}
        if len(by_bucket) != len(hierarchies) or set(by_bucket) != set(cpu_buckets):
            raise ValueError("Every CPU gradient bucket needs exactly one hierarchy")
        for identifier, hierarchy in by_bucket.items():
            bucket = cpu_buckets[identifier]
            members = groups[bucket.group].ranks
            if topology is None:
                raise ValueError("CPU gradient participants require shared-memory topology or rank_hosts metadata")
            if {rank for group in hierarchy.local_groups for rank in group.ranks} != set(members):
                raise ValueError("Local groups must partition the bucket's replica group")
            for group in hierarchy.local_groups:
                domain_ids = {topology.cpu_domain(rank).id for rank in group.ranks}
                if len(domain_ids) != 1:
                    raise ValueError("A local group cannot cross shared-memory domains")
                if len({topology.accumulation_group(rank) for rank in group.ranks}) != 1:
                    raise ValueError("A local group cannot cross selected accumulation groups")
            expected = {tuple(rank for rank in selected if rank in members)
                        for selected in {topology.accumulation_group(rank) for rank in members}}
            if {group.ranks for group in hierarchy.local_groups} != expected:
                raise ValueError("Each accumulation intersection must have exactly one local group per bucket")
            if bucket.owner_rank not in hierarchy.representatives:
                raise ValueError("The global optimizer owner must represent its memory domain")
        object.__setattr__(self, "rank_hosts", MappingProxyType(hosts))
        object.__setattr__(self, "hierarchies", hierarchies)
        normalized_buffers = []
        for buffer in self.buffers:
            if buffer.location != "cpu":
                normalized_buffers.append(buffer)
                continue
            bucket = self.bucket_for_parameter(buffer.regions[0].key)
            shared = buffer.kind in {"backing", "gradient"} and bucket.gradient_residency == "cpu"
            if not buffer.cpu_locations:
                targets = ({rank: group.ranks[0] for group in by_bucket[bucket.id].local_groups for rank in group.ranks}
                           if shared else {rank: rank for rank in buffer.ranks})
                buffer = replace(buffer, cpu_locations=tuple(targets[rank] for rank in buffer.ranks))
            if shared:
                for group in by_bucket[bucket.id].local_groups:
                    targets = {buffer.cpu_location(rank) for rank in group.ranks}
                    if len(targets) != 1 or not targets.issubset(group.ranks):
                        raise ValueError("Shared arena consumers must select one allocation target in their accumulation group")
            elif buffer.cpu_locations != buffer.ranks:
                raise ValueError("Private CPU arenas must be allocated at their owning rank")
            normalized_buffers.append(buffer)
        object.__setattr__(self, "buffers", tuple(normalized_buffers))
        object.__setattr__(self, "_region_index", MappingProxyType({
            (region.key, buffer.kind, buffer.state_name): (buffer, region)
            for buffer in self.buffers for region in buffer.regions
        }))
        for bucket in cpu_buckets.values():
            backing, _ = self.region(bucket.keys[0], "backing")
            gradient, _ = self.region(bucket.keys[0], "gradient")
            if backing.cpu_locations != gradient.cpu_locations:
                raise ValueError("Shared backing and gradient arenas must use the same CPU locations")
        # Validate reusable physical communicator identities during planning.
        self.cpu_groups
        if topology is not None:
            required = self.cpu_bytes_by_domain
            for domain in topology.cpu_domains:
                size = required.get(domain.id, 0)
                if domain.capacity_bytes is not None and size > domain.capacity_bytes:
                    raise ValueError(f"CPU memory domain {domain.id!r} requires {size} persistent bytes; "
                                     f"capacity is {domain.capacity_bytes}")

    @property
    def parameter_order(self) -> tuple[str, ...]:
        return tuple(key for bucket in self.buckets for key in bucket.keys)

    @property
    def bucket_ids(self) -> tuple[str, ...]:
        return tuple(bucket.id for bucket in self.buckets)

    @property
    def placements(self) -> tuple[ParameterPlacement, ...]:
        parameters = {spec.key: spec for spec in self.parameters}
        return tuple(ParameterPlacement(key, bucket.stage, bucket.group, bucket.owner_rank,
                                        parameters[key].shape, bucket.dtype)
                     for bucket in self.buckets for key in bucket.keys)

    def buffers_for_rank(self, rank: int) -> tuple[PersistentBufferSpec, ...]:
        _integer(rank, "rank")
        return tuple(buffer for buffer in self.buffers if rank in buffer.ranks)

    def bucket_for_parameter(self, key: str) -> BucketLayout:
        return self._bucket_index[key]

    def hierarchy(self, bucket_id: str) -> BucketHierarchy:
        for item in self.hierarchies:
            if item.bucket_id == bucket_id:
                return item
        raise KeyError(bucket_id)

    @property
    def cpu_groups(self) -> tuple[GroupSpec, ...]:
        groups: dict[str, GroupSpec] = {}
        for hierarchy in self.hierarchies:
            for group in (*hierarchy.local_groups, hierarchy.representative_group):
                previous = groups.setdefault(group.name, group)
                if previous != group:
                    raise ValueError("CPU group name denotes different memberships")
        if set(groups).intersection(group.name for group in self.groups):
            raise ValueError("Derived CPU group names collide with parameter replica groups")
        return tuple(groups[name] for name in sorted(groups))

    @property
    def shared_cpu_bytes_by_domain(self) -> Mapping[str, int]:
        """Sum shared CPU-gradient/backing allocations by coherent domain.

        This excludes owner master/state storage, private device-path backings,
        transient pinned windows and optimizer temporaries. Buffer descriptors
        otherwise describe each rank's logical views and must not be summed
        across ranks to estimate this shared storage.
        """
        buckets = {bucket.id: bucket for bucket in self.buckets}
        result: dict[str, int] = {}
        for hierarchy in self.hierarchies:
            bucket = buckets[hierarchy.bucket_id]
            size = bucket.numel * (4 + _DTYPE_BYTES[bucket.dtype])
            for group in hierarchy.local_groups:
                domain = self.topology.cpu_domain(group.ranks[0]).id
                result[domain] = result.get(domain, 0) + size
        return MappingProxyType(result)

    @property
    def cpu_bytes_by_domain(self) -> Mapping[str, int]:
        """Persistent CPU tensor bytes, including private backing and owner state.

        Shared backing/gradients count once per selected accumulation
        intersection. Other CPU allocations count once per owning rank.
        Arena headers/backend bookkeeping, staging windows and kernel
        workspace require separate admission.
        An absent topology leaves domain accounting unavailable.
        """
        result: dict[str, int] = {}
        if self.topology is None:
            return MappingProxyType(result)
        for rank, size in self.cpu_bytes_by_location.items():
            identifier = self.topology.cpu_domain(rank).id
            result[identifier] = result.get(identifier, 0) + size
        return MappingProxyType(result)

    @property
    def cpu_bytes_by_location(self) -> Mapping[int, int]:
        """Persistent tensor payload by planned CPU endpoint, not measured RSS."""
        result: dict[int, int] = {}
        for buffer in self.buffers:
            if buffer.location == "cpu":
                for rank in sorted(set(buffer.cpu_locations)):
                    result[rank] = result.get(rank, 0) + buffer.nbytes
        return MappingProxyType(result)

    @property
    def device_bytes_by_rank(self) -> Mapping[int, int]:
        """Persistent device tensors, including owner-only device master/state."""
        result = {rank: 0 for rank in self.state_bytes_by_rank}
        for buffer in self.buffers:
            if buffer.location == "device":
                for rank in buffer.ranks:
                    result[rank] += buffer.nbytes
        return MappingProxyType(result)

    @property
    def shared_cpu_bytes_by_host(self) -> Mapping[int, int]:
        """Legacy report, available only for unambiguous physical attribution."""
        result: dict[int, int] = {}
        for identifier, size in self.shared_cpu_bytes_by_domain.items():
            domain = next(domain for domain in self.topology.cpu_domains if domain.id == identifier)
            if any(rank not in self.rank_hosts for rank in domain.ranks):
                raise ValueError("Shared-memory domain has no complete physical host attribution; use domain accounting")
            hosts = {self.rank_hosts[rank] for rank in domain.ranks}
            if len(hosts) != 1:
                raise ValueError("Shared-memory domain spans physical hosts; use domain accounting")
            host = next(iter(hosts))
            result[host] = result.get(host, 0) + size
        return MappingProxyType(result)

    def region(self, key: str, kind: str, state_name: str | None = None) -> tuple[PersistentBufferSpec, ParameterRegion]:
        return self._region_index[(key, kind, state_name)]

    def to_dict(self) -> dict[str, Any]:
        """Return independent JSON values; offsets are explicitly in elements."""
        def region(value: ParameterRegion) -> dict[str, Any]:
            return {"key": value.key, "offset_elements": value.offset_elements,
                    "numel": value.numel, "shape": list(value.shape)}

        try:
            by_host = {str(host): size for host, size in sorted(self.shared_cpu_bytes_by_host.items())}
        except ValueError:
            by_host = None
        return {
            "schema_version": 6 if self.rank_stages else 5,
            "kind": "tierweave.bucket_layout", "offset_unit": "elements",
            **({"rank_stages": {str(rank): list(stages) for rank, stages in sorted(self.rank_stages.items())}}
               if self.rank_stages else {}),
            "parameters": [{"key": item.key, "shape": list(item.shape), "stage": item.stage,
                            "group": item.group, "dtype": item.dtype, "residency": item.residency,
                            "state_names": list(item.state_names), "owner_rank": item.owner_rank,
                            "optimizer_seconds": item.optimizer_seconds, "ready_order": item.ready_order,
                            "gradient_residency": item.gradient_residency,
                            "master_weight_residency": item.master_weight_residency,
                            "optimizer_state_residency": item.optimizer_state_residency,
                            "grad_storage_dtype": item.grad_storage_dtype}
                           for item in self.parameters],
            "groups": [{"name": item.name, "kind": item.kind, "ranks": list(item.ranks)} for item in self.groups],
            "buckets": [{"id": item.id, "keys": list(item.keys), "group": item.group, "stage": item.stage,
                         "owner_rank": item.owner_rank, "dtype": item.dtype, "residency": item.residency,
                         "numel": item.numel, "regions": [region(value) for value in item.regions],
                         "gradient_residency": item.gradient_residency,
                         "master_weight_residency": item.master_weight_residency,
                         "optimizer_state_residency": item.optimizer_state_residency,
                         "grad_storage_dtype": item.grad_storage_dtype}
                        for item in self.buckets],
            "shards": [{"id": item.id, "group": item.group, "stage": item.stage,
                        "owner_rank": item.owner_rank, "bucket_ids": list(item.bucket_ids)} for item in self.shards],
            "buffers": [{"id": item.id, "kind": item.kind, "dtype": item.dtype, "numel": item.numel,
                         "ranks": list(item.ranks), "regions": [region(value) for value in item.regions],
                         "state_name": item.state_name, "location": item.location,
                         "cpu_locations": list(item.cpu_locations)} for item in self.buffers],
            "rank_hosts": {str(rank): self.rank_hosts[rank] for rank in sorted(self.rank_hosts)},
            "topology": None if self.topology is None else self.topology.to_dict(),
            "hierarchies": [{"bucket_id": item.bucket_id,
                             "local_groups": [{"name": group.name, "kind": group.kind, "ranks": list(group.ranks)}
                                              for group in item.local_groups],
                             "representatives": list(item.representatives)} for item in self.hierarchies],
            "shared_cpu_bytes_by_host": by_host,
            "shared_cpu_bytes_by_domain": dict(sorted(self.shared_cpu_bytes_by_domain.items())),
            "cpu_bytes_by_domain": (None if self.topology is None else dict(sorted(self.cpu_bytes_by_domain.items()))),
            "cpu_bytes_by_location": {str(rank): size for rank, size in sorted(self.cpu_bytes_by_location.items())},
            "device_bytes_by_rank": {str(rank): size for rank, size in sorted(self.device_bytes_by_rank.items())},
            "state_bytes_by_rank": {str(rank): self.state_bytes_by_rank[rank] for rank in sorted(self.state_bytes_by_rank)},
            "seconds_by_rank": {str(rank): self.seconds_by_rank[rank] for rank in sorted(self.seconds_by_rank)},
            "parameter_order": list(self.parameter_order), "bucket_ids": list(self.bucket_ids),
        }

    @property
    def signature(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = ["ParameterLayoutSpec", "ParameterRegion", "PersistentBufferSpec", "BucketLayout",
           "OptimizerShardLayout", "BucketHierarchy", "BucketLayoutPlan"]
