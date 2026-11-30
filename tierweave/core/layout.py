"""Immutable packed-storage and bucket ownership contracts, without tensors.

All offsets are element offsets in the containing buffer's declared dtype.
Communication buckets and persistent optimizer shards have separate identities;
neither defines a model block or changes a parameter's numerical shape.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any

from .communication import GroupSpec
from .parameters import ParameterPlacement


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
    dtype: str = "bfloat16"
    residency: str = "resident"
    state_names: tuple[str, ...] = ("momentum",)
    owner_rank: int | None = None
    optimizer_seconds: float | None = None
    ready_order: int = 0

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
        object.__setattr__(self, "optimizer_seconds", _seconds(self.optimizer_seconds))

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def owner_state_bytes(self) -> int:
        """FP32 master plus the declared FP32 optimizer states."""
        return self.numel * 4 * (1 + len(self.state_names))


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
    """One allocation shared by parameter views on each declared rank."""

    id: str
    kind: str
    dtype: str
    numel: int
    ranks: tuple[int, ...]
    regions: tuple[ParameterRegion, ...]
    state_name: str | None = None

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
        object.__setattr__(self, "ranks", ranks)
        object.__setattr__(self, "regions", regions)

    @property
    def nbytes(self) -> int:
        return self.numel * _DTYPE_BYTES[self.dtype]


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
class BucketLayoutPlan:
    """Complete immutable ownership and allocation manifest for every rank."""

    parameters: tuple[ParameterLayoutSpec, ...]
    groups: tuple[GroupSpec, ...]
    buckets: tuple[BucketLayout, ...]
    shards: tuple[OptimizerShardLayout, ...]
    buffers: tuple[PersistentBufferSpec, ...]
    state_bytes_by_rank: Mapping[int, int]
    seconds_by_rank: Mapping[int, float | None]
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
        owners: dict[str, int] = {}
        stages_by_rank: dict[int, int] = {}
        for bucket in self.buckets:
            if bucket.group not in groups or bucket.owner_rank not in groups[bucket.group].ranks:
                raise ValueError("Bucket owner must belong to its declared replica group")
            for rank in groups[bucket.group].ranks:
                if stages_by_rank.setdefault(rank, bucket.stage) != bucket.stage:
                    raise ValueError("A replica rank cannot span multiple PP stages")
            for region in bucket.regions:
                spec = parameters[region.key]
                if (spec.stage, spec.group, spec.dtype, spec.residency, spec.shape) != (
                    bucket.stage, bucket.group, bucket.dtype, bucket.residency, region.shape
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
            for region in buffer.regions:
                spec = parameters.get(region.key)
                if spec is None or spec.shape != region.shape:
                    raise ValueError("Buffer region has an unknown parameter or wrong shape")
                identity = (region.key, buffer.kind, buffer.state_name)
                if identity in actual_regions:
                    raise ValueError("A parameter cannot have duplicate persistent storage")
                actual_regions.add(identity)
                region_index[identity] = (buffer, region)
                expected_dtype = spec.dtype if buffer.kind in {"backing", "resident"} else "float32"
                expected_ranks = ((owners[spec.key],) if buffer.kind in {"master", "state"}
                                  else groups[spec.group].ranks)
                if buffer.dtype != expected_dtype or buffer.ranks != expected_ranks:
                    raise ValueError("Buffer dtype or ranks differ from parameter ownership")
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

    def region(self, key: str, kind: str, state_name: str | None = None) -> tuple[PersistentBufferSpec, ParameterRegion]:
        return self._region_index[(key, kind, state_name)]

    def to_dict(self) -> dict[str, Any]:
        """Return independent JSON values; offsets are explicitly in elements."""
        def region(value: ParameterRegion) -> dict[str, Any]:
            return {"key": value.key, "offset_elements": value.offset_elements,
                    "numel": value.numel, "shape": list(value.shape)}

        return {
            "schema_version": 1, "kind": "tierweave.bucket_layout", "offset_unit": "elements",
            "parameters": [{"key": item.key, "shape": list(item.shape), "stage": item.stage,
                            "group": item.group, "dtype": item.dtype, "residency": item.residency,
                            "state_names": list(item.state_names), "owner_rank": item.owner_rank,
                            "optimizer_seconds": item.optimizer_seconds, "ready_order": item.ready_order}
                           for item in self.parameters],
            "groups": [{"name": item.name, "kind": item.kind, "ranks": list(item.ranks)} for item in self.groups],
            "buckets": [{"id": item.id, "keys": list(item.keys), "group": item.group, "stage": item.stage,
                         "owner_rank": item.owner_rank, "dtype": item.dtype, "residency": item.residency,
                         "numel": item.numel, "regions": [region(value) for value in item.regions]}
                        for item in self.buckets],
            "shards": [{"id": item.id, "group": item.group, "stage": item.stage,
                        "owner_rank": item.owner_rank, "bucket_ids": list(item.bucket_ids)} for item in self.shards],
            "buffers": [{"id": item.id, "kind": item.kind, "dtype": item.dtype, "numel": item.numel,
                         "ranks": list(item.ranks), "regions": [region(value) for value in item.regions],
                         "state_name": item.state_name} for item in self.buffers],
            "state_bytes_by_rank": {str(rank): self.state_bytes_by_rank[rank] for rank in sorted(self.state_bytes_by_rank)},
            "seconds_by_rank": {str(rank): self.seconds_by_rank[rank] for rank in sorted(self.seconds_by_rank)},
            "parameter_order": list(self.parameter_order), "bucket_ids": list(self.bucket_ids),
        }

    @property
    def signature(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = ["ParameterLayoutSpec", "ParameterRegion", "PersistentBufferSpec", "BucketLayout",
           "OptimizerShardLayout", "BucketLayoutPlan"]
