"""Immutable logical tensor layouts for either side of a weight transfer."""
from __future__ import annotations

from dataclasses import dataclass
from math import prod

from ..core.parameter_sharding import ParameterShard
from .geometry import Coordinates, intersections


def _text(value: str, label: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{label} must be nonempty trimmed text")
    return value


def _coordinates(value, label: str, minimum: int) -> Coordinates:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must contain integer dimensions")
    values = tuple(value)
    if any(type(item) is not int or item < minimum for item in values):
        raise ValueError(f"{label} dimensions must be integers >= {minimum}")
    return values


def _tensor_id(value) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise TypeError("Tensor identity must be a sequence of names")
    identity = tuple(_text(item, "Tensor identity component") for item in value)
    if not identity:
        raise ValueError("Tensor identity must have at least one component")
    return identity


def _records(value, kind: type, label: str) -> tuple:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must be a sequence of {kind.__name__} values")
    items = tuple(value)
    if any(not isinstance(item, kind) for item in items):
        raise TypeError(f"{label} must contain {kind.__name__} values")
    return items


def _fits(origin: Coordinates, extent: Coordinates, shape: Coordinates) -> bool:
    return len(origin) == len(shape) and all(start + size <= limit
                                             for start, size, limit in zip(origin, extent, shape))


@dataclass(frozen=True, order=True)
class Slot:
    """One local tensor. Participant numbers belong to this side's namespace."""

    participant: int
    key: str

    def __post_init__(self):
        if type(self.participant) is not int or self.participant < 0:
            raise ValueError("Slot participant must be a nonnegative integer")
        _text(self.key, "Slot key")


@dataclass(frozen=True, order=True)
class Piece:
    """Map a global rectangle to a local rectangle, preserving axis order."""

    global_offset: Coordinates
    local_offset: Coordinates
    extent: Coordinates

    def __post_init__(self):
        global_offset = _coordinates(self.global_offset, "Global offset", 0)
        local_offset = _coordinates(self.local_offset, "Local offset", 0)
        extent = _coordinates(self.extent, "Extent", 1)
        if len(global_offset) != len(extent) or len(local_offset) != len(extent):
            raise ValueError("Piece offsets and extent must have equal rank")
        object.__setattr__(self, "global_offset", global_offset)
        object.__setattr__(self, "local_offset", local_offset)
        object.__setattr__(self, "extent", extent)

    def local_origin(self, global_origin: Coordinates) -> Coordinates:
        """Translate an intersection origin known to be inside this piece."""
        return tuple(local + pos - start for pos, start, local in
                     zip(global_origin, self.global_offset, self.local_offset))


@dataclass(frozen=True)
class Shard:
    """A complete local tensor and equivalent copies with the same local layout."""

    local_shape: Coordinates
    pieces: tuple[Piece, ...]
    slots: tuple[Slot, ...]

    def __post_init__(self):
        shape = _coordinates(self.local_shape, "Local shape", 1)
        pieces = tuple(sorted(_records(self.pieces, Piece, "Shard pieces")))
        slots = tuple(sorted(_records(self.slots, Slot, "Shard slots")))
        if not slots or len(set(slots)) != len(slots):
            raise ValueError("Shard slots must be nonempty and unique")
        if any(not _fits(piece.local_offset, piece.extent, shape) for piece in pieces):
            raise ValueError("Shard piece lies outside its local shape")
        if sum(prod(piece.extent) for piece in pieces) != prod(shape):
            raise ValueError("Shard pieces must cover its complete local shape")
        local_boxes = [(piece.local_offset, piece.extent) for piece in pieces]
        if next(intersections(local_boxes), None) is not None:
            raise ValueError("Shard pieces overlap in local coordinates")
        global_boxes = [(piece.global_offset, piece.extent) for piece in pieces]
        if next(intersections(global_boxes), None) is not None:
            raise ValueError("Shard pieces overlap in global coordinates")
        object.__setattr__(self, "local_shape", shape)
        object.__setattr__(self, "pieces", pieces)
        object.__setattr__(self, "slots", slots)

    @classmethod
    def full(cls, shape: Coordinates, slots: tuple[Slot, ...]) -> Shard:
        """Describe a complete tensor, including a scalar with shape ()."""
        shape = _coordinates(shape, "Full shape", 1)
        origin = (0,) * len(shape)
        return cls(shape, (Piece(origin, origin, shape),), slots)

    def same_mapping(self, other: Shard) -> bool:
        """Whether every local element maps to the same global coordinate."""
        if not isinstance(other, Shard) or self.local_shape != other.local_shape:
            return False
        if self.pieces == other.pieces:
            return True
        local_boxes = [(piece.local_offset, piece.extent) for piece in self.pieces]
        other_boxes = [(piece.local_offset, piece.extent) for piece in other.pieces]
        # Construction established exact coverage of the same local shape on
        # both sides. On each common rectangle the maps are translations.
        for i, j, _, _ in intersections(local_boxes, other_boxes):
            left, right = self.pieces[i], other.pieces[j]
            origins = zip(left.global_offset, left.local_offset, right.global_offset, right.local_offset)
            for global_start, local_start, other_global, other_local in origins:
                if global_start - local_start != other_global - other_local:
                    return False
        return True

    @classmethod
    def from_parameter_shard(cls, shard: ParameterShard, slots: tuple[Slot, ...]) -> Shard:
        """Expand concatenated global-axis ranges to explicit local rectangles."""
        if not isinstance(shard, ParameterShard):
            raise TypeError("Expected a ParameterShard")
        if shard.axis is None:
            return cls.full(shard.global_shape, slots)
        offset = 0
        pieces = []
        for start, stop in shard.ranges:
            global_origin = [0] * len(shard.global_shape)
            local_origin = global_origin.copy()
            extent = list(shard.global_shape)
            global_origin[shard.axis] = start
            local_origin[shard.axis] = offset
            extent[shard.axis] = stop - start
            pieces.append(Piece(tuple(global_origin), tuple(local_origin), tuple(extent)))
            offset += stop - start
        return cls(shard.local_shape, tuple(pieces), slots)


@dataclass(frozen=True)
class TensorLayout:
    """Placements for one logical tensor in canonical global coordinates."""

    id: tuple[str, ...]
    global_shape: Coordinates
    dtype: str
    shards: tuple[Shard, ...]

    def __post_init__(self):
        identity = _tensor_id(self.id)
        shape = _coordinates(self.global_shape, "Global shape", 1)
        _text(self.dtype, "Tensor dtype")
        shards = _records(self.shards, Shard, "Tensor shards")
        if any(not _fits(piece.global_offset, piece.extent, shape)
               for shard in shards for piece in shard.pieces):
            raise ValueError(f"Shard piece lies outside global shape for {identity!r}")
        object.__setattr__(self, "id", identity)
        object.__setattr__(self, "global_shape", shape)
        object.__setattr__(self, "shards", tuple(sorted(shards, key=lambda shard: shard.slots)))


@dataclass(frozen=True)
class Layout:
    """A side-local catalogue of logical tensors and their unique storage slots."""

    tensors: tuple[TensorLayout, ...]

    def __post_init__(self):
        tensors = _records(self.tensors, TensorLayout, "Layout tensors")
        identities = set()
        slots = set()
        for tensor in tensors:
            if tensor.id in identities:
                raise ValueError(f"Duplicate tensor identity {tensor.id!r}")
            identities.add(tensor.id)
            for shard in tensor.shards:
                for slot in shard.slots:
                    if slot in slots:
                        raise ValueError(f"Duplicate slot {slot!r} in layout")
                    slots.add(slot)
        object.__setattr__(self, "tensors", tuple(sorted(tensors, key=lambda tensor: tensor.id)))


def merge_layouts(layouts, *, merge_replicas: bool = False) -> Layout:
    """Combine participant layouts with distinct slot identities.

    With merge_replicas=True, equal global-to-local mappings declare equivalent
    copies. Destination slots can request overlapping regions independently.
    """
    from collections import defaultdict

    metadata, placements, candidates = {}, defaultdict(list), defaultdict(list)
    for layout in layouts:
        for tensor in layout.tensors:
            schema = tensor.global_shape, tensor.dtype
            if metadata.setdefault(tensor.id, schema) != schema:
                raise ValueError(f"Conflicting shape or dtype for {tensor.id!r}")
            for shard in tensor.shards:
                if merge_replicas:
                    origin = next(piece.global_offset for piece in shard.pieces if not any(piece.local_offset))
                    bucket = candidates[tensor.id, shard.local_shape, origin]
                    for existing, slots in bucket:
                        if shard.same_mapping(existing):
                            slots.extend(shard.slots)
                            break
                    else:
                        entry = shard, list(shard.slots)
                        bucket.append(entry)
                        placements[tensor.id].append(entry)
                else:
                    placements[tensor.id].append((shard, shard.slots))
    return Layout(tuple(TensorLayout(identity, *schema, tuple(
        Shard(shard.local_shape, shard.pieces, tuple(slots)) for shard, slots in placements[identity]))
        for identity, schema in metadata.items()))
