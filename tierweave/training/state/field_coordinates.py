"""Project row-major element intervals through a parameter's TP-local coordinates."""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from math import prod

from ...core.parameter_sharding import ParameterShard
from ...core.storage import StorageArena
from ...resharding import Piece, Shard, Slot
from ...resharding.geometry import Box, Coordinates, intersections
from .layout import BucketLayout, PersistentBufferSpec


def _bounds(start: int, stop: int, numel: int) -> None:
    if type(start) is not int or type(stop) is not int or not 0 <= start <= stop:
        raise ValueError("Expected a nonnegative, ordered integer interval")
    if stop > numel:
        raise ValueError("Interval exceeds valid elements and would expose padding")


def validate_coverage(intervals: Iterable[tuple[int, int]], numel: int) -> None:
    """Check one copy of a field, allowing empty participants and arbitrary rank order."""
    if type(numel) is not int or numel < 0:
        raise ValueError("Valid element count must be a nonnegative integer")
    cursor = 0
    for start, stop in sorted(intervals):
        _bounds(start, stop, numel)
        if start == stop:
            continue
        if start < cursor:
            raise ValueError("Field intervals overlap")
        if start > cursor:
            raise ValueError("Field coverage has a gap")
        cursor = stop
    if cursor != numel:
        raise ValueError("Field coverage has a trailing gap")


def _local_boxes(shape: Coordinates, start: int, stop: int) -> Iterator[Box]:
    """Take the largest aligned block at each boundary, at most 2 * ndim - 1 boxes."""
    while start < stop:
        stride, remainder = prod(shape), start
        prefix = []
        for axis, width in enumerate(shape):
            stride //= width
            position, remainder = divmod(remainder, stride)
            prefix.append(position)
            count = min(width - position, (stop - start) // stride)
            if remainder == 0 and count:
                suffix = shape[axis + 1:]
                yield tuple(prefix) + (0,) * len(suffix), (1,) * axis + (count,) + suffix
                start += count * stride
                break


def _mapping(shard: ParameterShard) -> tuple[Piece, ...]:
    # Only the coordinate mapping is needed. The slot does not select a physical owner.
    return Shard.from_parameter_shard(shard, (Slot(0, shard.key),)).pieces


def field_pieces(shard: ParameterShard, start: int = 0, stop: int | None = None) -> tuple[Piece, ...]:
    """Map [start, stop) to global rectangles with offsets in the full local tensor.

    Column slices can interleave across rows. Order is by first local element,
    and the rectangles retain their tensor strides through the local shape.
    """
    shape = shard.local_shape
    numel = prod(shape)
    stop = numel if stop is None else stop
    _bounds(start, stop, numel)
    if start == stop:
        return ()
    mapping = _mapping(shard)
    if start == 0 and stop == numel:
        return mapping
    boxes = [(p.local_offset, p.extent) for p in mapping]
    result = []
    for i, _, local, extent in intersections(boxes, tuple(_local_boxes(shape, start, stop))):
        piece = mapping[i]
        origin = tuple(g + x - l for g, x, l in zip(piece.global_offset, local, piece.local_offset))
        result.append(Piece(origin, local, extent))
    return tuple(sorted(result, key=lambda p: p.local_offset))


def local_interval(shard: ParameterShard, pieces: Iterable[Piece]) -> tuple[int, int]:
    """Invert a nonempty rectangular cover, checking its claimed local translation."""
    pieces = tuple(pieces)
    shape = shard.local_shape
    if not pieces or any(not isinstance(p, Piece) or len(p.extent) != len(shape) for p in pieces):
        raise ValueError("Expected nonempty pieces of the parameter rank")
    boxes = [(p.global_offset, p.extent) for p in pieces]
    if next(intersections(boxes), None) is not None:
        raise ValueError("Global field pieces overlap")
    mapping = _mapping(shard)
    global_boxes = [(p.global_offset, p.extent) for p in mapping]
    start, stop, covered = prod(shape), 0, 0
    for i, j, origin, extent in intersections(boxes, global_boxes):
        local = mapping[j].local_origin(origin)
        if pieces[i].local_origin(origin) != local:
            raise ValueError("Field piece disagrees with the shard's local coordinates")
        first = last = 0
        for width, pos, size in zip(shape, local, extent):
            first = first * width + pos
            last = last * width + pos + size - 1
        start, stop = min(start, first), max(stop, last + 1)
        covered += prod(extent)
    if covered != sum(prod(p.extent) for p in pieces):
        raise ValueError("Field piece extends outside this shard")
    # A one-to-one mapping and disjoint boxes make cardinality sufficient,
    # even when no individual column stripe is flat-contiguous.
    if stop - start != covered:
        raise ValueError("Field pieces leave a gap in the local interval")
    return start, stop


@dataclass(frozen=True)
class FieldSlice:
    """One storage key's contribution, with key-local element bounds."""

    key: str
    start: int
    stop: int
    pieces: tuple[Piece, ...]


def split_transfer(
    buffer: BucketLayout | PersistentBufferSpec | StorageArena,
    shards: Mapping[str, ParameterShard], start: int, stop: int,
) -> tuple[FieldSlice, ...]:
    """Search validated, ordered regions without scanning preceding keys or exposing padding."""
    _bounds(start, stop, buffer.numel)
    regions = buffer.regions
    index = bisect_right(regions, start, key=lambda r: r.offset_elements + r.numel)
    result = []
    while start < stop:
        if index == len(regions) or start < regions[index].offset_elements:
            raise ValueError(f"Buffer {buffer.id!r} contains padding at element {start}")
        region = regions[index]
        shard = shards[region.key]
        if shard.local_shape != region.shape:
            raise ValueError(f"Region for {region.key!r} differs from its logical shard")
        left = start - region.offset_elements
        right = min(region.numel, stop - region.offset_elements)
        result.append(FieldSlice(region.key, left, right, field_pieces(shard, left, right)))
        start = region.offset_elements + right
        index += 1
    return tuple(result)
