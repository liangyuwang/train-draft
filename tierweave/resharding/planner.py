"""Plan rank- and storage-independent copies between two declared layouts."""
from __future__ import annotations

from dataclasses import dataclass
from math import prod

from .geometry import Coordinates, intersections
from .layout import Layout, Slot, TensorLayout, _coordinates, _records, _tensor_id


@dataclass(frozen=True)
class Copy:
    """Copy an equal-shaped rectangle from any equivalent source to one target."""

    tensor_id: tuple[str, ...]
    source_slots: tuple[Slot, ...]
    source_offset: Coordinates
    target_slot: Slot
    target_offset: Coordinates
    extent: Coordinates

    def __post_init__(self):
        identity = _tensor_id(self.tensor_id)
        sources = tuple(sorted(_records(self.source_slots, Slot, "Copy sources")))
        if not sources or len(set(sources)) != len(sources):
            raise ValueError("Copy source slots must be nonempty and unique")
        if not isinstance(self.target_slot, Slot):
            raise TypeError("Copy target must be a Slot")
        source_offset = _coordinates(self.source_offset, "Copy source offset", 0)
        target_offset = _coordinates(self.target_offset, "Copy target offset", 0)
        extent = _coordinates(self.extent, "Copy extent", 1)
        if len(source_offset) != len(extent) or len(target_offset) != len(extent):
            raise ValueError("Copy offsets and extent must have equal rank")
        object.__setattr__(self, "tensor_id", identity)
        object.__setattr__(self, "source_slots", sources)
        object.__setattr__(self, "source_offset", source_offset)
        object.__setattr__(self, "target_offset", target_offset)
        object.__setattr__(self, "extent", extent)


@dataclass(frozen=True)
class ReshardPlan:
    copies: tuple[Copy, ...]

    def __post_init__(self):
        object.__setattr__(self, "copies", _records(self.copies, Copy, "Reshard plan"))


def _placements(tensor: TensorLayout):
    return [(piece, shard.slots) for shard in tensor.shards for piece in shard.pieces]


def plan_reshard(source_layout: Layout, target_layout: Layout) -> ReshardPlan:
    """Cover every requested destination exactly once with matching source values.

    Tensor IDs, global shapes and storage dtypes are semantic inputs. Source
    declarations may provide extra tensors and regions. Candidate source slots
    in a shard assert identical values at the same version. The caller binds
    source selection, local tensors, transfer order, completion and publication.
    """
    if not isinstance(source_layout, Layout) or not isinstance(target_layout, Layout):
        raise TypeError("Reshard planning requires source and target Layout values")
    sources = {tensor.id: tensor for tensor in source_layout.tensors}
    targets = {tensor.id: tensor for tensor in target_layout.tensors}
    missing = targets.keys() - sources.keys()
    if missing:
        raise ValueError(f"Missing source tensors for target identities {sorted(missing)!r}")
    copies = []
    for identity, source in sources.items():
        src = _placements(source)
        source_boxes = [(piece.global_offset, piece.extent) for piece, _ in src]
        if next(intersections(source_boxes), None) is not None:
            raise ValueError(f"Overlapping source regions for {identity!r}. Declare replicas in one shard")
        target = targets.get(identity)
        if target is None:
            continue
        if source.global_shape != target.global_shape or source.dtype != target.dtype:
            raise ValueError(f"Source and target global shape or dtype differ for {identity!r}")
        dst = _placements(target)
        target_boxes = [(piece.global_offset, piece.extent) for piece, _ in dst]
        coverage = [0] * len(dst)
        for i, j, origin, extent in intersections(source_boxes, target_boxes):
            src_piece, src_slots = src[i]
            dst_piece, dst_slots = dst[j]
            src_offset = src_piece.local_origin(origin)
            dst_offset = dst_piece.local_origin(origin)
            for slot in dst_slots:
                copies.append(Copy(identity, src_slots, src_offset, slot, dst_offset, extent))
            coverage[j] += prod(extent)
        for (piece, slots), count in zip(dst, coverage):
            if count != prod(piece.extent):
                raise ValueError(f"Missing source coverage for {identity!r} at target {slots[0]!r}")
    copies.sort(key=lambda copy: (copy.tensor_id, copy.target_slot, copy.target_offset))
    return ReshardPlan(tuple(copies))
