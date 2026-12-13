"""Bind rank-local declarations to one shared reshard plan and bounded P2P batches."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from math import prod
from typing import Any

from ..core.weights import validate_weight_conversion
from ..resharding.layout import Layout, Shard, Slot, TensorLayout
from ..resharding.planner import plan_reshard


def _layout(reports, role, sources=None):
    metadata, shards = {}, defaultdict(list)
    replica_groups = defaultdict(list)
    for rank, kind, local in reports:
        if kind != role:
            continue
        for tensor in local.tensors:
            dtype = tensor.dtype
            if sources is not None:
                if tensor.id not in sources:
                    raise ValueError(f"Missing source tensor {tensor.id!r}")
                validate_weight_conversion(sources[tensor.id], dtype)
                dtype = sources[tensor.id]
            declaration = tensor.global_shape, dtype
            if metadata.setdefault(tensor.id, declaration) != declaration:
                raise ValueError(f"Conflicting {role} shape or dtype for {tensor.id!r}")
            for shard in tensor.shards:
                slots = tuple(Slot(rank, slot.key) for slot in shard.slots)
                parts = shards[tensor.id]
                # Equal source mappings across processes are declared replicas.
                # Targets can request overlapping regions independently.
                if role == "source":
                    origin = next(piece.global_offset for piece in shard.pieces if not any(piece.local_offset))
                    candidates = replica_groups[tensor.id, shard.local_shape, origin]
                    for existing, replicas in candidates:
                        if shard.same_mapping(existing):
                            replicas.extend(slots)
                            break
                    else:
                        group = shard, list(slots)
                        candidates.append(group)
                        parts.append(group)
                else:
                    parts.append((shard, slots))
    return Layout(tuple(TensorLayout(identity, *metadata[identity], tuple(
        Shard(shard.local_shape, shard.pieces, tuple(slots)) for shard, slots in parts))
        for identity, parts in shards.items()))


def _tiles(shape, limit):
    """Split a rectangle along its outer axes, preserving contiguous inner runs."""
    if prod(shape) <= limit:
        yield (0,) * len(shape), shape
        return
    inner = 1
    for axis in reversed(range(len(shape))):
        if inner * shape[axis] > limit:
            break
        inner *= shape[axis]
    width = limit // inner
    for prefix in product(*(range(size) for size in shape[:axis])):
        for start in range(0, shape[axis], width):
            extent = (1,) * axis + (min(width, shape[axis] - start),) + shape[axis + 1:]
            yield prefix + (start,) + (0,) * (len(shape) - axis - 1), extent


@dataclass(frozen=True)
class _Chunk:
    direction: str
    peer: int
    key: str
    region: tuple[slice, ...]
    shape: tuple[int, ...]
    dtype: Any
    start: int
    nbytes: int


def compile_batches(reports, rank, budget):
    """Cache this participant's instructions in globally matched posting order."""
    import torch

    source = _layout(reports, "source")
    dtypes = {tensor.id: tensor.dtype for tensor in source.tensors}
    plan = plan_reshard(source, _layout(reports, "target", dtypes))
    if not plan.copies:
        raise ValueError("Weight handoff requires at least one target weight")
    batches, local, used = [], [], defaultdict(int)
    capacity, chosen, sent_bytes = 0, {}, defaultdict(int)
    for copy in plan.copies:
        dst = copy.target_slot
        route = copy.source_slots, dst.participant
        if route not in chosen:
            chosen[route] = min(copy.source_slots, key=lambda slot: (sent_bytes[slot.participant], slot))
        src = chosen[route]
        dtype = getattr(torch, dtypes[copy.tensor_id])
        size = dtype.itemsize
        sent_bytes[src.participant] += prod(copy.extent) * size
        if budget < size:
            raise ValueError(f"Staging budget cannot hold one {dtype} element")
        for delta, shape in _tiles(copy.extent, budget // size):
            amount = prod(shape) * size
            peers = (src.participant, dst.participant)
            starts = tuple((used[p] + size - 1) // size * size for p in peers)
            if max(starts) + amount > budget:
                batches.append(tuple(local))
                local, used, starts = [], defaultdict(int), (0, 0)
            for p, start in zip(peers, starts):
                used[p] = start + amount
            if rank in peers:
                sending = rank == src.participant
                origin = copy.source_offset if sending else copy.target_offset
                region = tuple(slice(a + b, a + b + n) for a, b, n in zip(origin, delta, shape))
                local.append(_Chunk("send" if sending else "recv", dst.participant if sending else src.participant,
                                    src.key if sending else dst.key, region, shape, dtype,
                                    starts[0 if sending else 1], amount))
                capacity = max(capacity, used[rank])
    batches.append(tuple(local))
    return tuple(batches), capacity
