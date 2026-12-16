"""Plan complete Muon matrices over flat DP owner intervals without moving state."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from math import prod
from types import MappingProxyType
from typing import Mapping, Sequence

from ...core.communication import GroupSpec
from ...core.parameter_sharding import ParameterShard
from ...resharding.geometry import intersections
from ..optimizers.distributed import OptimizerRankTransfer, optimizer_routes
from ..optimizers.units import OptimizerUnitLayout
from .field_coordinates import field_pieces


@dataclass(frozen=True)
class SlicedOptimizerPiece:
    """One rectangle in matrix and key coordinates, relative to this owner's flat view."""

    rank: int
    offset: tuple[int, int]
    local_offset: tuple[int, int]
    extent: tuple[int, int]
    owner_offset: int
    stride: int
    send_offset: int = 0
    receive_offset: int = 0

    @property
    def numel(self) -> int:
        return prod(self.extent)


@dataclass(frozen=True)
class SlicedOptimizerTask:
    key: str
    index: int
    shape: tuple[int, int]
    group: GroupSpec
    host_rank: int
    local: bool
    pieces: tuple[SlicedOptimizerPiece, ...]

    @property
    def id(self) -> str:
        return f"muon/{self.key}/unit{self.index}"

    @property
    def numel(self) -> int:
        return prod(self.shape)

    @property
    def work(self) -> int:
        # Shape-based proxy for Newton–Schulz, independent of persistent bytes.
        return self.numel * min(self.shape)


@dataclass(frozen=True)
class SlicedOptimizerGroup:
    id: str
    group: GroupSpec
    tasks: tuple[SlicedOptimizerTask, ...]
    rank_transfers: Mapping[int, OptimizerRankTransfer]
    transient_bytes_by_rank: Mapping[int, int]
    dtype: str = "float32"

    @property
    def is_local(self) -> bool:
        return self.tasks[0].local

    @property
    def numel(self) -> int:
        return sum(task.numel for task in self.tasks)


@dataclass(frozen=True)
class SlicedOptimizerPlan:
    microgroups: tuple[SlicedOptimizerGroup, ...]
    unit_layouts: Mapping[str, OptimizerUnitLayout]
    transient_bytes_by_rank: Mapping[int, int]
    work_by_rank: Mapping[int, int]
    send_bytes_by_rank: Mapping[int, int]
    signature: str

    @property
    def tasks(self) -> tuple[SlicedOptimizerTask, ...]:
        return tuple(task for group in self.microgroups for task in group.tasks)

    def to_dict(self) -> dict:
        def by_rank(values):
            return {str(rank): value for rank, value in values.items()}

        return {
            "signature": self.signature,
            "unit_layouts": {key: asdict(layout) for key, layout in self.unit_layouts.items()},
            "tasks": [{"id": t.id, "key": t.key, "index": t.index, "shape": t.shape,
                       "local": t.local, "host_rank": t.host_rank, "work": t.work,
                       "pieces": [asdict(p) for p in t.pieces]} for t in self.tasks],
            "microgroups": [{"id": g.id, "group": g.group.name, "rank_order": g.group.ranks,
                             "tasks": [task.id for task in g.tasks], "input_bytes": g.numel * 4,
                             "local": g.is_local, "transient_bytes_by_rank": by_rank(g.transient_bytes_by_rank)}
                            for g in self.microgroups],
            "work_by_rank": by_rank(self.work_by_rank),
            "send_bytes_by_rank": by_rank(self.send_bytes_by_rank),
            "transient_bytes_by_rank": by_rank(self.transient_bytes_by_rank),
            "scope": "Muon matrix work proxy, nonlocal sends in both directions and largest group payload "
                     "per rank excluding kernel workspace",
        }


def _units(key, shape, layout, owners, group, group_bytes):
    """Intersect complete heads with valid owner boxes, including strided column heads."""
    count, rows, cols = (1, *shape) if layout is None else layout.batch_shape(shape)
    if rows * cols * 4 > group_bytes:
        raise ValueError(f"Muon unit {key!r} requires {rows * cols * 4} input bytes, "
                         f"exceeding optimizer_group_bytes={group_bytes}")
    units = [((0, i * cols) if layout and layout.axis == 1 else (i * rows, 0), (rows, cols))
             for i in range(count)]
    shard = ParameterShard(key, shape)
    boxes, sources = [], []
    for rank, part in owners:
        for piece in field_pieces(shard, part.start, part.stop):
            boxes.append((piece.local_offset, piece.extent))
            sources.append((rank, part.start))
    pieces = [[] for _ in units]
    for i, j, origin, extent in intersections(units, boxes):
        rank, start = sources[j]
        x, y = units[i][0]
        pieces[i].append(SlicedOptimizerPiece(rank, (origin[0] - x, origin[1] - y), origin, extent,
                                              origin[0] * shape[1] + origin[1] - start, shape[1]))
    for i, parts in enumerate(pieces):
        parts.sort(key=lambda p: p.offset)
        rank = parts[0].rank
        yield SlicedOptimizerTask(key, i, (rows, cols), group, rank,
                                  all(p.rank == rank for p in parts), tuple(parts))


def _group(index, tasks):
    group = tasks[0].group
    scratch = dict.fromkeys(group.ranks, 0)
    transfers = {}
    if not tasks[0].local:
        transfers, routes = optimizer_routes(group, (
            (t.id, t.key, p.rank, t.host_rank, p.numel) for t in tasks for p in t.pieces))
        cursor = iter(routes)
        bound = []
        for task in tasks:
            parts = tuple(replace(p, send_offset=route.send_offset, receive_offset=route.receive_offset)
                          for p, route in zip(task.pieces, cursor))
            bound.append(replace(task, pieces=parts))
        tasks = bound
        for rank, transfer in transfers.items():
            scratch[rank] = 4 * (transfer.send_numel + transfer.receive_numel)
    for task in tasks:
        scratch[task.host_rank] += task.numel * 8  # complete FP32 input and direction
    return SlicedOptimizerGroup(f"sliced-muon/{index}", group, tuple(tasks),
                                MappingProxyType(transfers), MappingProxyType(scratch))


def plan_sliced_optimizer_tasks(
    sliced, groups: Sequence[GroupSpec], *, group_bytes: int,
) -> SlicedOptimizerPlan | None:
    """Budget complete matrix inputs by replica group, leaving aligned units on their owners."""
    if type(group_bytes) is not int or group_bytes < 1:
        raise ValueError("optimizer_group_bytes must be positive")
    if not sliced.muon_keys:
        return None
    registry = {group.name: group for group in groups}
    work = dict.fromkeys(sliced.ranks, 0)
    sends = dict.fromkeys(sliced.ranks, 0)
    scratch = dict.fromkeys(sliced.ranks, 0)
    batches = []
    for transfer in sliced.transfers:
        group = registry.get(transfer.group)
        if group is None or group.ranks != transfer.ranks:
            raise ValueError("Sliced optimizer rank order differs from its replica group")
        owners = {}
        for rank in transfer.ranks:
            for part in transfer.slices(rank):
                owners.setdefault(part.key, []).append((rank, part))
        units = [task for bucket in transfer.buckets for region in bucket.regions if region.key in sliced.muon_keys
                 for task in _units(region.key, region.shape, sliced.unit_layouts.get(region.key),
                                    owners[region.key], group, group_bytes)]
        # Account for fixed local work before assigning split units. Prefer
        # the least loaded owner, then the one requiring fewer remote bytes.
        current, size = [], 0
        for task in sorted(units, key=lambda t: (not t.local, -t.work, t.key, t.index)):
            if current and (current[0].local != task.local or size + task.numel * 4 > group_bytes):
                batches.append(_group(len(batches), current))
                current, size = [], 0
            if not task.local:
                counts = {}
                for part in task.pieces:
                    counts[part.rank] = counts.get(part.rank, 0) + part.numel
                host = min(counts, key=lambda r: (work[r], -counts[r], r))
                task = replace(task, host_rank=host)
                for rank, numel in counts.items():
                    if rank != host:
                        sends[rank] += 4 * numel
                        sends[host] += 4 * numel
            work[task.host_rank] += task.work
            current.append(task)
            size += task.numel * 4
        if current:
            batches.append(_group(len(batches), current))

    digest = hashlib.sha256()
    digest.update(json.dumps({key: layout.signature for key, layout in sliced.unit_layouts.items()},
                             sort_keys=True).encode())
    for batch in batches:
        for rank, value in batch.transient_bytes_by_rank.items():
            scratch[rank] = max(scratch[rank], value)
        digest.update(json.dumps((batch.id, batch.group.name, batch.group.ranks)).encode())
        for task in batch.tasks:
            digest.update(json.dumps((task.id, task.shape, task.host_rank, task.local,
                                     [vars(p) for p in task.pieces])).encode())
    return SlicedOptimizerPlan(tuple(batches), sliced.unit_layouts, MappingProxyType(scratch),
                               MappingProxyType(work), MappingProxyType(sends), digest.hexdigest())
