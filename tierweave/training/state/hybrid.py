"""Rows shard a logical weight. Columns hold matching copies of one shard."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

from ...core.communication import GroupSpec


@dataclass(frozen=True)
class HybridShardGroups:
    """An ordered rectangle of ranks, with an explicit group on each axis."""

    shards: tuple[GroupSpec, ...]
    replicas: tuple[GroupSpec, ...]

    def __post_init__(self) -> None:
        names = set()
        for axis in ("shards", "replicas"):
            groups = getattr(self, axis)
            if not isinstance(groups, Sequence) or not groups or any(not isinstance(g, GroupSpec) for g in groups):
                raise ValueError(f"Hybrid {axis} require an ordered sequence of GroupSpec declarations")
            object.__setattr__(self, axis, tuple(groups))
            for group in groups:
                if group.name in names:
                    raise ValueError("Hybrid group names must be unique")
                names.add(group.name)
                if tuple(sorted(group.ranks)) != group.ranks:
                    raise ValueError(f"Hybrid group {group.name!r} must follow ascending rank order")
        if any(row.size != self.width for row in self.shards):
            raise ValueError("Hybrid shard groups must have equal width")
        if len(self._coordinates) != self.width * self.copies:
            raise ValueError("Hybrid shard groups must be disjoint")
        columns = tuple(zip(*(row.ranks for row in self.shards)))
        if tuple(group.ranks for group in self.replicas) != columns:
            raise ValueError("Hybrid replica groups must be the ordered transpose of the shard groups")

    @property
    def width(self) -> int:
        return self.shards[0].size

    @property
    def copies(self) -> int:
        return len(self.shards)

    @cached_property
    def _coordinates(self) -> dict[int, tuple[int, int]]:
        return {rank: (i, j) for i, row in enumerate(self.shards) for j, rank in enumerate(row.ranks)}

    def validate(self, parent: GroupSpec) -> None:
        if self._coordinates.keys() != set(parent.ranks):
            raise ValueError(f"Hybrid shard groups must exactly cover parent {parent.name!r}")

    def shard_for(self, rank: int) -> GroupSpec:
        return self.shards[self._coordinates[rank][0]]

    def replica_for(self, rank: int) -> GroupSpec:
        return self.replicas[self._coordinates[rank][1]]

    def canonical(self, rank: int) -> int:
        return self.replica_for(rank).ranks[0]

    def to_dict(self) -> dict:
        def record(group):
            return {"name": group.name, "kind": group.kind, "ranks": list(group.ranks)}

        return {"shards": [record(group) for group in self.shards],
                "replicas": [record(group) for group in self.replicas]}
