"""Workload-independent routes for hierarchical shared CPU communication.

Routes describe tensor payloads, local sharing participants and representative
ranks. They contain no parameter layout, gradient, or optimizer state policy.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
from typing import Any, Protocol

from .communication import GroupSpec


def _text(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")


@dataclass(frozen=True)
class SharedCollectiveRoute:
    """Reduce shared local partials to one root, or broadcast from that root."""

    id: str
    group: GroupSpec
    numel: int
    root_rank: int
    reduce_dtype: str
    broadcast_dtype: str
    local_groups: tuple[GroupSpec, ...]
    representatives: tuple[int, ...]
    representative_group: GroupSpec

    def __post_init__(self) -> None:
        _text(self.id, "route id")
        if not isinstance(self.group, GroupSpec) or not isinstance(self.representative_group, GroupSpec):
            raise TypeError("Routes require declared participant and representative groups")
        if type(self.numel) is not int or self.numel < 1:
            raise ValueError("Route numel must be a positive integer")
        if type(self.root_rank) is not int or self.root_rank not in self.group.ranks:
            raise ValueError("Route root must belong to its participants")
        for name in ("reduce_dtype", "broadcast_dtype"):
            _text(getattr(self, name), name)
        groups, representatives = tuple(self.local_groups), tuple(self.representatives)
        if not groups or len(groups) != len(representatives):
            raise ValueError("Each local sharing group needs one representative")
        members: set[int] = set()
        for group, representative in zip(groups, representatives):
            if not isinstance(group, GroupSpec):
                raise TypeError("Local groups must be GroupSpec entries")
            if type(representative) is not int or representative not in group.ranks:
                raise ValueError("Representative must belong to its local group")
            if members.intersection(group.ranks):
                raise ValueError("Local sharing groups must be disjoint")
            members.update(group.ranks)
        if members != set(self.group.ranks):
            raise ValueError("Local sharing groups must cover exactly the route participants")
        if tuple(sorted(representatives)) != self.representative_group.ranks:
            raise ValueError("Representative group must match the selected representatives")
        if self.root_rank not in representatives:
            raise ValueError("Route root must be a representative")
        object.__setattr__(self, "local_groups", groups)
        object.__setattr__(self, "representatives", representatives)

    @cached_property
    def _local_by_rank(self) -> dict[int, GroupSpec]:
        return {rank: group for group in self.local_groups for rank in group.ranks}

    @cached_property
    def _representative_by_rank(self) -> dict[int, int]:
        return {rank: representative for group, representative in zip(self.local_groups, self.representatives)
                for rank in group.ranks}

    def local_group(self, rank: int) -> GroupSpec:
        return self._local_by_rank[rank]

    def representative(self, rank: int) -> int:
        return self._representative_by_rank[rank]


@dataclass(frozen=True)
class CpuCommunicationPlan:
    """The complete setup declaration consumed by the CPU communicator.

    ``source_signature`` optionally binds routes to the producing workload's
    immutable plan. It is opaque to the runtime. Route contents always enter
    the signature as well, so a caller cannot mask a changed route by reusing
    the same source identifier.
    """

    groups: tuple[GroupSpec, ...]
    routes: tuple[SharedCollectiveRoute, ...] = ()
    source_signature: str | None = None

    def __post_init__(self) -> None:
        groups, routes = tuple(self.groups), tuple(self.routes)
        if any(not isinstance(group, GroupSpec) for group in groups):
            raise TypeError("Communication groups must be GroupSpec entries")
        if any(not isinstance(route, SharedCollectiveRoute) for route in routes):
            raise TypeError("Communication routes must be SharedCollectiveRoute entries")
        registry = {group.name: group for group in groups}
        if len(registry) != len(groups):
            raise ValueError("Communication group names must be unique")
        if len({route.id for route in routes}) != len(routes):
            raise ValueError("Communication route ids must be unique")
        for route in routes:
            for group in (route.group, *route.local_groups, route.representative_group):
                if registry.get(group.name) != group:
                    raise ValueError("Route group differs from the declared communication registry")
        if self.source_signature is not None:
            _text(self.source_signature, "source_signature")
        object.__setattr__(self, "groups", groups)
        object.__setattr__(self, "routes", routes)

    @cached_property
    def _routes_by_id(self) -> dict[str, SharedCollectiveRoute]:
        return {route.id: route for route in self.routes}

    def route(self, identifier: str) -> SharedCollectiveRoute:
        return self._routes_by_id[identifier]

    @cached_property
    def signature(self) -> str:
        def group(value: GroupSpec) -> tuple[str, str, tuple[int, ...]]:
            return value.name, value.kind, value.ranks

        payload = {
            "schema_version": 1, "source_signature": self.source_signature,
            "groups": [group(value) for value in self.groups],
            "routes": [{"id": route.id, "group": group(route.group), "numel": route.numel,
                        "root_rank": route.root_rank, "reduce_dtype": route.reduce_dtype,
                        "broadcast_dtype": route.broadcast_dtype,
                        "local_groups": [group(value) for value in route.local_groups],
                        "representatives": route.representatives,
                        "representative_group": group(route.representative_group)}
                       for route in self.routes],
        }
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class CpuCommunicationSource(Protocol):
    """Compatibility protocol for plans projecting their CPU execution routes."""

    def cpu_communication_plan(self) -> CpuCommunicationPlan: ...


__all__ = ["SharedCollectiveRoute", "CpuCommunicationPlan", "CpuCommunicationSource"]
