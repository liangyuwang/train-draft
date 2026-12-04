"""Attach declared contention envelopes to the existing training graph.

This does not select network routes or probe transports. Resource identifiers
are caller-supplied conservative envelopes; capacities bound concurrent tasks
in each rank's executor, not aggregate bandwidth across rank processes.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Sequence

from ...core.communication import CommunicationCall, ParallelLayout
from ...core.graph import Lane, TaskGraph
from ..state.layout import BucketLayoutPlan
from ...core.topology import ResourceTopology
from ...runtime.backends.device import get_device_capabilities


class _ResourceIndex:
    """Binding-local path index and immutable query results; no runtime state."""

    def __init__(self, topology: ResourceTopology | None) -> None:
        links = () if topology is None else topology.links
        self.claims: dict[str, dict[int, dict[int, tuple[str, ...]]]] = {}
        for link in links:
            if link.resources:
                self.claims.setdefault(link.kind, {}).setdefault(link.source, {})[link.target] = link.resources
        self.paths: dict[str, dict[int, dict[int, tuple[str, ...]]]] = {kind: {} for kind in self.claims}
        for link in links if self.claims else ():
            if link.kind in self.paths:
                self.paths[link.kind].setdefault(link.source, {})[link.target] = link.resources
        self._path_cache = {}
        self._group_cache = {}

    def has(self, kind: str) -> bool:
        return kind in self.claims

    def path_resources(
        self, kind: str, pairs: Sequence[tuple[int, int]], *, complete: bool, label: str,
    ) -> frozenset[str]:
        if not self.has(kind):
            return frozenset()
        key = kind, tuple(sorted(set(pairs))), complete
        if key not in self._path_cache:
            paths = self.paths[kind]
            values = {pair: paths.get(pair[0], {}).get(pair[1]) for pair in key[1]}
            resources = frozenset(name for value in values.values() if value is not None for name in value)
            if resources and complete:
                missing = tuple(pair for pair, value in values.items() if value is None)
                if missing:
                    raise ValueError(f"Topology resources for {label} require complete {kind} paths; missing {missing}")
            self._path_cache[key] = resources
        return self._path_cache[key]

    def group_resources(
        self, kind: str, groups: Sequence[Sequence[int]], *, label: str,
    ) -> frozenset[str]:
        if not self.has(kind):
            return frozenset()
        key = kind, tuple(sorted({tuple(members) for members in groups}))
        if key not in self._group_cache:
            self._group_cache[key] = self._collective_resources(kind, key[1], label=label)
        return self._group_cache[key]

    def _collective_resources(
        self, kind: str, groups: tuple[tuple[int, ...], ...], *, label: str,
    ) -> frozenset[str]:
        members = tuple(frozenset(group) for group in groups)
        resources = set()
        for group in members:
            if len(group) < 2:
                continue
            for source in group:
                outgoing = self.claims[kind].get(source, {})
                for target in group.intersection(outgoing):
                    if source != target:
                        resources.update(outgoing[target])
        if not resources:
            return frozenset()
        # With unique topology edges, each source needs n-1 declared outgoing
        # paths. Count existing adjacency instead of materializing n*(n-1)
        # endpoint pairs; self links never stand in for a missing remote path.
        paths = self.paths[kind]
        for group in members:
            for source in sorted(group):
                outgoing = paths.get(source, {})
                present = len(group.intersection(outgoing)) - int(source in outgoing)
                if present != len(group) - 1:
                    missing = tuple((source, target) for target in sorted(group.difference(outgoing, (source,)))[:8])
                    raise ValueError(f"Topology resources for {label} require complete {kind} paths; "
                                     f"missing {missing} (sample)")
        return frozenset(resources)


def bind_topology_resources(
    graph: TaskGraph, *, rank: int, mesh: ParallelLayout | None,
    layout: BucketLayoutPlan | None, manifest: Sequence[CommunicationCall],
    cpu_buckets: Mapping[str, str], device_type: str,
) -> None:
    """Bind conservative task claims before graph validation/certification.

    GPU communication uses mesh topology; CPU communication/accesses prefer
    the allocation plan's topology. All possible directed participant paths
    must be declared once resource claims activate a collective envelope.
    CPU hierarchy envelopes include local synchronization groups and the
    representative group, without guessing the backend's collective tree.

    During GPU training every CPU/CPU_COMM task conservatively claims all
    declared CPU-buffer access resources for this rank. A CPU-only backend
    applies that envelope to all lanes, including numerical and transfer tasks,
    and uses CPU paths even for device-domain communication manifests. This
    intentionally can restrict lightweight tasks. Self paths describe memory-bandwidth
    contention; a remote read/write envelope requires both directions.
    H2D/D2H only claim the local pinned-staging path, never inferred remote DMA.
    Fused adapters retain their manual whole-task resource obligations.

    Missing metadata is unknown rather than proof of no contention. This binds
    declared resources only; callers must provide an envelope covering actual
    backend traffic and use the same SchedulingPolicy in the executor.

    Indexes/caches live only for this binding. No claims means no graph/group
    traversal. Inactive kinds and groups skip endpoint analysis; repeated
    participant sets reuse both resource-free and validated resource results.
    """
    transfer_kinds = get_device_capabilities(device_type).host_transfer_kinds
    device_topology = None if mesh is None else mesh.topology
    cpu_topology = layout.topology if layout is not None and layout.topology is not None else device_topology
    indexes: dict[int, _ResourceIndex] = {}

    def index(topology: ResourceTopology | None) -> _ResourceIndex:
        # ResourceTopology.__hash__ computes a full signature. Identity is
        # sufficient inside one binding, which retains its topology objects.
        key = id(topology)
        if key not in indexes:
            indexes[key] = _ResourceIndex(topology)
        return indexes[key]

    device_paths, cpu_paths = index(device_topology), index(cpu_topology)
    transfer_paths = index(device_topology or cpu_topology)
    if not (cpu_paths.has("cpu") or (device_type != "cpu" and device_paths.has("device"))
            or any(transfer_paths.has(kind) for kind in transfer_kinds)):
        return

    groups: dict[str, tuple[int, ...]] | None = None

    def group_members(name: str) -> tuple[int, ...]:
        nonlocal groups
        if groups is None:
            groups = {} if mesh is None else {group.name: group.ranks for group in mesh.groups()}
            if layout is not None:
                groups.update((group.name, group.ranks) for group in (*layout.groups, *layout.optimizer_groups))
        return groups[name]

    calls = {call.order: call for call in manifest}
    accesses: set[str] = set()
    if layout is not None and cpu_paths.has("cpu"):
        targets = {buffer.cpu_location(rank) for buffer in layout.buffers_for_rank(rank) if buffer.location == "cpu"}
        remote = tuple(sorted({pair for target in targets if target != rank
                               for pair in ((rank, target), (target, rank))}))
        accesses.update(cpu_paths.path_resources("cpu", remote, complete=True, label="CPU allocation access"))
        if rank in targets:
            accesses.update(cpu_paths.path_resources("cpu", ((rank, rank),), complete=False,
                                                    label="local CPU memory access"))
    transfers = {Lane(kind): transfer_paths.path_resources(kind, ((rank, rank),), complete=False,
                                                      label="local pinned transfer")
                 for kind in transfer_kinds}
    replacements = {}
    cpu_plan = None
    buckets = None
    for key, task in graph.tasks.items():
        claims = set(accesses) if device_type == "cpu" or task.lane in {Lane.CPU, Lane.CPU_COMM} else set()
        claims.update(transfers.get(task.lane, ()))
        call = calls.get(task.communication_order)
        if call is not None:
            cpu = call.domain == "cpu" or device_type == "cpu"
            paths = cpu_paths if cpu else device_paths
            kind = "cpu" if cpu else "device"
            if not paths.has(kind):
                pass
            elif call.operation in {"send", "recv"}:
                pairs = ((rank, call.peer),) if call.operation == "send" else ((call.peer, rank),)
                claims.update(paths.path_resources(kind, pairs, complete=False, label=f"{call.operation}/{call.group}"))
            elif call.operation == "batch_p2p":
                pairs = tuple((rank, message.peer) if message.direction == "send" else (message.peer, rank)
                              for message in call.transfers)
                claims.update(paths.path_resources(kind, pairs, complete=True, label=f"{call.operation}/{call.group}"))
            else:
                if call.domain == "cpu" and layout is not None and key in cpu_buckets:
                    if cpu_plan is None:
                        cpu_plan = layout.cpu_communication_plan()
                        buckets = {bucket.id: bucket for bucket in layout.buckets}
                    route = cpu_plan.route(buckets[cpu_buckets[key]].cpu_route_for(rank))
                    members = (*tuple(group.ranks for group in route.local_groups),
                               route.representative_group.ranks)
                else:
                    members = (group_members(call.group),)
                claims.update(paths.group_resources(kind, members, label=f"{call.operation}/{call.group}"))
        if not claims:
            continue
        if graph.scheduling is None:
            raise ValueError("Topology resource claims require an explicit SchedulingPolicy")
        resources = dict(task.resources)
        for name in sorted(claims):
            resources[name] = max(resources.get(name, 0), 1)
            if resources[name] > graph.scheduling.capacities.get(name, 0):
                raise ValueError(f"Topology resource {name!r} exceeds or lacks its scheduling capacity")
        replacements[key] = replace(task, resources=resources)
    # Keep a failed binding transactional; the previous graph is unchanged.
    graph.tasks.update(replacements)
    if replacements:
        graph.fused_certificate = None


__all__ = ["bind_topology_resources"]
