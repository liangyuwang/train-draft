"""Attach declared contention envelopes to the existing training graph.

This does not select network routes or probe transports. Resource identifiers
are caller-supplied conservative envelopes; capacities bound concurrent tasks
in each rank's executor, not aggregate bandwidth across rank processes.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Sequence

from ..core.communication import CommunicationCall, ParallelMesh
from ..core.graph import Lane, TaskGraph
from ..core.layout import BucketLayoutPlan
from ..core.topology import ResourceTopology


def _path_resources(
    topology: ResourceTopology | None, kind: str, pairs: Sequence[tuple[int, int]],
    *, complete: bool, label: str,
) -> set[str]:
    if topology is None:
        return set()
    ranks = set(topology.ranks)
    paths = {(source, target): (topology.link(kind, source, target)
             if source in ranks and target in ranks else None) for source, target in pairs}
    resources = {name for path in paths.values() if path is not None for name in path.resources}
    if resources and complete:
        missing = tuple(pair for pair, path in sorted(paths.items()) if path is None)
        if missing:
            raise ValueError(f"Topology resources for {label} require complete {kind} paths; missing {missing}")
    return resources


def _group_pairs(groups: Sequence[Sequence[int]]) -> tuple[tuple[int, int], ...]:
    return tuple(sorted({(source, target) for group in groups for source in group for target in group
                         if source != target}))


def bind_topology_resources(
    graph: TaskGraph, *, rank: int, mesh: ParallelMesh | None,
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
    """
    device_topology = None if mesh is None else mesh.topology
    cpu_topology = layout.topology if layout is not None and layout.topology is not None else device_topology
    groups = {} if mesh is None else {group.name: group.ranks for group in mesh.groups()}
    if layout is not None:
        groups.update((group.name, group.ranks) for group in layout.groups)
    calls = {call.order: call for call in manifest}
    accesses: set[str] = set()
    if layout is not None:
        targets = {buffer.cpu_location(rank) for buffer in layout.buffers_for_rank(rank) if buffer.location == "cpu"}
        remote = tuple(sorted({pair for target in targets if target != rank
                               for pair in ((rank, target), (target, rank))}))
        accesses.update(_path_resources(cpu_topology, "cpu", remote, complete=True, label="CPU allocation access"))
        if rank in targets:
            accesses.update(_path_resources(cpu_topology, "cpu", ((rank, rank),), complete=False,
                                            label="local CPU memory access"))
    replacements = {}
    for key, task in graph.tasks.items():
        claims = set(accesses) if device_type == "cpu" or task.lane in {Lane.CPU, Lane.CPU_COMM} else set()
        if device_type == "cuda" and task.lane in {Lane.H2D, Lane.D2H}:
            claims.update(_path_resources(device_topology or cpu_topology, task.lane.value, ((rank, rank),),
                                          complete=False, label="local pinned transfer"))
        call = calls.get(task.communication_order)
        if call is not None:
            cpu = call.domain == "cpu" or device_type == "cpu"
            topology = cpu_topology if cpu else device_topology
            kind = "cpu" if cpu else "device"
            if call.operation in {"send", "recv"}:
                pairs = ((rank, call.peer),) if call.operation == "send" else ((call.peer, rank),)
                complete = False
            elif call.operation == "batch_p2p":
                pairs = tuple((rank, message.peer) if message.direction == "send" else (message.peer, rank)
                              for message in call.transfers)
                complete = True
            else:
                members = (groups[call.group],)
                if call.domain == "cpu" and layout is not None and key in cpu_buckets:
                    hierarchy = layout.hierarchy(cpu_buckets[key])
                    members = (*tuple(group.ranks for group in hierarchy.local_groups),
                               hierarchy.representative_group.ranks)
                pairs = _group_pairs(members)
                complete = True
            claims.update(_path_resources(topology, kind, pairs, complete=complete, label=f"{call.operation}/{call.group}"))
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
