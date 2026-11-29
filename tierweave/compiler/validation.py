"""Pure dependency and communication validation for compiled rank graphs.

Only core contracts and serializable metadata are inspected. No execution,
tensor operations, model adapters or training policy are imported here.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Mapping, Sequence

from ..core.communication import CommunicationCall, ParallelMesh, validate_manifests
from ..core.graph import TaskGraph


def deterministic_topological_order(
    dependencies: Mapping[str, Sequence[str]], priority: Mapping[str, tuple[int, int]] | None = None,
) -> tuple[str, ...]:
    """Order a DAG by ascending priority pairs, then task ID for stable ties.

    Unspecified nodes use priority ``(2, 0)``. Priorities only choose among
    ready nodes; they never override dependencies or change cycle detection.
    """
    priority = priority or {}
    incoming = {node: set(deps) for node, deps in dependencies.items()}
    successors: dict[str, list[str]] = {node: [] for node in dependencies}
    for node, deps in incoming.items():
        for dependency in deps:
            if dependency not in incoming:
                raise ValueError(f"Missing graph dependency {dependency!r} for {node!r}")
            successors[dependency].append(node)
    indegree = {node: len(deps) for node, deps in incoming.items()}
    ready = [(*priority.get(node, (2, 0)), node) for node, count in indegree.items() if count == 0]
    heapq.heapify(ready)
    result: list[str] = []
    while ready:
        _, _, node = heapq.heappop(ready)
        result.append(node)
        for successor in successors[node]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                heapq.heappush(ready, (*priority.get(successor, (2, 0)), successor))
    if len(result) != len(incoming):
        blocked = sorted(node for node, count in indegree.items() if count)
        raise ValueError(f"Graph dependency cycle: {blocked}")
    return tuple(result)


@dataclass(frozen=True)
class RankGraphDescription:
    """Pickle-friendly graph metadata for Gloo preflight; no actions or tensors."""

    dependencies: Mapping[str, tuple[str, ...]]
    communication_tasks: Mapping[str, int]


def describe_rank_graph(graph: TaskGraph) -> RankGraphDescription:
    graph.validate()
    return RankGraphDescription(
        {key: tuple(deps) for key, deps in graph.effective_dependencies().items()},
        {key: task.communication_order for key, task in graph.tasks.items()
         if task.communication_order is not None},
    )


def validate_joint_graphs(
    mesh: ParallelMesh,
    descriptions: Mapping[int, RankGraphDescription],
    manifests: Mapping[int, Sequence[CommunicationCall]],
) -> None:
    """Validate complete rank graphs, including their local compute and lifetime gates.

    Joint communication ordinals identify the same atomic operation globally.
    Matching P2P endpoints/collective participants are merged, while every
    noncommunication task stays local. This detects cycles caused by real
    compute dependencies that a communication-only manifest cannot detect.
    """
    if set(descriptions) != set(range(mesh.world_size)):
        raise ValueError("A graph description is required for every global rank")
    validate_manifests(mesh.groups(), manifests)
    identities: dict[int, tuple[object, ...]] = {}
    participants: dict[int, set[int]] = {}
    expected_participants: dict[int, set[int]] = {}
    groups = {group.name: group for group in mesh.groups()}
    dependencies: dict[str, tuple[str, ...]] = {}
    for rank, description in descriptions.items():
        local = {key: tuple(deps) for key, deps in description.dependencies.items()}
        communication = dict(description.communication_tasks)
        if set(communication) - local.keys():
            raise ValueError("Communication task is missing from its rank graph")
        if len(set(communication.values())) != len(communication):
            raise ValueError("Rank graph has duplicate communication ordinals")
        for ordinal in communication.values():
            if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
                raise ValueError("communication ordinal must be a nonnegative integer")
        sequence = sorted(communication, key=communication.__getitem__)
        for previous, current in zip(sequence, sequence[1:]):
            local[current] = tuple(dict.fromkeys((*local[current], previous)))
        deterministic_topological_order(local)
        calls = {call.order: call for call in manifests[rank]}
        if set(communication.values()) != set(calls):
            raise ValueError("Graph communication tasks differ from its declared manifest")
        for call in calls.values():
            if call.operation in {"send", "recv"}:
                assert call.peer is not None  # Validated by validate_manifests.
                identity = (call.group, "p2p", tuple(sorted((rank, call.peer))), call.shape, call.dtype)
                expected_participants[call.order] = {rank, call.peer}
            else:
                # All-to-all participants may have different leading input
                # sizes; the manifest validator already verifies every split.
                shape = call.shape[1:] if call.operation == "all_to_all" else call.shape
                identity = (call.group, call.operation, call.root, shape, call.dtype)
                expected_participants[call.order] = set(groups[call.group].ranks)
            if call.order in identities and identities[call.order] != identity:
                raise ValueError("Joint ordinals must identify one global communication operation")
            identities[call.order] = identity
            participants.setdefault(call.order, set()).add(rank)

        def node(key: str) -> str:
            return f"communication/{communication[key]}" if key in communication else f"rank{rank}/{key}"

        for key, deps in local.items():
            merged = node(key)
            dependencies[merged] = tuple(dict.fromkeys((*dependencies.get(merged, ()), *(node(dep) for dep in deps))))
    if any(participants[order] != expected for order, expected in expected_participants.items()):
        raise ValueError("Every participant in a communication operation must use the same joint ordinal")
    deterministic_topological_order(dependencies)
