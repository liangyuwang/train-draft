"""Pure dependency and communication validation for compiled rank graphs.

Only core contracts and serializable metadata are inspected. No execution,
tensor operations, model adapters or training policy are imported here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
from typing import Mapping, Sequence

from ..core.communication import SHARD_COLLECTIVES, CommunicationCall, ParallelLayout, validate_manifests
from ..core.graph import TaskGraph
from ..core.fused import FusedOpContract, ordered_completion_predecessors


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
    launch_dependencies: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    fused_tasks: Mapping[str, FusedOpContract] = field(default_factory=dict)
    # Plain tuples remain pickle-friendly for the Gloo control exchange.
    scheduling: tuple[tuple[tuple[str, int], ...], int] | None = None
    communication_domains: Mapping[str, str] = field(default_factory=dict)
    communication_queues: Mapping[str, str] = field(default_factory=dict)
    communication_concurrency: bool = True
    coalesced_tasks: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    communication_temporary_bytes: Mapping[str, int] = field(default_factory=dict)


def describe_rank_graph(graph: TaskGraph) -> RankGraphDescription:
    plan = graph.execution_plan()
    return RankGraphDescription(
        dict(plan.dependencies),
        {key: task.communication_order for key, task in graph.tasks.items()
         if task.communication_order is not None},
        dict(plan.launch_dependencies),
        {key: task.fused for key, task in graph.tasks.items() if task.fused is not None},
        None if graph.scheduling is None else (
            tuple(sorted(graph.scheduling.capacities.items())), graph.scheduling.max_in_flight,
        ),
        {key: task.communication_domain for key, task in graph.tasks.items()
         if task.communication_order is not None},
        {key: task.communication_queue for key, task in graph.tasks.items()
         if task.communication_queue is not None},
        graph.communication_concurrency,
        {key: task.coalesced for key, task in graph.tasks.items() if task.coalesced},
        {key: task.resources["communication_temporary_bytes"] for key, task in graph.tasks.items()
         if "communication_temporary_bytes" in task.resources},
    )


def validate_joint_graphs(
    mesh: ParallelLayout,
    descriptions: Mapping[int, RankGraphDescription],
    manifests: Mapping[int, Sequence[CommunicationCall]],
) -> None:
    """Validate complete rank graphs, including their local compute and lifetime gates.

    Joint communication ordinals identify one atomic operation, or matching
    reductions, publications or shard collectives over disjoint groups. Matching
    completions are merged per group; launch/readiness nodes stay
    rank-local. A launch-order edge never becomes a prior-completion edge.
    Fused graphs include deterministic lane and resource admission dependencies
    in their descriptions, so those waits also participate in cycle detection.
    """
    if set(descriptions) != set(range(mesh.world_size)):
        raise ValueError("A graph description is required for every global rank")
    modes = [description.communication_concurrency for description in descriptions.values()]
    if any(type(mode) is not bool for mode in modes) or len(set(modes)) != 1:
        raise ValueError("All rank graphs must agree on the communication concurrency mode")
    communication_concurrency = modes[0]
    groups = mesh.groups()
    validate_manifests(groups, manifests, communication_concurrency=communication_concurrency)
    identities: dict[int, dict[str, tuple[object, ...]]] = {}
    ordinal_batches: dict[int, tuple[int, ...]] = {}
    participants: dict[tuple[int, str], set[int]] = {}
    expected_participants: dict[tuple[int, str], set[int]] = {}
    members = {group.name: set(group.ranks) for group in groups}
    dependencies: dict[str, tuple[str, ...]] = {}
    collective_launches: dict[str, list[str]] = {}
    for rank, description in descriptions.items():
        local = {key: tuple(deps) for key, deps in description.dependencies.items()}
        communication = dict(description.communication_tasks)
        domains = {key: description.communication_domains.get(key, "device") for key in communication}
        if (set(description.communication_domains) - communication.keys()
                or any(domain not in {"device", "cpu"} for domain in domains.values())):
            raise ValueError("Invalid rank-graph communication domains")
        fused = dict(description.fused_tasks)
        if set(fused) - communication.keys() or any(not isinstance(value, FusedOpContract) for value in fused.values()):
            raise ValueError("Fused contracts must identify declared communication tasks")
        if fused and description.scheduling is None:
            raise ValueError("Fused graphs require certified scheduling limits")
        coalesced = dict(description.coalesced_tasks)
        if (set(coalesced) - communication.keys() or any(
            not isinstance(orders, tuple) or len(orders) < 2
            or any(type(order) is not int or order < 0 for order in orders)
            or orders != tuple(sorted(set(orders))) or communication[key] != orders[0]
            or domains[key] != "device" or key in fused
            for key, orders in coalesced.items()
        )):
            raise ValueError("Invalid rank-graph coalesced communication members")
        queues = dict(description.communication_queues)
        if (set(queues) - communication.keys() or any(
            not isinstance(queue, str) or not queue.strip() or domains[key] != "device" or key in fused
            for key, queue in queues.items()
        )):
            raise ValueError("Invalid rank-graph communication queues")
        if communication_concurrency and queues and description.scheduling is None:
            raise ValueError("Concurrent communication graphs require certified scheduling limits")
        if set(description.launch_dependencies) - local.keys():
            raise ValueError("Launch dependency task is missing from its rank graph")
        launches = {key: tuple(description.launch_dependencies.get(key, ())) for key in local}
        if set(communication) - local.keys():
            raise ValueError("Communication task is missing from its rank graph")
        if len(set(communication.values())) != len(communication):
            raise ValueError("Rank graph has duplicate communication ordinals")
        for ordinal in communication.values():
            if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
                raise ValueError("communication ordinal must be a nonnegative integer")
        for domain in ("device", "cpu"):
            sequence = sorted((key for key in communication if domains[key] == domain),
                              key=communication.__getitem__)
            completion_predecessors = ordered_completion_predecessors(
                [fused.get(key) for key in sequence], [queues.get(key) for key in sequence],
                concurrent=communication_concurrency,
            )
            for index, current in enumerate(sequence):
                local[current] = tuple(dict.fromkeys((
                    *local[current], *(sequence[previous] for previous in completion_predecessors[index]),
                )))
            for previous, current in zip(sequence, sequence[1:]):
                launches[current] = tuple(dict.fromkeys((*launches[current], previous)))
        deterministic_topological_order({
            key: tuple(dict.fromkeys((*deps, *launches[key]))) for key, deps in local.items()
        })
        calls = {call.order: call for call in manifests[rank]}
        if set(communication.values()) != set(calls):
            raise ValueError("Graph communication tasks differ from its declared manifest")
        temporary = description.communication_temporary_bytes
        if any(key not in local or type(size) is not int or size <= 0 for key, size in temporary.items()):
            raise ValueError("Invalid rank-graph communication_temporary_bytes")
        if description.scheduling is None and len({domains.get(key) for key in temporary}) > 1:
            raise ValueError("Sharing communication_temporary_bytes across task domains requires a SchedulingPolicy")
        if temporary and description.scheduling is not None:
            capacity = dict(description.scheduling[0]).get("communication_temporary_bytes", 0)
            if type(capacity) is not int or max(temporary.values()) > capacity:
                raise ValueError("Task exceeds scheduling capacity for communication_temporary_bytes")
        for key, ordinal in communication.items():
            if fused.get(key) != calls[ordinal].fused:
                raise ValueError("Graph fused contract differs from its declared manifest")
            if domains[key] != calls[ordinal].domain:
                raise ValueError("Graph communication domain differs from its declared manifest")
            if queues.get(key) != calls[ordinal].communication_queue:
                raise ValueError("Graph communication queue differs from its declared manifest")
            if coalesced.get(key, ()) != tuple(member.order for member in calls[ordinal].coalesced):
                raise ValueError("Graph coalesced members differ from its declared manifest")
            if temporary.get(key, 0) < calls[ordinal].temporary_bytes:
                raise ValueError(f"Task {key!r} must reserve at least {calls[ordinal].temporary_bytes} "
                                 "communication_temporary_bytes")
        for call in calls.values():
            member_orders = tuple(member.order for member in call.coalesced) or (call.order,)
            for member_order in member_orders:
                previous_batch = ordinal_batches.setdefault(member_order, member_orders)
                if previous_batch != member_orders:
                    raise ValueError("Joint coalesced member ordinals require matching batch boundaries")
            operation_key = (call.order, call.group)
            if call.operation == "fused":
                identity = (call.group, "fused", call.fused)
                expected_participants[operation_key] = members[call.group]
            elif call.operation == "coalesced":
                identity = (call.group, "coalesced", tuple(member.root for member in call.coalesced),
                            tuple((member.order, member.operation, member.shape, member.dtype, member.domain)
                                  for member in call.coalesced), call.dtype, call.domain)
                expected_participants[operation_key] = members[call.group]
            elif call.operation == "batch_p2p":
                # The manifest validator verifies complementary message order.
                # Preserve that order in the canonical identity and collapse
                # the whole bidirectional exchange, never its individual waits.
                messages = tuple(
                    (rank if message.direction == "send" else message.peer,
                     message.peer if message.direction == "send" else rank,
                     message.shape, message.dtype)
                    for message in call.transfers
                )
                identity = (call.group, "batch_p2p", messages)
                expected_participants[operation_key] = {rank, call.transfers[0].peer}
            elif call.operation in {"send", "recv"}:
                assert call.peer is not None  # Validated by validate_manifests.
                identity = (call.group, "p2p", tuple(sorted((rank, call.peer))), call.shape, call.dtype)
                expected_participants[operation_key] = {rank, call.peer}
            else:
                # All-to-all participants may have different leading input
                # sizes; the manifest validator already verifies every split.
                shape = call.shape[1:] if call.operation == "all_to_all" else call.shape
                identity = (call.group, call.operation, call.root, shape, call.dtype, call.domain)
                if call.operation in SHARD_COLLECTIVES:
                    # Group-local rank order is already checked against each process group.
                    identity += (call.output_shape, call.reduction, call.temporary_bytes)
                expected_participants[operation_key] = members[call.group]
            simultaneous = identities.setdefault(call.order, {})
            if call.group in simultaneous:
                if simultaneous[call.group] != identity:
                    raise ValueError("Joint ordinals must identify one global communication operation")
            else:
                for other_group, other in simultaneous.items():
                    shardable = call.operation in {"reduce", "broadcast", "all_reduce_sum", *SHARD_COLLECTIVES} or (
                        call.operation == "coalesced" and all(
                            member.operation in {"reduce", "broadcast"} for member in call.coalesced))
                    if (not shardable or other[1] != call.operation
                            or other[3:] != identity[3:]
                            or not members[other_group].isdisjoint(members[call.group])):
                        raise ValueError("Joint ordinals must identify one global communication operation "
                                         "or matching reductions, publications or shard collectives on disjoint groups")
                simultaneous[call.group] = identity
            participants.setdefault(operation_key, set()).add(rank)

        def completion(key: str) -> str:
            if key in communication:
                ordinal = communication[key]
                return f"communication/{ordinal}/{calls[ordinal].group}"
            return f"done/rank{rank}/{key}"

        def launch(key: str) -> str:
            return f"launch/rank{rank}/{key}"

        for key, deps in local.items():
            start = launch(key)
            dependencies[start] = tuple(dict.fromkeys((
                *(completion(dep) for dep in deps), *(launch(dep) for dep in launches[key]),
            )))
            merged = completion(key)
            if key in communication:
                # Ordinals are unique on a rank. Append each participant
                # once instead of copying the growing tuple on every rank.
                collective_launches.setdefault(merged, []).append(start)
            else:
                dependencies[merged] = (start,)
    if any(participants[order] != expected for order, expected in expected_participants.items()):
        raise ValueError("Every participant in a communication operation must use the same joint ordinal")
    dependencies.update((node, tuple(starts)) for node, starts in collective_launches.items())
    del collective_launches
    deterministic_topological_order(dependencies)


def certify_rank_graph(
    mesh: ParallelLayout, rank: int, graph: TaskGraph,
    descriptions: Mapping[int, RankGraphDescription],
    manifests: Mapping[int, Sequence[CommunicationCall]],
) -> TaskGraph:
    """Certify a local snapshot against complete, explicitly gathered metadata.

    Applications gather descriptions/manifests over their control group before
    calling this function on every rank. This function does no communication or
    execution. The certificate covers declared structure, not kernel semantics
    or backend availability; registered implementations remain trusted code.
    """
    mesh.stage_of(rank)
    snapshot = graph.copy()
    if descriptions.get(rank) != describe_rank_graph(snapshot):
        raise ValueError("Local graph differs from the description being certified")
    validate_joint_graphs(mesh, descriptions, manifests)
    snapshot.fused_certificate = snapshot.execution_signature()
    return snapshot


def certify_distributed_graphs(
    mesh: ParallelLayout, graphs: Mapping[int, TaskGraph],
    manifests: Mapping[int, Sequence[CommunicationCall]],
) -> dict[int, TaskGraph]:
    """Return certified snapshots when all rank graphs are available locally."""
    snapshots = {rank: graph.copy() for rank, graph in graphs.items()}
    descriptions = {rank: describe_rank_graph(graph) for rank, graph in snapshots.items()}
    validate_joint_graphs(mesh, descriptions, manifests)
    for graph in snapshots.values():
        graph.fused_certificate = graph.execution_signature()
    return snapshots
