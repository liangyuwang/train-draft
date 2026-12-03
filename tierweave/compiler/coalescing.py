"""Plan explicit collective batches without inspecting actions or tensors.

``propose_collective_batches`` finds local candidates. Distributed callers must
agree their boundaries before ``rewrite_collective_batches`` and certify the
resulting graphs together. No decision depends on runtime readiness or timing.
The rewrite preserves value dependencies through context projection, without
adding host tasks or synchronization to recover individual member results.
"""
from __future__ import annotations

from dataclasses import replace
import math
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..core.communication import CommunicationCall
from ..core.graph import Lane, Task, TaskContext, TaskGraph


_OPERATIONS = frozenset({"reduce", "broadcast", "all_reduce_sum", "all_reduce_max"})
_DTYPE_BYTES = {
    "bool": 1, "uint8": 1, "int8": 1, "int32": 4, "int64": 8,
    "float16": 2, "bfloat16": 2, "float32": 4, "float64": 8,
}


def _metadata(
    graph: TaskGraph, manifest: Sequence[CommunicationCall],
) -> tuple[dict[int, Task], tuple[CommunicationCall, ...]]:
    graph.validate()
    calls = tuple(manifest)
    if any(not isinstance(call, CommunicationCall) for call in calls):
        raise TypeError("Collective planning requires CommunicationCall metadata")
    orders = tuple(call.order for call in calls)
    if orders != tuple(sorted(set(orders))):
        raise ValueError("Collective planning requires a strictly ordered manifest")
    tasks = {task.communication_order: task for task in graph.tasks.values()
             if task.communication_order is not None}
    if set(tasks) != set(orders):
        raise ValueError("Graph communication tasks differ from the planning manifest")
    for call in calls:
        task = tasks[call.order]
        if (task.communication_domain != call.domain or task.communication_queue != call.communication_queue
                or task.fused != call.fused
                or task.coalesced != tuple(member.order for member in call.coalesced)):
            raise ValueError("Graph communication metadata differs from the planning manifest")
    return tasks, tuple(call for call in calls if call.domain == "device")


def _candidate_key(task: Task, call: CommunicationCall) -> tuple[Any, ...] | None:
    # Resources cannot silently change from per-operation admission to one
    # aggregate reservation. A future strategy can prove an explicit envelope.
    if (task.lane is not Lane.COMM or task.resources or task.fused is not None or task.coalesced
            or task.communication_queue != call.group or call.operation not in _OPERATIONS
            or call.coalesced or call.dtype not in _DTYPE_BYTES or call.domain != "device"):
        return None
    return (call.group, call.operation, call.dtype, task.priority, tuple(sorted(task.dependencies)))


def _consumer_proofs(
    graph: TaskGraph, eligible: frozenset[str],
) -> tuple[dict[str, int], dict[str, int], dict[str, frozenset[str]]]:
    # Track only candidate collective ancestors. Full transitive task sets grow
    # quadratically with pipeline/microbatch graphs; integer masks remain
    # bounded by the number of eligible communication operations instead.
    bits = {key: 1 << index for index, key in enumerate(sorted(eligible))}
    ancestors: dict[str, int] = {}
    consumers: dict[str, set[str]] = {key: set() for key in eligible}
    for key in graph.topological_order():
        mask = 0
        for parent in graph.tasks[key].dependencies:
            mask |= ancestors[parent] | bits.get(parent, 0)
            if parent in consumers:
                consumers[parent].add(key)
        ancestors[key] = mask
    return bits, ancestors, {key: frozenset(values) for key, values in consumers.items()}


def _preserves_consumers(
    member_ids: frozenset[str],
    proofs: tuple[dict[str, int], dict[str, int], dict[str, frozenset[str]]],
) -> bool:
    bits, ancestors, consumers = proofs
    mask = sum(bits[key] for key in member_ids)
    external = frozenset().union(*(consumers[key] for key in member_ids)) - member_ids
    return all(ancestors[key] & mask == mask for key in external)


def propose_collective_batches(
    graph: TaskGraph, manifest: Sequence[CommunicationCall], *, eligible_task_ids: Iterable[str],
    max_ops: int, max_bytes: int, preserve_consumers: bool = True,
) -> tuple[tuple[int, ...], ...]:
    """Propose bounded contiguous batches with identical declared producers.

    By default, every external consumer must already depend on every member
    through explicit data edges. ``preserve_consumers=False`` permits a shared
    completion boundary, while still refusing to wait for a different producer.
    Implicit communication ordering is never used to justify consumer safety.
    Tasks with resource claims are left unchanged. Candidates are local offers,
    not permission to bypass participant agreement or joint certification.
    """
    if type(max_ops) is not int or max_ops < 2:
        raise ValueError("Collective batch max_ops must be an integer of at least two")
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("Collective batch max_bytes must be a positive integer")
    if type(preserve_consumers) is not bool:
        raise TypeError("preserve_consumers must be a bool")
    if isinstance(eligible_task_ids, (str, bytes)):
        raise TypeError("eligible_task_ids must be a collection of task ids")
    eligible = frozenset(eligible_task_ids)
    if any(not isinstance(key, str) for key in eligible) or eligible - graph.tasks.keys():
        raise ValueError("Eligible collective tasks must exist in the graph")
    tasks, calls = _metadata(graph, manifest)
    proofs = _consumer_proofs(graph, eligible) if preserve_consumers else None
    result: list[tuple[int, ...]] = []
    index = 0
    while index < len(calls):
        first = calls[index]
        task = tasks[first.order]
        key = _candidate_key(task, first) if task.id in eligible else None
        if key is None:
            index += 1
            continue
        members: list[CommunicationCall] = []
        byte_count = 0
        for call in calls[index:index + max_ops]:
            member = tasks[call.order]
            if member.id not in eligible or _candidate_key(member, call) != key:
                break
            size = math.prod(call.shape) * _DTYPE_BYTES[call.dtype]
            if byte_count + size > max_bytes:
                break
            members.append(call)
            byte_count += size
        selected = 0
        for length in range(len(members), 1, -1):
            ids = frozenset(tasks[call.order].id for call in members[:length])
            if proofs is None or _preserves_consumers(ids, proofs):
                result.append(tuple(call.order for call in members[:length]))
                selected = length
                break
        index += selected or 1
    return tuple(result)


def _project_action(
    action: Callable[[TaskContext], Any], aliases: Mapping[str, str],
) -> Callable[[TaskContext], Any]:
    def projected(context: TaskContext) -> Any:
        aggregate_ids = frozenset(aliases.values())
        values = {key: value for key, value in context.values.items() if key not in aggregate_ids}
        for original, aggregate in aliases.items():
            if aggregate in context.values:
                values[original] = context.values[aggregate][original]
        return action(replace(context, values=MappingProxyType(values)))
    return projected


def rewrite_collective_batches(
    graph: TaskGraph, manifest: Sequence[CommunicationCall], batches: Sequence[Sequence[int]],
    action_factory: Callable[[tuple[Task, ...]], Callable[[TaskContext], Any]],
) -> tuple[TaskGraph, tuple[CommunicationCall, ...]]:
    """Replace agreed candidates with atomic tasks and preserve member values.

    ``action_factory`` receives the original tasks in collective order and must
    return an action producing ``{original_task_id: result}``. The caller owns
    runtime batching and aggregate completion tracking. This transformation
    validates readiness and ordering, but consumer coarsening is the caller's
    explicit policy choice; use the proposal API to preserve those boundaries.
    The input graph is never mutated and the result needs fresh certification.
    """
    if not callable(action_factory):
        raise TypeError("Collective action_factory must be callable")
    tasks, device_calls = _metadata(graph, manifest)
    calls = {call.order: call for call in manifest}
    device_orders = tuple(call.order for call in device_calls)
    aliases: dict[str, str] = {}
    replacements: dict[str, Task] = {}
    aggregate_calls: dict[int, CommunicationCall] = {}
    removed: set[int] = set()
    for requested in batches:
        orders = tuple(requested)
        if (len(orders) < 2 or any(type(order) is not int for order in orders)
                or orders != tuple(sorted(set(orders))) or any(order not in tasks for order in orders)
                or removed.intersection(orders)):
            raise ValueError("Collective batches require distinct ordered member ordinals")
        if orders[0] not in device_orders:
            raise ValueError("Collective batches require device communication")
        start = device_orders.index(orders[0])
        if device_orders[start:start + len(orders)] != orders:
            raise ValueError("Collective batches must be contiguous in device submission order")
        members = tuple(tasks[order] for order in orders)
        key = _candidate_key(members[0], calls[orders[0]])
        if key is None or any(_candidate_key(task, calls[order]) != key for task, order in zip(members, orders)):
            raise ValueError("Collective batch members require matching producers, queue, operation and priority")
        identifier = f"{members[0].id}/coalesced"
        if identifier in graph.tasks or identifier in aliases.values():
            raise ValueError("Collective batch task id collides with an existing task")
        action = action_factory(members)
        if not callable(action):
            raise TypeError("Collective action_factory must return a callable")
        replacements[members[0].id] = replace(
            members[0], id=identifier, action=action,
            estimated_seconds=sum(task.estimated_seconds for task in members), coalesced=orders,
        )
        aliases.update((task.id, identifier) for task in members)
        first = calls[orders[0]]
        aggregate_calls[orders[0]] = CommunicationCall(
            first.order, first.group, "coalesced", (), first.dtype,
            communication_queue=first.group, coalesced=tuple(calls[order] for order in orders),
        )
        removed.update(orders)

    result = TaskGraph(scheduling=graph.scheduling, communication_concurrency=graph.communication_concurrency)
    for original in graph.tasks.values():
        if original.id in aliases and original.id not in replacements:
            continue
        task = replacements.get(original.id, original)
        dependencies = tuple(dict.fromkeys(aliases.get(key, key) for key in task.dependencies))
        value_aliases = {key: aliases[key] for key in task.dependencies if key in aliases}
        if value_aliases:
            task = replace(task, action=_project_action(task.action, MappingProxyType(value_aliases)))
        result.add(replace(task, dependencies=dependencies))
    rewritten = tuple(aggregate_calls.get(call.order, call) for call in manifest
                      if call.order not in removed or call.order in aggregate_calls)
    result.validate()
    return result, rewritten


__all__ = ["propose_collective_batches", "rewrite_collective_batches"]
