"""Collectively select compiler-proposed DP batches before graph certification.

The compiler owns readiness/consumer proofs. This module owns training tensor
bindings and world agreement; the runtime owns NCCL capability and submission.
No local ready-queue timing influences batch membership.
"""
from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from ...compiler.coalescing import propose_collective_batches, rewrite_collective_batches
from ...core.communication import CommunicationCall, ParallelLayout
from ...core.graph import Task, TaskContext
from ..compilation.contracts import CompiledStep


def proposals(plan: CompiledStep) -> tuple[tuple[int, ...], ...]:
    mode, max_ops, max_bytes = plan.coalescing_settings
    return (() if mode == "off" or not plan.collective_inputs else propose_collective_batches(
        plan.graph, plan.manifest, eligible_task_ids=frozenset(plan.collective_inputs),
        max_ops=max_ops, max_bytes=max_bytes, preserve_consumers=mode == "safe",
    ))


def agreed_batches(
    topology: ParallelLayout,
    manifests: Mapping[int, Sequence[CommunicationCall]],
    candidates: Mapping[int, Sequence[tuple[int, ...]]],
) -> dict[int, tuple[tuple[int, ...], ...]]:
    """Intersect exact proposals, including shared ordinals on disjoint groups.

    A batch never covers a wire ordinal that another participating rank keeps
    as an individual call or places in a different batch. This retains the
    joint schedule's global atomic-operation identities.
    """
    ranks = set(range(topology.world_size))
    if set(manifests) != ranks or set(candidates) != ranks:
        raise ValueError("Coalescing agreement requires every global rank")
    calls = {rank: {call.order: call for call in manifest} for rank, manifest in manifests.items()}
    proposed = {rank: set(tuple(batch) for batch in batches) for rank, batches in candidates.items()}
    groups = {group.name: group for group in topology.groups()}
    result: dict[int, list[tuple[int, ...]]] = {rank: [] for rank in ranks}
    for batch in sorted(set().union(*proposed.values())):
        if len(batch) < 2 or tuple(sorted(set(batch))) != batch:
            raise ValueError("Invalid collective batch proposal")
        holders = {rank for rank in ranks if set(batch).intersection(calls[rank])}
        if any(batch not in proposed[rank] or not set(batch) <= calls[rank].keys() for rank in holders):
            continue
        compatible = True
        for rank in holders:
            members = tuple(calls[rank][order] for order in batch)
            group = groups[members[0].group]
            if any(member.group != group.name for member in members):
                compatible = False
                break
            if any(peer not in holders or any(calls[peer].get(order) != member
                   for order, member in zip(batch, members)) for peer in group.ranks):
                compatible = False
                break
        if compatible:
            for rank in holders:
                result[rank].append(batch)
    return {rank: tuple(batches) for rank, batches in result.items()}


def apply_batches(plan: CompiledStep, batches: Sequence[tuple[int, ...]], communicator: Any) -> CompiledStep:
    """Bind trusted tensor accessors, preserving original action result keys."""
    batches = tuple(batches)
    if not batches:
        return replace(plan, coalescing_batches=())
    calls = {call.order: call for call in plan.manifest}

    def action_factory(tasks: tuple[Task, ...]):
        members = tuple(calls[task.communication_order] for task in tasks)
        accessors = tuple(plan.collective_inputs[task.id] for task in tasks)
        keys = tuple(task.id for task in tasks)

        def run(ctx: TaskContext) -> dict[str, Any]:
            tensors = tuple(accessor(ctx) for accessor in accessors)
            values = communicator.collective_batch(ctx, tensors, calls=members)
            return dict(zip(keys, values))

        return run

    graph, manifest = rewrite_collective_batches(plan.graph, plan.manifest, batches, action_factory)
    return replace(plan, graph=graph, manifest=manifest, coalescing_batches=batches)


def negotiate_batches(
    plan: CompiledStep, topology: ParallelLayout, rank: int, control_group: Any,
    *, error: Exception | None = None,
) -> tuple[CompiledStep, dict[int, tuple[tuple[int, ...], ...]], dict[int, tuple[CommunicationCall, ...]]]:
    """All ranks exchange proposal errors before any data collective can run."""
    import torch.distributed as dist

    candidate = ()
    try:
        if error is not None:
            raise error
        candidate = proposals(plan)
    except Exception as failure:
        error = failure
    packet = (rank, candidate, plan.manifest, None if error is None else f"{type(error).__name__}: {error}")
    packets: list[Any] = [None] * topology.world_size
    dist.all_gather_object(packets, packet, group=control_group)
    if {item[0] for item in packets} != set(range(topology.world_size)):
        raise ValueError("Coalescing agreement did not receive every rank")
    errors = [f"rank {item[0]}: {item[3]}" for item in packets if item[3] is not None]
    if errors:
        raise RuntimeError("Collective batch planning failed: " + "; ".join(errors)) from error
    manifests = {item[0]: item[2] for item in packets}
    selected = agreed_batches(topology, manifests, {item[0]: item[1] for item in packets})
    return replace(plan, coalescing_candidates=candidate), selected, manifests


def batch_manifests(
    manifests: Mapping[int, Sequence[CommunicationCall]],
    selected: Mapping[int, Sequence[tuple[int, ...]]],
) -> Mapping[int, tuple[CommunicationCall, ...]]:
    """Project chosen boundaries into the joint plan's wire view."""
    result = {}
    for rank, manifest in manifests.items():
        calls = {call.order: call for call in manifest}
        consumed = {order for batch in selected[rank] for order in batch}
        lowered = [call for call in manifest if call.order not in consumed]
        for batch in selected[rank]:
            members = tuple(calls[order] for order in batch)
            first = members[0]
            lowered.append(CommunicationCall(
                first.order, first.group, "coalesced", (), first.dtype,
                communication_queue=first.communication_queue, coalesced=members,
            ))
        result[rank] = tuple(sorted(lowered, key=lambda call: call.order))
    return MappingProxyType(result)
