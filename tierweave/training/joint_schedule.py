"""Deterministic communication identities for PP and host/device owner updates.

Only metadata is used here. No tensor runtime, process group or clock is read.
The planner expands the same logical PP graph for every data/expert lane, adds
parameter replica collectives, then projects one topological order onto ranks.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import re
from types import MappingProxyType
from typing import Mapping, Protocol, Sequence

from ..core.communication import CommunicationCall, ParallelMesh, validate_manifests
from ..core.parameters import ParameterPlacement
from ..core.layout import BucketLayout, ParameterRegion
from ..core.blocks import BlockPlan
from ..compiler.validation import deterministic_topological_order as _topological


def _integer(value: int, name: str, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < int(positive):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer")


class PipelinePlanMetadata(Protocol):
    global_dependencies: Mapping[str, tuple[str, ...]]
    global_communication: tuple[str, ...]
    manifests: Mapping[int, tuple[CommunicationCall, ...]]


@dataclass(frozen=True)
class JointCommunicationPlan:
    # Original PP ordinal -> ordinal in the combined schedule.
    pp_orders: Mapping[int, int]
    # Tokens accepted by UpdateGraphBuilder, plus the final "commit" fence.
    # Device singleton publications retain reserved slots without a collective;
    # CPU publications retain their logical call even when its transport is a no-op.
    update_orders: Mapping[str, int]
    manifests: Mapping[int, tuple[CommunicationCall, ...]]
    global_dependencies: Mapping[str, tuple[str, ...]]
    global_order: tuple[str, ...]
    communication_nodes: tuple[str, ...]
    block_orders: Mapping[tuple[int, int, str, str], int] = field(default_factory=dict)

    @property
    def commit_order(self) -> int:
        return self.update_orders["commit"]


def normalize_block_plans(
    mesh: ParallelMesh, block_plans: Mapping[int, Sequence[BlockPlan]],
) -> Mapping[int, tuple[BlockPlan, ...]]:
    """Freeze the complete rank registry and match every declared participant.

    Invocation IDs identify the same communication site within its group. Pure
    blocks and rank-local resource demands may differ; actual phase protocols
    must match. The backward signature includes the activation replay policy.
    """
    if (not isinstance(block_plans, Mapping) or set(block_plans) != set(range(mesh.world_size))
            or any(isinstance(rank, bool) or not isinstance(rank, int) for rank in block_plans)):
        raise ValueError("Block plans must describe every global rank exactly once")
    groups = {group.name: group for group in mesh.groups()}
    result: dict[int, tuple[BlockPlan, ...]] = {}
    sites: dict[tuple[str, str, str], dict[int, object]] = {}
    for rank in range(mesh.world_size):
        plans = tuple(block_plans[rank])
        if not plans or any(not isinstance(plan, BlockPlan) for plan in plans):
            raise ValueError("Each rank needs a nonempty ordered sequence of BlockPlan values")
        if len({plan.id for plan in plans}) != len(plans):
            raise ValueError("Block plan ids must be unique on each rank")
        result[rank] = plans
        for plan in plans:
            for phase in ("forward", "backward"):
                contract = plan.contract(phase)
                if contract is None:
                    continue
                group = groups.get(contract.group)
                if group is None or rank not in group.ranks:
                    raise ValueError(f"Block {plan.id!r} uses an unknown group or a nonparticipant rank")
                if plan.precision is not None and plan.precision.adapter is not None:
                    plan.precision.adapter.validate_participants(
                        group.ranks, phase=phase,
                        replay=phase == "backward" and plan.activation_policy == "recompute",
                    )
                sites.setdefault((contract.group, plan.id, phase), {})[rank] = contract
    for (group, invocation, phase), participants in sites.items():
        if set(participants) != set(groups[group].ranks):
            raise ValueError(f"Block {invocation!r} {phase} is missing a participant of {group!r}")
        reference = next(iter(participants.values()))
        if any(contract != reference for contract in participants.values()):
            raise ValueError(f"Block {invocation!r} {phase} protocol or replay policy differs across participants")
    return MappingProxyType(result)


def plan_joint_communication(
    mesh: ParallelMesh,
    pipeline_plan: PipelinePlanMetadata,
    placements: Sequence[ParameterPlacement],
    *, microbatches: int,
    parameter_order: Sequence[str],
    statistics: bool = True,
    clipping: bool = False,
    host_statistics: bool = False,
    buckets: Sequence[BucketLayout] | None = None,
    block_plans: Mapping[int, Sequence[BlockPlan]] | None = None,
) -> JointCommunicationPlan:
    """Interleave stage-ready reductions with the PP drain without a global barrier.

    A reduction's abstract readiness is conservatively the final backward of
    its whole stage on every replica. The local graph may expose the parameter
    gradient earlier, but must obey the assigned order. Ready PP transfers have
    precedence, so reduction ordering does not deliberately delay an already
    ready upstream activation gradient.

    A paired pipeline exchange occupies one ordinal: its constituent transfers
    are posted together and must not acquire sequential completion edges here.
    Publication order follows the supplied bucket order (legacy parameters are
    singleton buckets). This is also the order used
    for bounded optimizer windows, avoiding a cycle in which an early slot is
    held waiting for a later slot's publication. The final commit collective
    follows all publications and all old-version PP calls. Its actual local
    task must additionally depend on CPU commits and buffer retirement.
    A singleton device-gradient group publishes locally without a broadcast
    manifest. CPU buckets retain a logical publication call even for singleton
    groups; their backend skips the singleton data transfer.

    The input pipeline must be built with ``synchronize_step=False``. The
    integrated optimizer statistics and final commit fence replace that fence.
    Optional block plans insert whole forward/backward protocols into their
    stage operation, including replay inside the backward contract. They do not
    split a fused kernel or introduce inferred communication calls.
    Clipping reserves one FP32 SUM for squared norms and nonfinite flags.
    Finite-only statistics reserve one FP32 MAX flag collective. The global
    bucket layout selects the same CPU/device statistics domain on every rank.
    """
    _integer(microbatches, "microbatches", positive=True)
    if any(not isinstance(value, bool) for value in (statistics, clipping, host_statistics)):
        raise TypeError("statistics, clipping and host_statistics must be bools")
    statistics = statistics or clipping
    blocks = None if block_plans is None else normalize_block_plans(mesh, block_plans)
    registry = {placement.key: placement for placement in placements}
    if len(registry) != len(placements):
        raise ValueError("Parameter placement keys must be globally unique")
    parameter_order = tuple(parameter_order)
    if len(set(parameter_order)) != len(parameter_order) or set(parameter_order) != set(registry):
        raise ValueError("parameter_order must contain every registry key exactly once")
    groups = {group.name: group for group in mesh.groups()}
    for placement in placements:
        group = groups.get(placement.group)
        if group is None or placement.owner_rank not in group.ranks:
            raise ValueError(f"Invalid replica group/owner for {placement.key}")
        if placement.stage >= mesh.pp_degree or any(
            mesh.coordinates(rank)[1] != placement.stage for rank in group.ranks
        ):
            raise ValueError(f"Parameter {placement.key} spans pipeline stages")

    if buckets is None:
        buckets = tuple(BucketLayout(
            key, (key,), registry[key].group, registry[key].stage, registry[key].owner_rank,
            registry[key].dtype, "resident", math.prod(registry[key].shape),
            (ParameterRegion(key, 0, math.prod(registry[key].shape), registry[key].shape),),
        ) for key in parameter_order)
    else:
        buckets = tuple(buckets)
    if (any(not isinstance(bucket, BucketLayout) for bucket in buckets)
            or len({bucket.id for bucket in buckets}) != len(buckets)
            or tuple(key for bucket in buckets for key in bucket.keys) != parameter_order):
        raise ValueError("Buckets must cover the global parameter order exactly once")
    host_statistics = host_statistics or any(bucket.gradient_residency == "cpu" for bucket in buckets)
    for bucket in buckets:
        for region in bucket.regions:
            placement = registry[region.key]
            if (placement.group, placement.stage, placement.owner_rank, placement.dtype, placement.shape) != (
                bucket.group, bucket.stage, bucket.owner_rank, bucket.dtype, region.shape
            ):
                raise ValueError(f"Bucket {bucket.id} differs from member placement {region.key}")

    logical = dict(pipeline_plan.global_dependencies)
    operations = {node for node in logical
                  if re.fullmatch(r"pipeline\.stage\d+\.mb\d+\.(forward|backward)", node)}
    expected_operations = {f"pipeline.stage{stage}.mb{microbatch}.{phase}"
                           for stage in range(mesh.pp_degree)
                           for microbatch in range(microbatches)
                           for phase in ("forward", "backward")}
    if operations != expected_operations:
        raise ValueError("Pipeline stage/microbatch count does not match its logical graph")
    transfer_names = tuple(pipeline_plan.global_communication)
    if len(set(transfer_names)) != len(transfer_names) or set(transfer_names) - logical.keys():
        raise ValueError("Invalid pipeline communication metadata")
    _topological(logical)
    expected_ranks = set(range(mesh.world_size))
    if set(pipeline_plan.manifests) != expected_ranks:
        raise ValueError("Pipeline manifest must describe every rank")
    if any(call.operation not in {"send", "recv", "batch_p2p"}
           for calls in pipeline_plan.manifests.values() for call in calls):
        raise ValueError("Joint planner requires a pipeline without its own step fence")
    validate_manifests(mesh.groups(), pipeline_plan.manifests)

    dependencies: dict[str, tuple[str, ...]] = {}
    priority: dict[str, tuple[int, int]] = {}
    pp_nodes: dict[int, str] = {}
    lanes = mesh.expert_dp_degree * mesh.ep_degree

    def lane_node(replica: int, local: int, node: str) -> str:
        return f"pp/replica{replica}/local{local}/{node}"

    for replica in range(mesh.expert_dp_degree):
        for local in range(mesh.ep_degree):
            for node, deps in logical.items():
                full = lane_node(replica, local, node)
                dependencies[full] = tuple(lane_node(replica, local, dep) for dep in deps)
            for index, node in enumerate(transfer_names):
                old_order = index * lanes + replica * mesh.ep_degree + local
                full = lane_node(replica, local, node)
                pp_nodes[old_order] = full
                priority[full] = (0, old_order)
    seen_pp_orders = {call.order for calls in pipeline_plan.manifests.values() for call in calls}
    if seen_pp_orders != set(pp_nodes):
        raise ValueError("Pipeline transfer ordinals do not match its global logical graph")

    block_nodes: dict[tuple[int, int, str, str], str] = {}
    block_contracts = {}
    if blocks is not None:
        for rank, plans in blocks.items():
            replica, stage, local = mesh.coordinates(rank)
            for microbatch in range(microbatches):
                for phase in ("forward", "backward"):
                    stage_node = lane_node(replica, local, f"pipeline.stage{stage}.mb{microbatch}.{phase}")
                    previous = dependencies[stage_node]
                    sequence = plans if phase == "forward" else tuple(reversed(plans))
                    for plan in sequence:
                        contract = plan.contract(phase)
                        if contract is None:
                            continue
                        # A shared node joins every participant's input and
                        # stage-order dependencies. Reversed per-rank protocol
                        # order therefore becomes a visible dependency cycle.
                        node = f"block/{(contract.group, plan.id, microbatch, phase)!r}"
                        dependencies[node] = tuple(dict.fromkeys((*dependencies.get(node, ()), *previous)))
                        if node not in block_contracts:
                            priority[node] = (0, len(pp_nodes) + len(block_contracts))
                            block_contracts[node] = contract
                        block_nodes[rank, microbatch, plan.id, phase] = node
                        previous = (node,)
                    dependencies[stage_node] = previous

    def last_backward(rank: int) -> str:
        replica, stage, local = mesh.coordinates(rank)
        logical_id = f"pipeline.stage{stage}.mb{microbatches - 1}.backward"
        node = lane_node(replica, local, logical_id)
        if node not in dependencies:
            raise ValueError("Pipeline microbatch count does not match its logical graph")
        return node

    update_nodes: dict[str, str] = {}
    previous_publication: str | None = None
    for index, bucket in enumerate(buckets):
        key = bucket.id
        reduction = f"reduce/{key}"
        # The abstract PP graph exposes stage boundaries. Every bucket member
        # contributes a prerequisite here; the lowered rank graph additionally
        # certifies its actual final gradient contribution and reader releases.
        dependencies[reduction] = tuple(dict.fromkeys(
            last_backward(rank) for member in bucket.keys for rank in groups[registry[member].group].ranks
        ))
        priority[reduction] = (1, index)
        update_nodes[reduction] = reduction
    if statistics:
        reduction_nodes = tuple(f"reduce/{bucket.id}" for bucket in buckets)
        dependencies["statistics"] = reduction_nodes
        priority["statistics"] = (3, 0)
        update_nodes["statistics"] = "statistics"
    for index, bucket in enumerate(buckets):
        key = bucket.id
        publication = f"publish/{key}"
        deps = [f"reduce/{key}"]
        if statistics:
            deps.append("statistics")
        if previous_publication is not None:
            deps.append(previous_publication)
        dependencies[publication] = tuple(deps)
        priority[publication] = (3, index + 1)
        update_nodes[publication] = publication
        previous_publication = publication
    dependencies["commit"] = tuple(dict.fromkeys(
        [*(f"publish/{bucket.id}" for bucket in buckets),
         *(last_backward(rank) for rank in range(mesh.world_size))]
    ))
    priority["commit"] = (4, 0)
    update_nodes["commit"] = "commit"

    order = _topological(dependencies, priority)
    comm_set = set(pp_nodes.values()) | set(update_nodes.values()) | set(block_contracts)
    communication = tuple(node for node in order if node in comm_set)
    assigned = {node: index for index, node in enumerate(communication)}
    pp_orders = {old: assigned[node] for old, node in pp_nodes.items()}
    update_orders = {token: assigned[node] for token, node in update_nodes.items()}
    block_orders = {site: assigned[node] for site, node in block_nodes.items()}
    manifests = {
        rank: [replace(call, order=pp_orders[call.order]) for call in calls]
        for rank, calls in pipeline_plan.manifests.items()
    }
    for (rank, _, _, _), node in block_nodes.items():
        contract = block_contracts[node]
        manifests[rank].append(CommunicationCall(
            assigned[node], contract.group, "fused", (), "fused", fused=contract,
        ))
    for bucket in buckets:
        key = bucket.id
        group = groups[bucket.group]
        domain = "cpu" if bucket.gradient_residency == "cpu" else "device"
        for rank in group.ranks:
            manifests[rank].append(CommunicationCall(
                update_orders[f"reduce/{key}"], bucket.group, "reduce",
                (bucket.numel,), bucket.grad_storage_dtype, root=bucket.owner_rank, domain=domain,
                communication_queue=bucket.group if domain == "device" else None,
            ))
            if group.size > 1 or bucket.gradient_residency == "cpu":
                manifests[rank].append(CommunicationCall(
                    update_orders[f"publish/{key}"], bucket.group, "broadcast",
                    (bucket.numel,), bucket.dtype, root=bucket.owner_rank, domain=domain,
                    communication_queue=bucket.group if domain == "device" else None,
                ))
    for calls in manifests.values():
        if statistics:
            domain = "cpu" if host_statistics else "device"
            calls.append(CommunicationCall(update_orders["statistics"], "world",
                                           "all_reduce_sum" if clipping else "all_reduce_max",
                                           (2,) if clipping else (1,), "float32", domain=domain))
        calls.append(CommunicationCall(update_orders["commit"], "world", "all_reduce_sum", (1,), "float32"))
    frozen_manifests = {rank: tuple(sorted(calls, key=lambda call: call.order)) for rank, calls in manifests.items()}
    validate_manifests(mesh.groups(), frozen_manifests)
    return JointCommunicationPlan(
        MappingProxyType(pp_orders), MappingProxyType(update_orders), MappingProxyType(frozen_manifests),
        MappingProxyType(dependencies), order, communication, MappingProxyType(block_orders),
    )
