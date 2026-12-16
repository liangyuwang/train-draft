"""Deterministic communication identities for PP and host/device owner updates.

Only metadata is used here. No tensor runtime, process group or clock is read.
The planner expands the same logical PP graph for every explicit pipeline path, adds
parameter replica collectives, then projects one topological order onto ranks.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Mapping, Protocol, Sequence

from ...core.communication import CommunicationCall, ParallelLayout, as_parallel_topology, validate_manifests
from ..state.ownership import ParameterPlacement
from ..state.layout import BucketLayout, ParameterRegion
from ..adapters.contracts import BlockPlan
from ...core.pipeline_layout import PipelineLayout
from ...compiler.validation import deterministic_topological_order as _topological
from .validation import validate_optimizer_ownership
from .optimizer_tasks import collective_call, collective_schedule, collective_token
from .owner_transfer import OwnerTransfer
from .sharded import WeightUse, block_weight_transfers
from ..optimizers.distributed import DistributedOptimizerPlan

if TYPE_CHECKING:
    from ..state.sliced_optimizer import SlicedOptimizerPlan


def _integer(value: int, name: str, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < int(positive):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer")


class PipelinePlanMetadata(Protocol):
    global_dependencies: Mapping[str, tuple[str, ...]]
    global_communication: tuple[str, ...]
    manifests: Mapping[int, tuple[CommunicationCall, ...]]
    virtual_chunks: int
    layout: PipelineLayout | None


def bucket_collective_call(
    bucket: BucketLayout, operation: Literal["reduce", "all_reduce_sum", "broadcast"], rank: int, order: int,
) -> CommunicationCall:
    """Describe one admitted call. Publishing uses the weight dtype and can use a different domain from reduction."""
    if operation == "all_reduce_sum":
        owners = bucket.owner_group
        if owners is None:
            raise ValueError("Owner synchronization requires an optimizer-owner group")
        group = owners.name
        root = None
    else:
        shard = bucket.optimizer_group_for(rank)
        group = bucket.group if shard is None else shard.name
        root = bucket.owner_for(rank)
    if operation == "broadcast":
        domain, dtype = bucket.gradient_residency, bucket.dtype
    else:
        domain, dtype = bucket.effective_gradient_reduction_device, bucket.grad_storage_dtype
    return CommunicationCall(order, group, operation, (bucket.numel,), dtype, root=root,
                             domain=domain, communication_queue=group if domain == "device" else None)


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
    owner_transfers: tuple[OwnerTransfer, ...] = ()
    sliced_optimizer_plan: SlicedOptimizerPlan | None = None

    @property
    def commit_order(self) -> int:
        return self.update_orders["commit"]


def normalize_block_plans(
    mesh: ParallelLayout, block_plans: Mapping[int, Sequence[BlockPlan]],
) -> Mapping[int, tuple[BlockPlan, ...]]:
    """Freeze the complete rank registry and match every declared participant.

    Invocation IDs identify the same communication site within its group. Pure
    blocks and rank-local resource demands may differ; actual phase protocols
    must match. The backward signature includes the activation replay policy.
    """
    mesh = as_parallel_topology(mesh)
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
    mesh: ParallelLayout,
    pipeline_plan: PipelinePlanMetadata,
    placements: Sequence[ParameterPlacement],
    *, microbatches: int,
    parameter_order: Sequence[str],
    statistics: bool = True,
    clipping: bool = False,
    host_statistics: bool = False,
    buckets: Sequence[BucketLayout] | None = None,
    block_plans: Mapping[int, Sequence[BlockPlan]] | None = None,
    block_stages: Mapping[int, Mapping[str, int]] | None = None,
    optimizer_plan: DistributedOptimizerPlan | None = None,
    optimizer_window: int = 2,
    owner_transfers: tuple[OwnerTransfer, ...] = (),
    sliced_optimizer_plan: SlicedOptimizerPlan | None = None,
    weight_uses: Sequence[WeightUse] = (),
    weight_phases: Mapping[tuple[int, str, str], str] | None = None,
) -> JointCommunicationPlan:
    """Interleave stage-ready reductions with the PP drain without a global barrier.

    A reduction's abstract readiness is conservatively the final backward of
    its whole stage on every replica. The local graph may expose the parameter
    gradient earlier, but must obey the assigned order. Ready PP transfers have
    precedence, so reduction ordering does not deliberately delay an already
    ready upstream activation gradient.

    Explicit optimizer sharding requires planned buckets. Disjoint subgroups
    share each bucket's reduce/publish ordinal. Ready owner synchronization
    precedes later bucket reductions, while ready PP transfers keep precedence.
    Owners synchronize before statistics or any publication.
    An owner transfer keeps the original buckets for storage validation
    and schedules one reduce-scatter and one all-gather for all their keys.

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
    VPP stages are logical chunk positions: ``stage % pp_degree`` selects the
    physical position in each path. ``block_stages`` explicitly assigns every
    rank-local invocation to one hosted logical stage. Reductions wait that
    stage's final contribution; publication also waits all local chunks so
    optimizer scratch and shared weight arenas cannot get ahead of readers.
    """
    mesh = as_parallel_topology(mesh)
    _integer(microbatches, "microbatches", positive=True)
    virtual_chunks = getattr(pipeline_plan, "virtual_chunks", 1)
    _integer(virtual_chunks, "virtual_chunks", positive=True)
    layout = getattr(pipeline_plan, "layout", None)
    if layout is None:
        layout = PipelineLayout(mesh, virtual_chunks)
    elif not isinstance(layout, PipelineLayout):
        raise TypeError("Pipeline plan layout must be a PipelineLayout")
    layout.require_topology(mesh)
    if layout.virtual_chunks != virtual_chunks:
        raise ValueError("Pipeline plan chunk count differs from its layout")
    logical_stages = layout.logical_stages
    if any(not isinstance(value, bool) for value in (statistics, clipping, host_statistics)):
        raise TypeError("statistics, clipping and host_statistics must be bools")
    statistics = statistics or clipping
    blocks = None if block_plans is None else normalize_block_plans(mesh, block_plans)
    stages_by_block: dict[int, dict[str, int]] = {}
    if block_stages is not None and blocks is None:
        raise ValueError("block_stages requires block_plans")
    if blocks is not None:
        declared = None
        if layout.chunks:
            for rank, plans in blocks.items():
                layout.validate_invocations(rank, tuple(plan.id for plan in plans))
            declared = {rank: layout.invocation_stages(rank) for rank in blocks}
            if block_stages is None:
                block_stages = declared
        if block_stages is None:
            if virtual_chunks > 1:
                raise ValueError("VPP block plans require explicit block_stages")
            stages_by_block = {rank: {plan.id: mesh.stage_of(rank) for plan in plans}
                               for rank, plans in blocks.items()}
        else:
            if (not isinstance(block_stages, Mapping)
                    or set(block_stages) != set(range(mesh.world_size))
                    or any(type(rank) is not int for rank in block_stages)):
                raise ValueError("block_stages must describe every global rank exactly once")
            for rank, plans in blocks.items():
                assigned = block_stages[rank]
                if not isinstance(assigned, Mapping) or set(assigned) != {plan.id for plan in plans}:
                    raise ValueError("block_stages must assign every rank-local invocation exactly once")
                if declared is not None and dict(assigned) != declared[rank]:
                    raise ValueError("block_stages differs from the canonical pipeline layout")
                stages_by_block[rank] = dict(assigned)
                for stage in assigned.values():
                    _integer(stage, "block stage")
                    if not layout.hosts(rank, stage):
                        raise ValueError("Block stage must be hosted by its physical rank")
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
        validate_optimizer_ownership(placement, groups)
        if any(not layout.hosts(rank, placement.stage) for rank in group.ranks):
            raise ValueError(f"Parameter {placement.key} spans pipeline stages")

    if buckets is None:
        if owner_transfers:
            raise ValueError("Owner transfers require explicit storage buckets")
        if any(placement.optimizer_owners for placement in placements):
            raise ValueError("Explicit optimizer ownership requires planned buckets from a BucketLayoutPlan")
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
    host_statistics = host_statistics or any(bucket.effective_gradient_reduction_device == "cpu" for bucket in buckets)
    for bucket in buckets:
        for region in bucket.regions:
            placement = registry[region.key]
            if (placement.group, placement.stage, placement.owner_rank, placement.dtype, placement.shape) != (
                bucket.group, bucket.stage, bucket.owner_rank, bucket.dtype, region.shape
            ) or placement.optimizer_owners != bucket.optimizer_owners:
                raise ValueError(f"Bucket {bucket.id} differs from member placement {region.key}")

    if sliced_optimizer_plan is not None and (not owner_transfers or owner_transfers[0].sliced is None):
        raise ValueError("Sliced optimizer units require sliced owner transfers")
    block_weights = None
    if owner_transfers:
        if not all(isinstance(item, OwnerTransfer) for item in owner_transfers):
            raise TypeError("owner_transfers must contain OwnerTransfer entries")
        if optimizer_plan is not None or any(bucket.optimizer_owners for bucket in buckets):
            raise ValueError("Owner transfers require direct updates without optimizer subgroups")
        for item in owner_transfers:
            group = groups.get(item.group)
            if (group is None or item.ranks != group.ranks
                    or group.size == 1 and (not item.sharded or blocks is None)):
                raise ValueError("Owner transfer rank order must match its replica group")
        if owner_transfers[0].sharded:
            if logical_stages != 1:
                raise ValueError("Sharded weights require a single logical stage")
            if (not weight_uses or any(not item.sharded or item.sliced is None for item in owner_transfers)
                    or tuple((item.keys, item.group) for item in owner_transfers)
                    != tuple(((key,), registry[key].group) for key in parameter_order)):
                raise ValueError("Sharded weight transfers must cover every key")
            hybrid = owner_transfers[0].sliced.hybrid
            if blocks is not None:
                if (weight_phases is None or sliced_optimizer_plan is not None
                        or any(item.sliced.hybrid is not None for item in owner_transfers)):
                    raise ValueError("Sharded block communication requires phase tasks and non-hybrid direct AdamW")
                block_weights = block_weight_transfers(blocks, owner_transfers)
            elif len({item.group for item in owner_transfers}) != 1 or len(owner_transfers[0].ranks) != mesh.world_size:
                raise ValueError("Sharded weights without block_plans require one full replica group")
            if hybrid is not None:
                if sliced_optimizer_plan is not None or any(item.sliced.hybrid != hybrid for item in owner_transfers):
                    raise ValueError("Hybrid shards require one group layout and direct AdamW")
                for group in (*hybrid.shards, *hybrid.replicas):
                    if groups.get(group.name) != group:
                        raise ValueError(f"Hybrid group {group.name!r} differs from the communication topology")
        elif owner_transfers[0].sliced is not None:
            segments = {}
            for bucket in buckets:
                segments.setdefault((bucket.stage, bucket.group), []).append(bucket)
            if (tuple((item.stage, item.group) for item in owner_transfers) != tuple(segments)
                    or any(item.sliced is None or item.sliced.ranks != item.ranks
                           or item.buckets != tuple(segments[item.stage, item.group])
                           for item in owner_transfers)):
                raise ValueError("Sliced transfers must cover each stage and group in packed storage order")
        else:
            item = owner_transfers[0]
            if (len(owner_transfers) != 1 or logical_stages != 1 or len(item.ranks) != mesh.world_size
                    or any(bucket.group != item.group for bucket in buckets)):
                raise ValueError("Whole-owner transfers require one stage and one full replica group")
            by_owner = {bucket.owner_rank: bucket for bucket in buckets}
            if (len(by_owner) != len(buckets) or len({bucket.numel for bucket in buckets}) != 1
                    or tuple(by_owner.get(rank) for rank in item.ranks) != item.buckets):
                raise ValueError("Whole-owner transfers must cover one equal-size bucket per rank in the same group")
    if weight_uses and (not owner_transfers or not owner_transfers[0].sharded):
        raise ValueError("Weight use sites require sharded owner transfers")
    transfers = () if weight_uses else (owner_transfers or buckets)

    logical = dict(pipeline_plan.global_dependencies)
    operations = {node for node in logical
                  if re.fullmatch(r"pipeline\.stage\d+\.mb\d+\.(forward|backward)", node)}
    expected_operations = {f"pipeline.stage{stage}.mb{microbatch}.{phase}"
                           for stage in range(logical_stages)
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
    path_count = mesh.pipeline_width

    def path_node(path_index: int, node: str) -> str:
        return f"pp/path{path_index}/{node}"

    for path_index in range(path_count):
        for node, deps in logical.items():
            full = path_node(path_index, node)
            dependencies[full] = tuple(path_node(path_index, dep) for dep in deps)
        for index, node in enumerate(transfer_names):
            old_order = index * path_count + path_index
            full = path_node(path_index, node)
            pp_nodes[old_order] = full
            priority[full] = (0, old_order)
    if virtual_chunks > 1:
        # The VPP compiler orders matched transfers by its physical schedule's
        # logical clock. Preserve that relative order while inserting module
        # protocols and updates: a ready-first lexical traversal can otherwise
        # issue a far-future receive first and serialize independent chunks.
        # These are planner issue-order constraints. Runtime graphs keep their
        # local queue projection and actual buffer dependencies; no cross-rank
        # completion barrier is introduced between disjoint PP transfers.
        for path_index in range(path_count):
            previous = None
            for node in transfer_names:
                full = path_node(path_index, node)
                if previous is not None:
                    dependencies[full] = tuple(dict.fromkeys((*dependencies[full], previous)))
                previous = full
    seen_pp_orders = {call.order for calls in pipeline_plan.manifests.values() for call in calls}
    if seen_pp_orders != set(pp_nodes):
        raise ValueError("Pipeline transfer ordinals do not match its global logical graph")

    block_nodes: dict[tuple[int, int, str, str], str] = {}
    block_contracts = {}
    planned_uses: dict[str, WeightUse] = {}

    def join(node, previous):
        # A shared node joins every participant's input and stage-order
        # dependencies. Conflicting orders become a visible dependency cycle.
        dependencies[node] = tuple(dict.fromkeys((*dependencies.get(node, ()), *previous)))
        return (node,)

    def add_weights(phase_task, plan, previous, *, gather):
        for key in plan.parameter_keys:
            if len(block_weights[key].ranks) == 1:
                continue
            node = f"{phase_task}/{'gather' if gather else 'reduce'}/{key}"
            if node not in planned_uses:
                planned_uses[node] = WeightUse(node, block_weights[key], None if gather else phase_task)
            previous = join(node, previous)
        return previous

    if blocks is not None:
        for rank, plans in blocks.items():
            path_index = mesh.path_index(rank)
            for stage in layout.stages_for_rank(rank):
                stage_plans = tuple(plan for plan in plans if stages_by_block[rank][plan.id] == stage)
                for microbatch in range(microbatches):
                    for phase in ("forward", "backward"):
                        stage_node = path_node(path_index, f"pipeline.stage{stage}.mb{microbatch}.{phase}")
                        previous = dependencies[stage_node]
                        sequence = stage_plans if phase == "forward" else tuple(reversed(stage_plans))
                        for plan in sequence:
                            if block_weights is not None:
                                phase_task = weight_phases[microbatch, plan.id, phase]
                                if phase == "forward" or plan.activation_policy == "recompute":
                                    previous = add_weights(phase_task, plan, previous, gather=True)
                            contract = plan.contract(phase)
                            if contract is not None:
                                node = f"block/{(contract.group, plan.id, microbatch, phase)!r}"
                                previous = join(node, previous)
                                if node not in block_contracts:
                                    priority[node] = (0, len(pp_nodes) + len(block_contracts))
                                    block_contracts[node] = contract
                                block_nodes[rank, microbatch, plan.id, phase] = node
                            if block_weights is not None and phase == "backward":
                                previous = add_weights(phase_task, plan, previous, gather=False)
                        dependencies[stage_node] = previous

    def last_backward(rank: int, stage: int) -> str:
        path_index = mesh.path_index(rank)
        logical_id = f"pipeline.stage{stage}.mb{microbatches - 1}.backward"
        node = path_node(path_index, logical_id)
        if node not in dependencies:
            raise ValueError("Pipeline microbatch count does not match its logical graph")
        return node

    update_nodes: dict[str, str] = {}
    ready_nodes: dict[str, str] = {}
    # Weight calls occur at their actual forward and backward sites, never
    # in the post-backward publication sequence. One slot orders these uses.
    if block_weights is not None:
        if any(planned_uses.get(site.task_id) != site for site in weight_uses):
            raise ValueError("Local sharded weight uses differ from the global block plans")
        weight_uses = tuple(planned_uses.values())
        update_nodes.update((node, node) for node in planned_uses)
        ready_nodes.update((f"rank{rank}", last_backward(rank, 0)) for rank in blocks)
    elif weight_uses:
        previous = ()
        for site in weight_uses:
            dependencies[site.task_id] = previous
            update_nodes[site.task_id] = site.task_id
            previous = (site.task_id,)
        ready_nodes["sharded"] = weight_uses[-1].task_id
    sliced_reductions: dict[int, list[str]] = {}
    previous_publication: str | None = None
    for index, transfer in enumerate(transfers):
        key = transfer.id
        reduction = f"reduce/{key}"
        # All members share the validated group and stage. The abstract graph
        # needs one boundary per rank. Local lowering still checks every key.
        stage = registry[transfer.keys[0]].stage
        dependencies[reduction] = tuple(last_backward(rank, stage) for rank in groups[transfer.group].ranks)
        priority[reduction] = (1, 2 * index)
        update_nodes[reduction] = reduction
        ready_nodes[key] = reduction
        if isinstance(transfer, OwnerTransfer) and transfer.sliced is not None:
            for rank in transfer.ranks:
                sliced_reductions.setdefault(rank, []).append(reduction)
        owners = transfer.owner_group if isinstance(transfer, BucketLayout) else None
        if owners is not None and owners.size > 1:
            synchronization = f"owner_sync/{key}"
            dependencies[synchronization] = (reduction,)
            priority[synchronization] = (1, 2 * index + 1)
            update_nodes[synchronization] = synchronization
            ready_nodes[key] = synchronization
    if statistics:
        dependencies["statistics"] = tuple(ready_nodes.values())
        priority["statistics"] = (3, 0)
        update_nodes["statistics"] = "statistics"
    task_schedule = collective_schedule(sliced_optimizer_plan or optimizer_plan, optimizer_window)
    previous_task = None
    for position, (microgroup, phase) in enumerate(task_schedule):
        if groups.get(microgroup.group.name) != microgroup.group:
            raise ValueError("Optimizer microgroup is not in the declared communication topology")
        token = collective_token(microgroup, phase)
        deps = list(ready_nodes.values()) if phase == "gather" else [collective_token(microgroup, "gather")]
        if phase == "gather" and sliced_optimizer_plan is not None and virtual_chunks > 1:
            # The input packet also waits for all readers on this physical rank.
            deps.extend(last_backward(rank, stage) for rank in microgroup.group.ranks
                        for stage in layout.stages_for_rank(rank))
        if statistics:
            deps.append("statistics")
        if previous_task is not None:
            deps.append(previous_task)
        dependencies[token] = tuple(dict.fromkeys(deps))
        priority[token] = (3, position + 1)
        update_nodes[token] = token
        previous_task = token
    for index, transfer in enumerate(transfers):
        key = transfer.id
        publication = f"publish/{key}"
        deps = [ready_nodes[key]]
        if statistics:
            deps.append("statistics")
        elif sliced_reductions:
            # Each rank applies its local segments together, even with clipping
            # disabled. An AG must follow all RS calls feeding its participants.
            deps.extend(node for rank in transfer.ranks for node in sliced_reductions[rank])
        if previous_task is not None:
            deps.append(previous_task)
        if virtual_chunks > 1:
            deps.extend(last_backward(rank, stage) for rank in groups[transfer.group].ranks
                        for stage in layout.stages_for_rank(rank))
        if previous_publication is not None:
            deps.append(previous_publication)
        dependencies[publication] = tuple(dict.fromkeys(deps))
        priority[publication] = (3, len(task_schedule) + index + 1)
        update_nodes[publication] = publication
        previous_publication = publication
    final = [f"publish/{transfer.id}" for transfer in transfers]
    if weight_uses:
        # The last split Muon return, if any, replaces the publication tail.
        if previous_task or statistics:
            final.append(previous_task or "statistics")
        else:
            final.extend(ready_nodes.values())
    final.extend(last_backward(rank, stage) for rank in range(mesh.world_size)
                 for stage in layout.stages_for_rank(rank))
    dependencies["commit"] = tuple(dict.fromkeys(final))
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
    for site in weight_uses:
        # Disjoint rows (or columns) share an ordinal, with one exact
        # declaration per subgroup rather than a parent-sized collective.
        for group in site.groups:
            call = site.call(assigned[site.task_id], group)
            for rank in group.ranks if group is not None else site.transfer.ranks:
                manifests[rank].append(call)
    for bucket in transfers:
        if isinstance(bucket, OwnerTransfer):
            calls = bucket.calls(update_orders)
            for rank in bucket.ranks:
                manifests[rank].extend(calls)
            continue
        key = bucket.id
        group = groups[bucket.group]
        for rank in group.ranks:
            shard = bucket.optimizer_group_for(rank) or group
            manifests[rank].append(bucket_collective_call(
                bucket, "reduce", rank, update_orders[f"reduce/{key}"]))
            if shard.size > 1 or bucket.gradient_residency == "cpu":
                manifests[rank].append(bucket_collective_call(
                    bucket, "broadcast", rank, update_orders[f"publish/{key}"]))
        owners = bucket.owner_group
        if owners is not None and owners.size > 1:
            for rank in owners.ranks:
                manifests[rank].append(bucket_collective_call(
                    bucket, "all_reduce_sum", rank, update_orders[f"owner_sync/{key}"]))
    for microgroup, phase in task_schedule:
        for rank in microgroup.group.ranks:
            manifests[rank].append(collective_call(
                microgroup, phase, rank, update_orders[collective_token(microgroup, phase)]))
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
        MappingProxyType(dependencies), order, communication, MappingProxyType(block_orders), owner_transfers,
        sliced_optimizer_plan,
    )
