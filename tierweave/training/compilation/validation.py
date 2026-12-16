"""Pure checks of training declarations against immutable layout metadata.

These functions read already-resolved groups, parameter metadata and invocation
contracts. They neither own an engine nor initialize communication, allocate
tensors, mutate a store or negotiate a distributed plan.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

from ..adapters.contracts import BlockPlan, Invocation
from ...core.communication import GroupSpec
from ..optimizers.runtime import logical_shape
from ..state.layout import BucketLayout, BucketLayoutPlan
from ..state.ownership import ParameterPlacement
from ...core.pipeline_layout import PipelineLayout
from ...core.tensors import TensorSpec


def matches_block_plans(local: Sequence[BlockPlan], declared: Sequence[BlockPlan]) -> bool:
    """Permit legacy omission of parameter precision, never adapter protocols.

    Do not fill the observer's local row of the global registry: every rank must
    certify the same declaration even when its local resolved metadata is newer.
    """
    if len(local) != len(declared):
        return False
    for actual, expected in zip(local, declared):
        if expected.precision is None:
            if actual.precision is not None and actual.precision.adapter is not None:
                return False
            actual = replace(actual, precision=None)
        if actual != expected:
            return False
    return True


def chunk_invocations(
    layout: PipelineLayout | None, rank: int, calls: Sequence[Invocation],
) -> dict[int, tuple[Invocation, ...]]:
    """Resolve ordered chunk views without duplicating storage or rank budgets."""
    if layout is None:
        return {0: tuple(calls)}
    layout.validate_invocations(rank, tuple(call.id for call in calls))
    declared = layout.chunks_for_rank(rank)
    if not declared:
        return {layout.stages_for_rank(rank)[0]: tuple(calls)}
    by_id = {call.id: call for call in calls}
    return {stage: tuple(by_id[name] for name in chunk) for stage, chunk in declared.items()}


def validate_chunk_invocations(
    *, layout: PipelineLayout, rank: int, calls: Sequence[Invocation],
    parameters: Sequence[ParameterPlacement],
    block_plans: Mapping[int, Sequence[BlockPlan]] | None,
) -> None:
    placements = {item.key: item for item in parameters}
    for stage, chunk in chunk_invocations(layout, rank, calls).items():
        for call in chunk:
            if any(placements[key].stage != stage for key in call.block.parameter_keys):
                raise ValueError(f"Block {call.id!r} uses a parameter from another logical stage; "
                                 "cross-chunk shared parameters are not supported")
    if block_plans is not None:
        for participant, row in block_plans.items():
            layout.validate_invocations(participant, tuple(plan.id for plan in row))


def validate_pipeline_registry(
    *, layout: PipelineLayout, rank: int, parameters: Sequence[ParameterPlacement],
    entries: Mapping[str, Any], parameter_groups: Mapping[str, str],
    parameter_order: Sequence[str],
) -> None:
    """Match whole-parameter replicas and owners to the rank's local metadata."""
    groups = {spec.name: spec for spec in layout.topology.groups()}
    expected = set()
    for placement in parameters:
        group = groups.get(placement.group)
        if group is None or placement.owner_rank not in group.ranks:
            raise ValueError(f"Invalid replica group or owner for {placement.key}")
        validate_optimizer_ownership(placement, groups)
        if any(not layout.hosts(participant, placement.stage) for participant in group.ranks):
            raise ValueError(f"Parameter {placement.key} spans pipeline stages")
        if rank not in group.ranks:
            continue
        expected.add(placement.key)
        if placement.key not in entries:
            raise ValueError(f"Missing local parameter {placement.key} for its assigned stage")
        entry = entries[placement.key]
        if (logical_shape(entry) != placement.shape or entry.spec.dtype != placement.dtype
                or entry.spec.owner_rank != placement.owner_for(rank)
                or parameter_groups[placement.key] != placement.group):
            raise ValueError(f"Local parameter metadata differs from the registry: {placement.key}")
    if expected != set(entries):
        raise ValueError("Local store must contain exactly this rank's registered parameter replicas")
    if set(parameter_order) != {spec.key for spec in parameters}:
        raise ValueError("Parameter order must cover the global pipeline registry exactly")


def validate_optimizer_ownership(
    placement: ParameterPlacement | BucketLayout, groups: Mapping[str, GroupSpec],
) -> None:
    """Require explicit optimizer partitions to cover the true replica group.

    Sharding groups and the owner cohort are registered communication groups;
    neither replaces the full parameter replica group or its canonical owner.
    """
    if not placement.optimizer_owners:
        return
    members = {rank for binding in placement.optimizer_owners for rank in binding.group.ranks}
    if members != set(groups[placement.group].ranks):
        raise ValueError("Optimizer sharding groups must partition the parameter replica group")
    for group in (*(binding.group for binding in placement.optimizer_owners), placement.owner_group):
        if groups.get(group.name) != group:
            raise ValueError(f"Optimizer group {group.name!r} must be explicitly registered with matching membership")


def validate_precision_boundaries(
    *, chunks: Mapping[int, Sequence[Invocation]], rank: int,
    boundaries: Sequence[TensorSpec], gradient_boundaries: Sequence[TensorSpec],
) -> None:
    """Match declared adapter endpoint dtypes to the functional PP wires."""
    def check(call: Invocation, phase: str, port_kind: str, port: str, expected: str) -> None:
        adapter = call.precision.adapter
        description = None if adapter is None else adapter.phases.get(phase)
        if description is None:
            return
        role = adapter.rank_roles.get(rank)
        compute = (description.roles.get(role) if role is not None else
                   next(iter(description.roles.values())) if len(description.roles) == 1 else None)
        if compute is None:
            return  # Role coverage is checked by precision/protocol resolution.
        actual = getattr(compute, port_kind).get(port)
        if actual is not None and actual != expected:
            raise ValueError(f"Adapter precision {call.id!r} {phase} {port_kind}.{port} "
                             f"differs from the pipeline boundary dtype {expected}")

    for stage, chunk in chunks.items():
        if stage > 0:
            check(chunk[0], "forward", "inputs", "activation", boundaries[stage - 1].dtype)
            check(chunk[0], "backward", "outputs", "input_gradient",
                  gradient_boundaries[stage - 1].dtype)
        if stage < len(boundaries):
            check(chunk[-1], "forward", "outputs", "activation", boundaries[stage].dtype)


def validate_bucket_layout(
    *, plan: BucketLayoutPlan, entries: Mapping[str, Any], keys: Sequence[str],
    parameter_groups: Mapping[str, str], local_buckets: Sequence[BucketLayout],
    pipeline_layout: PipelineLayout | None, parameters: Sequence[ParameterPlacement] | None,
    actual_groups: Mapping[str, GroupSpec] | None, rank: int | None = None,
) -> None:
    """Match a bucket plan to resolved groups, pipeline stages and local storage.

    ``actual_groups=None`` means no communicator is available. Otherwise the
    caller resolves the local buckets' process groups before invoking this pure
    check; process-group handles never enter the validator.
    """
    layout_groups = {group.name: group for group in plan.groups}
    optimizer_groups = {**layout_groups, **{group.name: group for group in plan.optimizer_groups}}
    if pipeline_layout is not None:
        mesh = pipeline_layout.topology
        if any(rank in mesh.rank_hosts and mesh.rank_hosts[rank] != host
               for rank, host in plan.rank_hosts.items()):
            raise ValueError("Bucket layout and mesh disagree on physical host placement")
        pipeline_layout.validate_hosted_stages(plan.rank_stages)
        placements = None if parameters is None else {item.key: item for item in parameters}
        for bucket in plan.buckets:
            if any(not pipeline_layout.hosts(rank, bucket.stage)
                   for rank in layout_groups[bucket.group].ranks):
                raise ValueError("Bucket layout stage differs from the communicator mesh")
            if placements is not None:
                if any(placements[key].stage != bucket.stage for key in bucket.keys):
                    raise ValueError("Bucket layout differs from the parameter's logical pipeline stage")
                if any(placements[key].optimizer_owners != bucket.optimizer_owners
                       or placements[key].owner_rank != bucket.owner_rank for key in bucket.keys):
                    raise ValueError("Bucket layout differs from the parameter's optimizer ownership")
    for bucket in local_buckets:
        declared = layout_groups[bucket.group]
        if actual_groups is None and len(declared.ranks) != 1:
            raise ValueError("Multi-rank bucket replicas require a communicator")
        if actual_groups is not None and actual_groups[bucket.group].ranks != declared.ranks:
            raise ValueError("Bucket layout replica membership differs from the communicator")
        if bucket.optimizer_owners:
            if rank is None:
                raise ValueError("Optimizer sharding validation requires the local rank")
            if actual_groups is None:
                raise ValueError("Explicit optimizer groups require a communicator")
            validate_optimizer_ownership(bucket, optimizer_groups)
            local_group = bucket.optimizer_group_for(rank)
            required = (local_group, *((bucket.owner_group,) if rank in bucket.owner_ranks else ()))
            if any(actual_groups.get(group.name) != group for group in required):
                raise ValueError("Bucket layout optimizer membership differs from the communicator")
    expected = {placement.key: placement for placement in plan.placements}
    for key in keys:
        placement = expected[key]
        entry = entries[key]
        bucket = plan.bucket_for_parameter(key)
        owner = placement.owner_rank if rank is None else placement.owner_for(rank)
        if (owner != entry.spec.owner_rank or placement.dtype != entry.spec.dtype
                or placement.shape != logical_shape(entry)
                or parameter_groups.get(key, placement.group) != placement.group
                or bucket.gradient_residency != entry.spec.gradient_residency
                or bucket.effective_gradient_reduction_device != getattr(
                    entry.spec, "effective_gradient_reduction_device", entry.spec.gradient_residency)
                or bucket.residency != entry.spec.residency.value
                or bucket.master_weight_residency != getattr(entry.spec, "master_weight_residency", "cpu")
                or bucket.optimizer_state_residency != getattr(entry.spec, "optimizer_state_residency", "cpu")
                or bucket.grad_storage_dtype != getattr(entry.spec, "grad_storage_dtype", "float32")):
            raise ValueError(f"Local parameter metadata differs from its bucket layout: {key}")
