"""Compile an explicit training request without owning the engine lifecycle.

This module composes block, pipeline and optimizer graphs. The caller owns
phase selection, mutation checks, caching, distributed certification and run
state. Actions capture request values and persistent storage, never an engine.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping

from ..adapters.contracts import BlockPlan, Invocation
from ...core.communication import CommunicationCall, ParallelLayout
from ...core.fused import SchedulingPolicy
from ...core.graph import Lane, Task, TaskContext, TaskGraph
from ..state.layout import BucketLayoutPlan
from ...core.pipeline_layout import PipelineLayout
from ...runtime.distributed import Communicator
from ...runtime.weights import Residency
from .contracts import CompiledStep, Microbatch
from ..policy.config import EngineConfig
from ..pipeline.config import PipelineConfig
from .joint import plan_joint_communication
from .blocks import FunctionalStageLowerer
from ..pipeline.builder import PipelineGraphBuilder
from ..state.store import ParameterStore
from .bindings import require_step_bindings
from .resources import bind_topology_resources
from .updates import UpdateGraphBuilder
from .owner_transfer import plan_owner_transfers
from .sharded import ShardedWeights
from ..state.optimizer_buckets import CpuOptimizerBucket
from .validation import chunk_invocations


@dataclass(frozen=True)
class StepCompileRequest:
    """Validated selection of one phase and step over existing rank storage.

    Configuration and registry references have already been frozen by the
    engine. The store and block adapters are intentionally shared runtime
    objects; this is a compilation record, not a tensor or checkpoint snapshot.
    """

    store: ParameterStore
    invocations: tuple[Invocation, ...]
    config: EngineConfig
    batches: tuple[Microbatch, ...]
    loss_fn: Callable[[Any, Any], Any] | None
    version: int
    keys: tuple[str, ...]
    parameter_order: tuple[str, ...]
    parameter_groups: Mapping[str, str]
    retained_keys: tuple[str, ...]
    communicator: Communicator | None
    topology: ParallelLayout | None
    layout_plan: BucketLayoutPlan | None
    pipeline: PipelineConfig | None
    pipeline_layout: PipelineLayout | None
    scheduling: SchedulingPolicy | None
    block_plans: Mapping[int, tuple[BlockPlan, ...]] | None
    block_signature: tuple[Any, ...]
    communication_concurrency: bool
    loss_scale: float = 1.0
    capture_external_stream: bool = True
    dynamic_step: bool = False
    update_parameters: bool = True
    cpu_optimizer_work: tuple[CpuOptimizerBucket, ...] | None = None
    whole_owner_group: str | None = None


def compile_training_step(request: StepCompileRequest) -> CompiledStep:
    """Build one executable graph; no actions or collectives execute here."""
    # Cached actions must not retain the request: it carries this call's input
    # batches and loss callable even when the template uses dynamic bindings.
    store, communicator = request.store, request.communicator
    batches, loss_fn = request.batches, request.loss_fn
    loss_scale = request.loss_scale
    capture_external_stream = request.capture_external_stream
    dynamic_step = request.dynamic_step
    update_parameters = request.update_parameters
    version = 0 if request.dynamic_step else request.version
    prefix = "step" if dynamic_step else f"step{version}"
    lowerer = FunctionalStageLowerer(
        request.store, request.invocations, batches, version=version,
        prefetch_depth=request.config.prefetch_depth, loss_fn=loss_fn, loss_scale=loss_scale,
        capture_external_stream=capture_external_stream, prefix=prefix, dynamic_step=dynamic_step,
        retained_keys=request.retained_keys,
        grad_transfer_window=request.config.grad_transfer_window,
        chunks=(chunk_invocations(request.pipeline_layout, request.store.rank, request.invocations)
                if request.pipeline is not None and request.pipeline.virtual_chunks > 1 else None),
    )
    pipeline_plan = None
    joint_plan = None
    distributed_mesh = request.topology
    owner_transfers = ()
    sliced_optimizer_plan = None
    sliced = getattr(store, "sliced_plan", None)
    sharded = None
    if sliced is not None and request.whole_owner_group is not None:
        raise ValueError("Sliced and whole-owner transfers cannot be combined")
    if sliced is not None or request.whole_owner_group is not None:
        if (request.pipeline is None or request.layout_plan is None or communicator is None
                or not update_parameters):
            raise ValueError("Owner transfer requires a joint layout and an active optimizer step")
        owner_transfers = plan_owner_transfers(request.whole_owner_group, request.layout_plan, store, communicator)
        if sliced is not None:
            sliced_optimizer_plan = sliced.optimizer_tasks
            if sliced.weight_partition == "sharded":
                if request.topology.pp_degree != 1 or request.pipeline.virtual_chunks != 1:
                    raise ValueError("Sharded weights require a single logical stage")
                if request.retained_keys:
                    raise ValueError("Sharded weights cannot use a streamed weight cache")
                sharded = ShardedWeights(owner_transfers)
                lowerer.rank_context.sharded = sharded
    certificate: tuple[Any, ...] = (() if request.layout_plan is None and distributed_mesh is None else (
        distributed_mesh, None if request.layout_plan is None else request.layout_plan.signature,
        request.parameter_order, len(batches),
        request.config.check_finite, request.config.max_grad_norm, request.block_signature,
    ))
    if request.pipeline is None:
        graph = TaskGraph(scheduling=request.scheduling,
                          communication_concurrency=request.communication_concurrency)
        lowerer.setup(graph)
        previous = lowerer.begin_id
        input_ready = lowerer.begin_id
        for microbatch in range(len(batches)):
            input_id = f"{prefix}/mb{microbatch}/input"
            forward_id = f"{prefix}/mb{microbatch}/forward"
            gradient_id = f"{prefix}/mb{microbatch}/output_gradient"
            backward_id = f"{prefix}/mb{microbatch}/backward"
            lowerer.input(graph, input_id, microbatch, (input_ready,))
            lowerer.forward(graph, forward_id, microbatch, input_id, (input_id, previous))
            lowerer.loss_gradient(graph, gradient_id, microbatch, forward_id)
            previous = lowerer.backward(graph, backward_id, microbatch, gradient_id, (forward_id, gradient_id))
            input_ready = lowerer.first_forward_ids[microbatch]
        communication_orders = None
    else:
        mesh = request.topology
        builder = PipelineGraphBuilder(
            mesh, request.store.rank, request.pipeline.boundaries, request.communicator,
            gradient_boundaries=request.pipeline.gradient_boundaries,
            layout=request.pipeline_layout, stage_costs=request.pipeline.stage_costs,
        )
        pipeline_plan = builder.build(len(batches), lowerer=(lowerer.chunk_lowerers
            if request.pipeline.virtual_chunks > 1 else lowerer), synchronize_step=False)
        pipeline_plan.graph.communication_concurrency = request.communication_concurrency
        joint_plan = plan_joint_communication(
            mesh, pipeline_plan, request.pipeline.parameters, microbatches=len(batches),
            parameter_order=request.parameter_order,
            statistics=request.config.check_finite or request.config.max_grad_norm is not None,
            clipping=request.config.max_grad_norm is not None,
            buckets=request.layout_plan.buckets if request.layout_plan is not None else None,
            block_plans=request.block_plans,
            optimizer_plan=(getattr(request.layout_plan, "optimizer_plan", None)
                            if request.update_parameters else None),
            optimizer_window=request.config.optimizer_window,
            owner_transfers=owner_transfers,
            sliced_optimizer_plan=sliced_optimizer_plan,
            weight_uses=sharded.uses if sharded is not None else (),
            weight_phases=lowerer.rank_context.phase_tasks if sharded is not None else None,
        )
        graph = TaskGraph(scheduling=request.scheduling,
                          communication_concurrency=request.communication_concurrency)
        for task in pipeline_plan.graph.tasks.values():
            if task.communication_order is not None:
                task = replace(task, communication_order=joint_plan.pp_orders[task.communication_order])
            graph.add(task)
        communication_orders = joint_plan.update_orders
        certificate = (
            mesh, request.pipeline.signature(request.pipeline_layout), request.parameter_order, len(batches),
            request.config.check_finite, request.config.max_grad_norm,
            None if request.layout_plan is None else request.layout_plan.signature,
            request.block_signature,
        )
        if sliced is not None:
            # Every rank certifies the global wire geometry. Only participants
            # possess a given stage's recipes and agree on their digest.
            certificate += (("sliced", tuple(item.id for item in owner_transfers)),)
            if sharded is not None:
                # Registered block signatures already cover every rank's
                # ordered physical keys. TP peers may own different keys.
                if request.block_plans is None:
                    certificate += (("sharded", tuple((call.id, call.activation_policy, tuple(call.block.parameter_keys))
                                                     for call in request.invocations)),)
                hybrid = sliced.transfers[0].hybrid
                if hybrid is not None:
                    certificate += (("hybrid", hybrid.shards, hybrid.replicas),)
            if sliced_optimizer_plan is not None:
                # Unit boundaries, compute hosts, rectangle routes and the
                # window must agree even if the RS and AG shapes are equal.
                certificate += (("sliced_muon", sliced_optimizer_plan.signature, request.config.optimizer_window),)
        elif owner_transfers:
            whole = owner_transfers[0]
            certificate += ((whole.mode, whole.group, whole.recipe_digest),)
    block_calls = (lowerer.bind_communication(graph, joint_plan.block_orders)
                   if request.block_plans is not None and joint_plan is not None else ())
    if sharded is not None:
        block_calls += sharded.bind(graph, joint_plan.update_orders, store, communicator, lowerer.rank_context.version_for)
    publication_readers = tuple(lowerer.retained_reader_releases)
    if request.store.device.type == "cpu" and any(
            entry.spec.residency is Residency.RESIDENT for entry in request.store.entries.values()):
        # CPU backend workers can interleave publication with another
        # block's recompute/autograd action on the same resident arena.
        publication_readers = tuple(task for readers in lowerer.reader_releases.values() for task in readers)
    updates = UpdateGraphBuilder(
        request.store, request.keys, request.parameter_order, request.config, request.communicator,
        request.parameter_groups, version, prefix=prefix, communication_orders=communication_orders, dynamic_step=dynamic_step,
        update_parameters=request.update_parameters, cpu_optimizer_work=request.cpu_optimizer_work,
        owner_transfers=owner_transfers,
        sliced_optimizer_plan=sliced_optimizer_plan,
    ).build(graph, begin_id=lowerer.begin_id, last_backward=lowerer.last_backward,
            reader_releases=lowerer.reader_releases,
            # Retire all local backward records, including parameterless
            # blocks and retained caches, before GPU offload scratch exists.
            optimizer_dependencies=lowerer.cleanup,
            # Disjoint parameter views may share one PyTorch version
            # counter through a resident arena. Finish all retained graphs
            # before any publication mutates such storage.
            commit_dependencies=publication_readers)
    final_dependencies = (*updates.commits, *updates.cleanup, *lowerer.cleanup)
    manifest = updates.manifest
    if pipeline_plan is not None and joint_plan is not None:
        final_dependencies += (pipeline_plan.completion_id,)
        fence_id = f"{prefix}/commit_fence"

        def commit_fence(ctx: TaskContext) -> Any:
            torch = ctx.backend.torch
            ready = torch.ones((1,), dtype=torch.float32, device=store.device)
            return communicator.all_reduce(ctx, ready, group="world")

        graph.add(Task(fence_id, Lane.COMM, commit_fence,
                       tuple(dict.fromkeys(final_dependencies)), communication_order=joint_plan.commit_order))
        final_dependencies = (fence_id,)
        pp_calls = tuple(replace(call, order=joint_plan.pp_orders[call.order])
                         for call in pipeline_plan.manifests[request.store.rank])
        manifest = tuple(sorted((*pp_calls, *block_calls, *updates.manifest,
            CommunicationCall(joint_plan.commit_order, "world", "all_reduce_sum", (1,), "float32")),
            key=lambda call: call.order))
        if manifest != joint_plan.manifests[request.store.rank]:
            raise ValueError("Lowered communication differs from the global joint plan")

    def summarize(ctx: TaskContext) -> float:
        device_pool = getattr(getattr(store, "weights", None), "device_pool", None)
        if (store.pool.used_bytes or getattr(store.pool, "active_leases", 0)
                or (device_pool is not None and (device_pool.used_bytes or device_pool.active_leases))
                or any(entry.active_leases for entry in store.entries.values())):
            raise RuntimeError("Step ended with outstanding parameter or staging leases")
        expected_version = (require_step_bindings(ctx).version if dynamic_step else version) + 1
        if any(entry.version != expected_version for entry in store.entries.values()):
            raise RuntimeError("Step ended before every local parameter publication committed")
        if getattr(store, "optimizer_plan", None) is not None:
            store.finish_optimizer_tasks(expected_version, updated=update_parameters)
        return sum(float(ctx.get(source).item()) for source in lowerer.loss_copies)

    result_id = f"{prefix}/result"
    graph.add(Task(result_id, Lane.CPU, summarize,
                   tuple(dict.fromkeys((*final_dependencies, *lowerer.loss_copies)))))
    bind_topology_resources(
        graph, rank=request.store.rank, mesh=distributed_mesh, layout=request.layout_plan, manifest=manifest,
        cpu_buckets={identifiers[bucket.id]: bucket.id
                     for bucket in (request.layout_plan.buckets if request.layout_plan is not None else ())
                     if bucket.gradient_residency == "cpu"
                     for identifiers in (updates.subgroup_reduction_ids, updates.publication_ids)
                     if bucket.id in identifiers}, device_type=request.store.device.type,
    )
    graph.validate()
    from ...compiler.coalescing import propose_collective_batches

    settings = (request.config.coalescing_mode, request.config.coalescing_max_ops,
                request.config.coalescing_max_bytes)
    candidates = (() if settings[0] == "off" or not updates.collective_inputs else propose_collective_batches(
        graph, manifest, eligible_task_ids=frozenset(updates.collective_inputs),
        max_ops=settings[1], max_bytes=settings[2], preserve_consumers=settings[0] == "safe",
    ))
    if settings[0] != "off":
        certificate = (*certificate, ("coalescing", settings))
    return CompiledStep(graph, result_id, tuple(sorted(manifest, key=lambda call: call.order)),
                        pipeline_plan, joint_plan, certificate, updates.collective_inputs,
                        settings, candidates)

