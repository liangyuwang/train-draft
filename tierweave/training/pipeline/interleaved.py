"""Physical-rank projection of a static, synchronous interleaved PP schedule.

Every wire transfer is first represented as a matched global event. Its global
order is a topological extension of compute and buffer-reuse dependencies, so
both endpoints issue compatible operations even at a virtual-stage wraparound.
No ordinary-1F1B duplex pairing formula is assumed here. Whole matched events
are ordered before rank projection, including when a communicator is serial.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Mapping, Protocol

from ...core.communication import CommunicationCall, P2PTransfer, ParallelTopology, PipelinePath
from ...core.graph import Lane, Task, TaskGraph
from ...core.task_values import TaskValue
from ...core.tensors import TensorSpec
from ...core.pipeline_layout import PipelineLayout
from ...runtime.distributed import Communicator
from .common import PipelineGraphPlan, StageCallbacks, StageGraphLowerer, _Transfer, _operation_id, _transfer_id, _topological_order, _validate_lowered_dependencies, communication_retirement_tasks
from .schedules import Phase, make_interleaved_1f1b_schedule


class _PipelineBuilderContext(Protocol):
    mesh: ParallelTopology
    rank: int
    stage: int
    path_index: int
    path: PipelinePath
    virtual_chunks: int
    boundaries: tuple[TensorSpec, ...]
    gradient_boundaries: tuple[TensorSpec, ...]
    communicator: Communicator
    layout: PipelineLayout
    stage_costs: tuple[tuple[float, float], ...]


def build_interleaved_pipeline(
    builder: _PipelineBuilderContext, microbatches: int, *,
    callbacks: Mapping[int, StageCallbacks] | None,
    lowerers: Mapping[int, StageGraphLowerer] | None,
    input_fn: Callable | None, loss_grad_fn: Callable | None,
    synchronize_step: bool,
) -> PipelineGraphPlan:
    layout = builder.layout
    physical = layout.physical_stages
    schedule = make_interleaved_1f1b_schedule(physical, microbatches, builder.virtual_chunks)
    stages = schedule.stages
    local_stages = layout.stages_for_rank(builder.rank)
    if not isinstance(synchronize_step, bool):
        raise TypeError("synchronize_step must be a bool")
    if (callbacks is None) == (lowerers is None):
        raise ValueError("Provide exactly one of callbacks or lowerer")
    adapters = lowerers if lowerers is not None else callbacks
    if (not isinstance(adapters, Mapping) or set(adapters) != set(local_stages)
            or any(type(stage) is not int for stage in adapters)):
        raise ValueError("VPP requires a mapping for exactly this rank's logical stages")
    if lowerers is not None:
        if input_fn is not None or loss_grad_fn is not None:
            raise ValueError("A lowerer owns input and loss lowering")
    else:
        if any(not isinstance(adapter, StageCallbacks) for adapter in callbacks.values()):
            raise TypeError("VPP callback mappings must contain StageCallbacks")
        if 0 in local_stages and input_fn is None:
            raise ValueError("The first stage requires input_fn")
        if stages - 1 in local_stages and loss_grad_fn is None:
            raise ValueError("The last stage requires loss_grad_fn")

    dependencies: dict[str, tuple[str, ...]] = {}
    gates: dict[str, int] = {}
    activation_gates: dict[tuple[int, int], str] = {}
    gradient_gates: dict[tuple[int, int], str] = {}
    # Reuse actual physical slots in schedule order. Per-chunk FIFO reuse can
    # overallocate V copies of a window, and a global forward FIFO can deadlock
    # when chunks retire in a different order. Freed slots carry their former
    # occupant's backward, later strengthened with its real CPU retirement.
    for rank, sequence in enumerate(schedule.per_rank):
        assignments = schedule.activation_slots(rank)
        previous: dict[int, tuple[int, int]] = {}
        backwards = []
        for operation in sequence:
            key = operation.stage, operation.microbatch
            if operation.phase is Phase.FORWARD:
                slot = assignments[key]
                if slot in previous:
                    old_stage, old_mb = previous[slot]
                    gate = f"pipeline.stage{key[0]}.mb{key[1]}.activation_slot"
                    dependencies[gate] = (_operation_id(old_stage, old_mb, Phase.BACKWARD),)
                    gates[gate] = rank
                    activation_gates[key] = gate
                previous[slot] = key
            else:
                if len(backwards) >= 2:
                    gate = f"pipeline.stage{key[0]}.mb{key[1]}.gradient_slot"
                    old_stage, old_mb = backwards[-2]
                    dependencies[gate] = (_operation_id(old_stage, old_mb, Phase.BACKWARD),)
                    gates[gate] = rank
                    gradient_gates[key] = gate
                backwards.append(key)

    transfers: dict[str, _Transfer] = {}
    inputs: dict[tuple[int, int], str] = {}
    gradients: dict[tuple[int, int], str] = {}
    for stage in range(stages):
        for mb in range(microbatches):
            gate = activation_gates.get((stage, mb))
            if stage == 0:
                incoming = f"pipeline.stage0.mb{mb}.input"
                dependencies[incoming] = (gate,) if gate else ()
            else:
                incoming = _transfer_id(stage - 1, mb, Phase.FORWARD)
                source = _operation_id(stage - 1, mb, Phase.FORWARD)
                dependencies[incoming] = (source, gate) if gate else (source,)
                transfers[incoming] = _Transfer(incoming, stage - 1, stage, mb, Phase.FORWARD,
                                                source, builder.boundaries[stage - 1], gate)
            inputs[stage, mb] = incoming
            if stage == stages - 1:
                gradient = f"pipeline.stage{stage}.mb{mb}.loss_gradient"
                dependencies[gradient] = (_operation_id(stage, mb, Phase.FORWARD),)
            else:
                gradient = _transfer_id(stage + 1, mb, Phase.BACKWARD)
                source = _operation_id(stage + 1, mb, Phase.BACKWARD)
                gate = gradient_gates.get((stage, mb))
                dependencies[gradient] = (source, gate) if gate else (source,)
                transfers[gradient] = _Transfer(gradient, stage + 1, stage, mb, Phase.BACKWARD,
                                                source, builder.gradient_boundaries[stage], gate)
            gradients[stage, mb] = gradient
    for sequence in schedule.per_rank:
        previous = None
        for operation in sequence:
            stage, mb = operation.stage, operation.microbatch
            key = _operation_id(stage, mb, operation.phase)
            deps = [previous] if previous else []
            if operation.phase is Phase.FORWARD:
                deps.append(inputs[stage, mb])
            else:
                deps.extend((_operation_id(stage, mb, Phase.FORWARD), gradients[stage, mb]))
            dependencies[key] = tuple(dict.fromkeys(deps))
            previous = key
    topological = _topological_order(dependencies)
    # A lexical topological extension is safe but can queue a far-future
    # receive before another chunk's ready send. Since PP shares a physical
    # communication queue, that can erase interleaving even at zero wire cost.
    # Rank-local schedule dependencies define a deterministic logical clock.
    # Caller profiles provide per-stage forward/backward estimates; absent
    # profiles preserve the one/two-unit fallback, with zero-cost wire/gate nodes.
    # Issue transfers by earliest logical completion. Equal-time nodes retain
    # topological order, so added queue edges preserve this nominal schedule's
    # critical path. These are ordering weights, not a hardware timing model.
    costs = {_operation_id(op.stage, op.microbatch, op.phase):
             (builder.stage_costs[op.stage][0 if op.phase is Phase.FORWARD else 1]
              if builder.stage_costs else 1 if op.phase is Phase.FORWARD else 2)
             for sequence in schedule.per_rank for op in sequence}
    earliest: dict[str, float] = {}
    for key in topological:
        earliest[key] = costs.get(key, 0) + max((earliest[dep] for dep in dependencies[key]), default=0)
    position = {key: index for index, key in enumerate(topological)}
    order = tuple(sorted(topological, key=lambda key: (earliest[key], position[key])))
    communication = tuple(key for key in order if key in transfers and physical > 1)
    ordinals = {key: index for index, key in enumerate(communication)}
    path_count = builder.mesh.pipeline_width

    def ordinal(key: str, path: int) -> int:
        return ordinals[key] * path_count + path

    manifests = {rank: [] for rank in range(builder.mesh.world_size)}
    for key in communication:
        transfer = transfers[key]
        for path_index, path in enumerate(builder.mesh.pipeline_paths):
            source = layout.rank_for_stage(path_index, transfer.source_stage)
            destination = layout.rank_for_stage(path_index, transfer.destination_stage)
            serial = ordinal(key, path_index)
            manifests[source].append(CommunicationCall(
                serial, path.group, "send", transfer.spec.shape, transfer.spec.dtype,
                peer=destination, communication_queue=path.group))
            manifests[destination].append(CommunicationCall(
                serial, path.group, "recv", transfer.spec.shape, transfer.spec.dtype,
                peer=source, communication_queue=path.group))

    graph = TaskGraph()
    if lowerers is not None:
        for stage in local_stages:
            lowerers[stage].setup(graph)
    local_forward = {(stage, mb): _operation_id(stage, mb, Phase.FORWARD)
                     for stage in local_stages for mb in range(microbatches)}
    local_backward = {(stage, mb): _operation_id(stage, mb, Phase.BACKWARD)
                      for stage in local_stages for mb in range(microbatches)}

    def localize(key: str) -> str:
        if key in transfers and physical > 1:
            suffix = "send" if layout.hosts(builder.rank, transfers[key].source_stage) else "recv"
            return key + "." + suffix
        return key

    local_inputs = {key: localize(inputs[key]) for key in local_forward}
    local_gradients = {key: localize(gradients[key]) for key in local_forward}
    forwards = {value: key for key, value in local_forward.items()}
    backwards = {value: key for key, value in local_backward.items()}
    endpoint_inputs = {inputs[0, mb]: mb for mb in range(microbatches)} if 0 in local_stages else {}
    endpoint_losses = {gradients[stages - 1, mb]: mb for mb in range(microbatches)} if stages - 1 in local_stages else {}
    required = {}
    retired = {}
    emitted_communication = set()
    for key in order:
        if key in gates:
            if gates[key] == builder.stage:
                graph.add(Task(key, Lane.CPU, TaskValue(), dependencies[key]))
        elif key in transfers:
            transfer = transfers[key]
            source_rank = layout.physical_stage(transfer.source_stage)
            destination_rank = layout.physical_stage(transfer.destination_stage)
            if builder.stage not in (source_rank, destination_rank):
                continue
            if physical == 1:
                def alias(ctx, transfer=transfer):
                    value = ctx.get(transfer.source_task)
                    transfer.spec.check(value)
                    return value
                graph.add(Task(key, Lane.COMPUTE, alias, dependencies[key]))
                continue
            sending = source_rank == builder.stage
            peer = builder.path.ranks[destination_rank if sending else source_rank]
            deps = ((transfer.source_task,) if sending else
                    (transfer.receiver_gate,) if transfer.receiver_gate else ())

            def exchange(ctx, transfer=transfer, sending=sending, peer=peer):
                value = ctx.get(transfer.source_task) if sending else transfer.spec.allocate(ctx)
                if sending:
                    transfer.spec.check(value)
                builder.communicator.batch_p2p(ctx, (P2PTransfer("send" if sending else "recv", value, peer),),
                                               group=builder.path.group)
                return None if sending else value

            task_id = localize(key)
            graph.add(Task(task_id, Lane.COMM, exchange, deps,
                           communication_order=ordinal(key, builder.path_index),
                           communication_queue=builder.path.group))
            emitted_communication.add(task_id)
        elif key in endpoint_inputs:
            mb = endpoint_inputs[key]
            if lowerers is not None:
                lowerers[0].input(graph, key, mb, dependencies[key])
                required[key] = dependencies[key]
            else:
                graph.add(Task(key, Lane.H2D, lambda ctx, mb=mb: input_fn(mb), dependencies[key]))
        elif key in endpoint_losses:
            mb = endpoint_losses[key]
            source = local_forward[stages - 1, mb]
            if lowerers is not None:
                lowerers[stages - 1].loss_gradient(graph, key, mb, source)
                required[key] = (source,)
            else:
                graph.add(Task(key, Lane.COMPUTE,
                               lambda ctx, mb=mb, source=source: loss_grad_fn(ctx, mb, ctx.get(source)), (source,)))
        elif key in forwards or key in backwards:
            forward = key in forwards
            stage, mb = (forwards if forward else backwards)[key]
            source = (local_inputs if forward else local_gradients)[stage, mb]
            deps = tuple(localize(dep) for dep in dependencies[key])
            if lowerers is not None:
                adapter = lowerers[stage]
                if forward:
                    adapter.forward(graph, key, mb, source, deps)
                else:
                    retirement = adapter.backward(graph, key, mb, source, deps)
                    if retirement is not None:
                        if (not isinstance(retirement, str) or retirement not in graph.tasks
                                or graph.tasks[retirement].lane is not Lane.CPU):
                            raise ValueError("Backward retirement must identify an emitted CPU completion gate")
                        retired[stage, mb] = retirement
                        required[retirement] = (key,)
                required[key] = deps
            else:
                action = callbacks[stage].forward if forward else callbacks[stage].backward
                graph.add(Task(key, Lane.COMPUTE,
                               lambda ctx, action=action, mb=mb, source=source: action(ctx, mb, ctx.get(source)), deps,
                               estimated_seconds=builder.stage_costs[stage][0 if forward else 1]
                               if builder.stage_costs else 0))
    if lowerers is not None:
        unexpected = {key for key, task in graph.tasks.items()
                      if task.lane is Lane.COMM or task.communication_order is not None} - emitted_communication
        if unexpected:
            raise ValueError(f"Stage lowerers cannot emit unplanned communication tasks: {sorted(unexpected)}")
        retirement_by_backward = {local_backward[key]: value for key, value in retired.items()}
        for key, rank in gates.items():
            if rank == builder.stage:
                task = graph.tasks[key]
                extra = tuple(retirement_by_backward[dep] for dep in task.dependencies if dep in retirement_by_backward)
                graph.tasks[key] = replace(task, dependencies=tuple(dict.fromkeys((*task.dependencies, *extra))))
        _validate_lowered_dependencies(graph, required)
    last = schedule.per_rank[builder.stage][-1]
    final_dependencies = (_operation_id(last.stage, last.microbatch, last.phase), *retired.values(),
                          *communication_retirement_tasks(graph, f"pipeline.rank{builder.stage}"))
    completion = f"pipeline.rank{builder.stage}.complete"
    if synchronize_step:
        fence_id = f"pipeline.rank{builder.stage}.step_fence"
        fence_order = len(communication) * path_count

        def fence(ctx):
            torch = ctx.backend.torch
            ready = torch.ones((1,), dtype=torch.float32, device=ctx.backend.device)
            return builder.communicator.all_reduce(ctx, ready, group="world")

        graph.add(Task(fence_id, Lane.COMM, fence, final_dependencies, communication_order=fence_order))
        final_dependencies = (fence_id,)
        for calls in manifests.values():
            calls.append(CommunicationCall(fence_order, "world", "all_reduce_sum", (1,), "float32"))
    graph.add(Task(completion, Lane.CPU, TaskValue(), final_dependencies))
    graph.validate()
    return PipelineGraphPlan(
        graph, local_forward, local_backward, local_inputs, local_gradients, dict(local_forward),
        {rank: tuple(calls) for rank, calls in manifests.items()}, completion,
        schedule.max_live_on_rank(builder.stage), dependencies, communication, retired,
        builder.virtual_chunks, layout,
    )
