"""Lower a synchronous 1F1B schedule to compute and matched P2P tasks.

The global logical DAG determines communication order before any rank runs.
Each rank receives its local projection. Receive buffers are allocated only
after completion gates make an activation slot available; enqueueing a CUDA
wait alone would not bound allocation ahead of execution.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import heapq
from typing import Any, Callable, Mapping, Protocol, Sequence

from ..core.communication import CommunicationCall, P2PMessage, P2PTransfer, ParallelLayout, as_parallel_topology
from ..runtime.distributed import Communicator
from ..core.graph import Lane, Task, TaskContext, TaskGraph
from ..core.tensors import TensorSpec
from .schedules import Phase, PipelineOperation, make_1f1b_schedule


@dataclass(frozen=True)
class StageCallbacks:
    """Explicit stage execution hooks.

    ``forward(ctx, microbatch, input)`` returns the activation sent downstream.
    ``backward(ctx, microbatch, output_gradient)`` returns its input gradient.
    The adapter owns saved autograd/recompute records keyed by microbatch and
    releases them after backward. Every microbatch uses the same step version.
    Callbacks must not perform unplanned distributed communication or updates.
    """

    forward: Callable[[TaskContext, int, Any], Any]
    backward: Callable[[TaskContext, int, Any], Any]


class StageGraphLowerer(Protocol):
    """Compile a stage into the SAME graph as PP transfers, before execution.

    Every method except ``setup`` must emit a task named ``task_id``. That task
    returns the raw Tensor expected at the stage boundary, and transitively
    depends on all supplied dependencies. Internal task names must be unique.
    Forward/backward methods may emit weight prefetch, recomputation, gradient
    accumulation and release tasks on different lanes; they must not execute
    those operations while compiling or run a nested executor at runtime.

    ``backward`` can return a CPU retirement task ID after actual activation and
    weight-lease cleanup. Receive-window reuse waits for that task, not merely
    for backward kernels to have completed. Setup and lowering must not emit
    distributed COMM tasks: additional collectives require the enclosing joint
    compiler to assign a global order and include them in its manifest.
    """

    def setup(self, graph: TaskGraph) -> None: ...

    def input(
        self, graph: TaskGraph, task_id: str, microbatch: int,
        dependencies: tuple[str, ...],
    ) -> None: ...

    def forward(
        self, graph: TaskGraph, task_id: str, microbatch: int, input_id: str,
        dependencies: tuple[str, ...],
    ) -> None: ...

    def backward(
        self, graph: TaskGraph, task_id: str, microbatch: int, gradient_id: str,
        dependencies: tuple[str, ...],
    ) -> str | None: ...

    def loss_gradient(
        self, graph: TaskGraph, task_id: str, microbatch: int, output_id: str,
    ) -> None: ...


@dataclass(frozen=True)
class PipelineGraphPlan:
    graph: TaskGraph
    forward_ids: Mapping[int, str]
    backward_ids: Mapping[int, str]
    input_ids: Mapping[int, str]
    grad_ids: Mapping[int, str]
    output_ids: Mapping[int, str]
    manifests: Mapping[int, tuple[CommunicationCall, ...]]
    completion_id: str
    max_live_microbatches: int
    # Merged send/recv logical graph, useful for inspecting correctness offline.
    global_dependencies: Mapping[str, tuple[str, ...]]
    global_communication: tuple[str, ...]
    # CPU completion after stage adapter releases a microbatch's saved state.
    retirement_ids: Mapping[int, str] = field(default_factory=dict)


def communication_retirement_tasks(graph: TaskGraph, prefix: str) -> tuple[str, ...]:
    """Join every communication queue without retaining payloads until a fence.

    Queued calls have a completion FIFO within their queue in both concurrent
    and serial modes. Unqueued/fused calls retain individual tokens: a fused
    launch cohort need not complete in submission order. Each CPU token drops
    its source value when it runs after that source actually finishes.
    """
    tails: dict[tuple[str, str], str] = {}
    for task in sorted((task for task in graph.tasks.values() if task.communication_order is not None),
                       key=lambda task: task.communication_order):
        identity = ((task.communication_domain, task.communication_queue)
                    if task.communication_queue is not None else ("task", task.id))
        tails[identity] = task.id
    tokens = []
    for index, source in enumerate(tails.values()):
        token = f"{prefix}.communication_complete{index}"
        graph.add(Task(token, Lane.CPU, lambda ctx: None, (source,), priority=20))
        tokens.append(token)
    return tuple(tokens)


@dataclass(frozen=True)
class _Transfer:
    id: str
    source_stage: int
    destination_stage: int
    microbatch: int
    phase: Phase
    source_task: str
    spec: TensorSpec
    receiver_gate: str | None = None


def _operation_id(stage: int, microbatch: int, phase: Phase) -> str:
    return "pipeline." + PipelineOperation(stage, microbatch, phase).id


def _transfer_id(source_stage: int, microbatch: int, phase: Phase) -> str:
    return f"pipeline.transfer.stage{source_stage}.mb{microbatch}.{phase.value}"


def _exchange_id(source_stage: int, microbatch: int) -> str:
    return f"pipeline.exchange.stage{source_stage}.mb{microbatch}"


def _topological_order(dependencies: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    indegree = {key: len(set(deps)) for key, deps in dependencies.items()}
    successors: dict[str, list[str]] = {key: [] for key in dependencies}
    for key, deps in dependencies.items():
        for dep in set(deps):
            if dep not in dependencies:
                raise ValueError(f"Missing pipeline dependency {dep}")
            successors[dep].append(key)
    ready = [key for key, count in indegree.items() if count == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        key = heapq.heappop(ready)
        order.append(key)
        for successor in successors[key]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                heapq.heappush(ready, successor)
    if len(order) != len(dependencies):
        raise ValueError("Pipeline dependency/communication ordering has a cycle")
    return tuple(order)


class PipelineGraphBuilder:
    """Concrete point-to-point pipeline lowering, independent of a model architecture.

    All ranks compile identical boundary metadata, microbatch counts and fence
    settings. Before execution, negotiate backend communication capability,
    configure the backend and set ``graph.communication_concurrency`` to the
    agreed mode. Queued concurrency requires an explicit ``SchedulingPolicy``
    matching executor limits and full rank-graph certification; manifest-only
    preflight does not certify launch dependencies. A stage adapter owns
    parameter residency, gradients and its local forward/backward math.

    One boundary carries one contiguous tensor; encode multi-tensor state with
    an adapter or extend the graph with explicitly described additional payloads.
    Peers follow explicit pipeline paths, independently of module participation
    and parameter replica groups. Boundary adapters must agree on tensor layout;
    this compiler does not infer repartitioning from shapes or group labels.
    """

    def __init__(
        self, mesh: ParallelLayout, rank: int, boundaries: Sequence[TensorSpec],
        communicator: Communicator, *, gradient_boundaries: Sequence[TensorSpec] | None = None,
    ) -> None:
        mesh = as_parallel_topology(mesh)
        self.mesh = mesh
        self.rank = rank
        self.path_index = mesh.path_index(rank)
        self.path = mesh.path_for_rank(rank)
        self.stage = mesh.stage_of(rank)
        self.boundaries = tuple(boundaries)
        self.gradient_boundaries = tuple(gradient_boundaries) if gradient_boundaries is not None else self.boundaries
        if len(self.boundaries) != mesh.pp_degree - 1 or len(self.gradient_boundaries) != len(self.boundaries):
            raise ValueError("Provide exactly one tensor specification per PP boundary")
        if any(activation.shape != gradient.shape
               for activation, gradient in zip(self.boundaries, self.gradient_boundaries)):
            raise ValueError("A boundary's activation and gradient shapes must match")
        communication_layout = getattr(communicator.groups, "parallel", None)
        if communication_layout is None:
            communication_layout = getattr(communicator.groups, "mesh", None)
        if (communicator.groups.rank != rank
                or as_parallel_topology(communication_layout) != mesh):
            raise ValueError("Communicator rank/mesh does not match the pipeline")
        self.communicator = communicator

    def build(
        self, microbatches: int, callbacks: StageCallbacks | None = None, *,
        lowerer: StageGraphLowerer | None = None,
        input_fn: Callable[[int], Any] | None = None,
        loss_grad_fn: Callable[[TaskContext, int, Any], Any] | None = None,
        synchronize_step: bool = True,
    ) -> PipelineGraphPlan:
        """Compile callbacks or explicit stage subgraphs, never both.

        A ``lowerer`` emits residency, local math and cleanup into the same DAG
        as communication. It also lowers first-stage input and last-stage loss;
        separate ``input_fn``/``loss_grad_fn`` hooks cannot be mixed with it.
        In callback mode, ``input_fn`` runs on H2D and may enqueue a pinned copy.

        The last stage's loss hook returns the correctly normalized gradient
        with respect to its output. No loss scaling or DP averaging is inferred.
        The default scalar world fence makes completion safe for an external
        synchronous optimizer. Disable it only when an equivalent all-stage
        clipping/commit fence is supplied by the caller.
        """
        stages = self.mesh.pp_degree
        schedule = make_1f1b_schedule(stages, microbatches)
        if not isinstance(synchronize_step, bool):
            raise TypeError("synchronize_step must be a bool")
        if (callbacks is None) == (lowerer is None):
            raise ValueError("Provide exactly one of callbacks or lowerer")
        if lowerer is not None:
            if input_fn is not None or loss_grad_fn is not None:
                raise ValueError("A lowerer owns input and loss lowering; do not also supply endpoint callbacks")
        else:
            if self.stage == 0 and input_fn is None:
                raise ValueError("The first stage requires input_fn")
            if self.stage == stages - 1 and loss_grad_fn is None:
                raise ValueError("The last stage requires loss_grad_fn")
        dependencies: dict[str, tuple[str, ...]] = {}
        transfers: dict[str, _Transfer] = {}
        gate_stage: dict[str, int] = {}
        inputs: dict[tuple[int, int], str] = {}
        gradients: dict[tuple[int, int], str] = {}

        # These CPU gates require actual completion of the preceding slot's
        # backward, before the host allocates another receive/input buffer.
        for stage in range(stages):
            capacity = schedule.max_live_microbatches(stage)
            for microbatch in range(microbatches):
                gate = None
                if microbatch >= capacity:
                    gate = f"pipeline.stage{stage}.mb{microbatch}.activation_slot"
                    dependencies[gate] = (_operation_id(stage, microbatch - capacity, Phase.BACKWARD),)
                    gate_stage[gate] = stage
                if stage == 0:
                    input_id = f"pipeline.stage0.mb{microbatch}.input"
                    dependencies[input_id] = (gate,) if gate else ()
                else:
                    input_id = _transfer_id(stage - 1, microbatch, Phase.FORWARD)
                    source = _operation_id(stage - 1, microbatch, Phase.FORWARD)
                    dependencies[input_id] = (source, gate) if gate else (source,)
                    transfers[input_id] = _Transfer(
                        input_id, stage - 1, stage, microbatch, Phase.FORWARD,
                        source, self.boundaries[stage - 1], gate,
                    )
                inputs[stage, microbatch] = input_id
                if stage == stages - 1:
                    gradient_id = f"pipeline.stage{stage}.mb{microbatch}.loss_gradient"
                    dependencies[gradient_id] = (_operation_id(stage, microbatch, Phase.FORWARD),)
                else:
                    gradient_id = _transfer_id(stage + 1, microbatch, Phase.BACKWARD)
                    source = _operation_id(stage + 1, microbatch, Phase.BACKWARD)
                    gradient_gate = None
                    if microbatch >= 2:
                        gradient_gate = f"pipeline.stage{stage}.mb{microbatch}.gradient_slot"
                        dependencies[gradient_gate] = (_operation_id(stage, microbatch - 2, Phase.BACKWARD),)
                        gate_stage[gradient_gate] = stage
                    dependencies[gradient_id] = (source, gradient_gate) if gradient_gate else (source,)
                    transfers[gradient_id] = _Transfer(
                        gradient_id, stage + 1, stage, microbatch, Phase.BACKWARD,
                        source, self.gradient_boundaries[stage], gradient_gate,
                    )
                gradients[stage, microbatch] = gradient_id
        for stage, operations in enumerate(schedule.per_stage):
            previous = None
            for operation in operations:
                key = _operation_id(stage, operation.microbatch, operation.phase)
                deps = [previous] if previous else []
                if operation.phase is Phase.FORWARD:
                    deps.append(inputs[stage, operation.microbatch])
                else:
                    deps.extend((_operation_id(stage, operation.microbatch, Phase.FORWARD),
                                 gradients[stage, operation.microbatch]))
                dependencies[key] = tuple(dict.fromkeys(deps))
                previous = key
        # A steady-state boundary exchange must post both directions before
        # waiting for either. Separate recv/send tasks on the ordered COMM
        # stream would make an early receive block an independently ready send.
        # At boundary s, upstream F(m + warmup) pairs with downstream B(m).
        # Warmup forwards and cooldown backwards remain individual transfers.
        exchanges: dict[str, tuple[_Transfer, _Transfer]] = {}
        exchange_for_transfer: dict[str, str] = {}
        exchange_dependencies: dict[str, tuple[str, ...]] = {}
        for stage in range(stages - 1):
            warmup = min(stages - stage - 1, microbatches)
            for microbatch in range(microbatches - warmup):
                forward = transfers[_transfer_id(stage, microbatch + warmup, Phase.FORWARD)]
                backward = transfers[_transfer_id(stage + 1, microbatch, Phase.BACKWARD)]
                exchange = _exchange_id(stage, microbatch)
                exchanges[exchange] = (forward, backward)
                exchange_dependencies[exchange] = tuple(dict.fromkeys(
                    (*dependencies[forward.id], *dependencies[backward.id])
                ))
                exchange_for_transfer[forward.id] = exchange
                exchange_for_transfer[backward.id] = exchange
        dependencies = {
            key: tuple(dict.fromkeys(exchange_for_transfer.get(dep, dep) for dep in deps))
            for key, deps in {**dependencies, **exchange_dependencies}.items()
            if key not in exchange_for_transfer
        }
        # Preserve each stage's standard receive/compute/send order explicitly.
        # A lexical topological tie-break can otherwise put recv F(m+1) before
        # send F(m) during warmup, blocking a ready downstream send. Steady
        # send-forward/recv-backward and send-backward/recv-forward are the same
        # exchange node, so adjacent duplicates must not create self-edges.
        for stage, operations in enumerate(schedule.per_stage):
            previous_communication = None
            for operation in operations:
                local_transfers = []
                microbatch = operation.microbatch
                if operation.phase is Phase.FORWARD:
                    if stage > 0:
                        local_transfers.append(inputs[stage, microbatch])
                    if stage + 1 < stages:
                        local_transfers.append(_transfer_id(stage, microbatch, Phase.FORWARD))
                else:
                    if stage + 1 < stages:
                        local_transfers.append(gradients[stage, microbatch])
                    if stage > 0:
                        local_transfers.append(_transfer_id(stage, microbatch, Phase.BACKWARD))
                for transfer_id in local_transfers:
                    current = exchange_for_transfer.get(transfer_id, transfer_id)
                    if previous_communication is not None and previous_communication != current:
                        dependencies[current] = tuple(dict.fromkeys(
                            (*dependencies[current], previous_communication)
                        ))
                    previous_communication = current
        order = _topological_order(dependencies)
        communication = tuple(key for key in order if key in transfers or key in exchanges)
        transfer_order = {key: index for index, key in enumerate(communication)}
        path_count = self.mesh.pipeline_width

        def ordinal(key: str, path_index: int) -> int:
            return transfer_order[key] * path_count + path_index

        manifests: dict[int, list[CommunicationCall]] = {rank: [] for rank in range(self.mesh.world_size)}
        for key in communication:
            members = exchanges[key] if key in exchanges else (transfers[key],)
            transfer = members[0]
            for path_index, path in enumerate(self.mesh.pipeline_paths):
                source = path.ranks[transfer.source_stage]
                destination = path.ranks[transfer.destination_stage]
                group = path.group
                serial = ordinal(key, path_index)
                if key in exchanges:
                    forward, backward = members
                    manifests[source].append(CommunicationCall(
                        serial, group, "batch_p2p", (), "batch", transfers=(
                            P2PMessage("send", destination, forward.spec.shape, forward.spec.dtype),
                            P2PMessage("recv", destination, backward.spec.shape, backward.spec.dtype),
                        ), communication_queue=group,
                    ))
                    manifests[destination].append(CommunicationCall(
                        serial, group, "batch_p2p", (), "batch", transfers=(
                            P2PMessage("recv", source, forward.spec.shape, forward.spec.dtype),
                            P2PMessage("send", source, backward.spec.shape, backward.spec.dtype),
                        ), communication_queue=group,
                    ))
                else:
                    manifests[source].append(CommunicationCall(serial, group, "send", transfer.spec.shape,
                        transfer.spec.dtype, peer=destination, communication_queue=group))
                    manifests[destination].append(CommunicationCall(serial, group, "recv", transfer.spec.shape,
                        transfer.spec.dtype, peer=source, communication_queue=group))

        graph = TaskGraph()
        if lowerer is not None:
            lowerer.setup(graph)
        # Contracts are checked once the entire local subgraph exists. Merely
        # checking that the public task was emitted would miss dropped input or
        # prior-operation dependencies in an otherwise acyclic subgraph.
        lowered_dependencies: dict[str, tuple[str, ...]] = {}
        retirement_ids: dict[int, str] = {}
        generated_communication: set[str] = set()
        local_forward = {mb: _operation_id(self.stage, mb, Phase.FORWARD) for mb in range(microbatches)}
        local_backward = {mb: _operation_id(self.stage, mb, Phase.BACKWARD) for mb in range(microbatches)}

        def localize(key: str) -> str:
            if key in exchange_for_transfer:
                return exchange_for_transfer[key]
            if key in transfers:
                transfer = transfers[key]
                suffix = "send" if transfer.source_stage == self.stage else "recv"
                return key + "." + suffix
            return key

        local_inputs = {mb: localize(inputs[self.stage, mb]) for mb in range(microbatches)}
        local_gradients = {mb: localize(gradients[self.stage, mb]) for mb in range(microbatches)}
        input_lookup = {inputs[0, mb]: mb for mb in range(microbatches)} if self.stage == 0 else {}
        gradient_lookup = {gradients[self.stage, mb]: mb for mb in range(microbatches)} if self.stage == stages - 1 else {}
        forward_lookup = {key: mb for mb, key in local_forward.items()}
        backward_lookup = {key: mb for mb, key in local_backward.items()}
        for key in order:
            if key in gate_stage:
                if gate_stage[key] == self.stage:
                    graph.add(Task(key, Lane.CPU, lambda ctx: None, dependencies[key]))
                continue
            if key in exchanges:
                members = exchanges[key]
                forward, _ = members
                if self.stage not in (forward.source_stage, forward.destination_stage):
                    continue
                peer_stage = (forward.destination_stage if self.stage == forward.source_stage
                              else forward.source_stage)
                peer = self.path.ranks[peer_stage]
                group = self.path.group
                send_transfer = next(member for member in members if member.source_stage == self.stage)
                receive_transfer = next(member for member in members if member.destination_stage == self.stage)
                deps = (send_transfer.source_task,)
                if receive_transfer.receiver_gate is not None:
                    deps += (receive_transfer.receiver_gate,)

                def exchange(ctx, members=members, peer=peer, group=group):
                    operations = []
                    received = None
                    # Canonical wire order is forward then backward on both
                    # endpoints, even though their send/recv roles are opposite.
                    for member in members:
                        if member.source_stage == self.stage:
                            tensor = ctx.get(member.source_task)
                            member.spec.check(tensor)
                            direction = "send"
                        else:
                            tensor = member.spec.allocate(ctx)
                            received = tensor
                            direction = "recv"
                        operations.append(P2PTransfer(direction, tensor, peer))
                    self.communicator.batch_p2p(ctx, tuple(operations), group=group)
                    return received

                graph.add(Task(key, Lane.COMM, exchange, deps,
                               communication_order=ordinal(key, self.path_index),
                               communication_queue=group))
                generated_communication.add(key)
                continue
            if key in transfers:
                transfer = transfers[key]
                if self.stage not in (transfer.source_stage, transfer.destination_stage):
                    continue
                sending = self.stage == transfer.source_stage
                peer_stage = transfer.destination_stage if sending else transfer.source_stage
                peer = self.path.ranks[peer_stage]
                group = self.path.group
                if sending:
                    deps = (transfer.source_task,)

                    def send(ctx, transfer=transfer, peer=peer, group=group):
                        tensor = ctx.get(transfer.source_task)
                        transfer.spec.check(tensor)
                        self.communicator.batch_p2p(ctx, (P2PTransfer("send", tensor, peer),), group=group)
                        return None

                    action = send
                else:
                    deps = (transfer.receiver_gate,) if transfer.receiver_gate else ()

                    def receive(ctx, transfer=transfer, peer=peer, group=group):
                        tensor = transfer.spec.allocate(ctx)
                        self.communicator.batch_p2p(ctx, (P2PTransfer("recv", tensor, peer),), group=group)
                        return tensor

                    action = receive
                graph.add(Task(localize(key), Lane.COMM, action, deps,
                               communication_order=ordinal(key, self.path_index),
                               communication_queue=group))
                generated_communication.add(localize(key))
                continue
            if key in input_lookup:
                microbatch = input_lookup[key]
                if lowerer is not None:
                    lowerer.input(graph, key, microbatch, dependencies[key])
                    lowered_dependencies[key] = dependencies[key]
                else:
                    graph.add(Task(key, Lane.H2D, lambda ctx, mb=microbatch: input_fn(mb), dependencies[key]))
            elif key in gradient_lookup:
                microbatch = gradient_lookup[key]
                forward_id = local_forward[microbatch]
                if lowerer is not None:
                    lowerer.loss_gradient(graph, key, microbatch, forward_id)
                    lowered_dependencies[key] = (forward_id,)
                else:
                    graph.add(Task(key, Lane.COMPUTE,
                                   lambda ctx, mb=microbatch, source=forward_id: loss_grad_fn(ctx, mb, ctx.get(source)),
                                   (forward_id,)))
            elif key in forward_lookup:
                microbatch = forward_lookup[key]
                input_id = local_inputs[microbatch]
                deps = tuple(localize(dep) for dep in dependencies[key])
                if lowerer is not None:
                    lowerer.forward(graph, key, microbatch, input_id, deps)
                    lowered_dependencies[key] = deps
                else:
                    graph.add(Task(key, Lane.COMPUTE,
                                   lambda ctx, mb=microbatch, source=input_id: callbacks.forward(ctx, mb, ctx.get(source)),
                                   deps))
            elif key in backward_lookup:
                microbatch = backward_lookup[key]
                gradient_id = local_gradients[microbatch]
                deps = tuple(localize(dep) for dep in dependencies[key])
                if lowerer is not None:
                    retired = lowerer.backward(graph, key, microbatch, gradient_id, deps)
                    lowered_dependencies[key] = deps
                    if retired is not None:
                        if not isinstance(retired, str) or retired not in graph.tasks:
                            raise ValueError("A backward retirement ID must identify an emitted task")
                        if graph.tasks[retired].lane is not Lane.CPU:
                            raise ValueError("Backward retirement must be an actual CPU completion gate")
                        retirement_ids[microbatch] = retired
                        lowered_dependencies[retired] = (key,)
                else:
                    graph.add(Task(key, Lane.COMPUTE,
                                   lambda ctx, mb=microbatch, source=gradient_id: callbacks.backward(ctx, mb, ctx.get(source)),
                                   deps))
        if lowerer is not None:
            unexpected_communication = {
                key for key, task in graph.tasks.items()
                if task.lane is Lane.COMM or task.communication_order is not None
            } - generated_communication
            if unexpected_communication:
                raise ValueError(
                    "Stage lowerers cannot emit unplanned communication tasks: "
                    f"{sorted(unexpected_communication)}"
                )
            retirement_by_backward = {
                local_backward[microbatch]: retired for microbatch, retired in retirement_ids.items()
            }
            for key, stage in gate_stage.items():
                if stage == self.stage:
                    task = graph.tasks[key]
                    extra = tuple(retirement_by_backward[dep] for dep in task.dependencies
                                  if dep in retirement_by_backward)
                    graph.tasks[key] = replace(task, dependencies=tuple(dict.fromkeys((*task.dependencies, *extra))))
            _validate_lowered_dependencies(graph, lowered_dependencies)
        # End-of-step fence is separate from per-microbatch execution. All
        # backward and P2P operations precede it; no optimizer is called here.
        # Depending on every receive/forward here would keep their tensor
        # outputs alive until the end of the step. The last backward covers
        # local compute; value-free CPU tokens join every communication queue.
        final_dependencies = (local_backward[microbatches - 1], *retirement_ids.values(),
                              *communication_retirement_tasks(graph, f"pipeline.stage{self.stage}"))
        completion_id = f"pipeline.stage{self.stage}.complete"
        if synchronize_step:
            fence_id = f"pipeline.stage{self.stage}.step_fence"
            fence_order = len(communication) * path_count

            def fence(ctx):
                torch = ctx.backend.torch
                ready = torch.ones((1,), dtype=torch.float32, device=ctx.backend.device)
                return self.communicator.all_reduce(ctx, ready, group="world")

            graph.add(Task(fence_id, Lane.COMM, fence, final_dependencies, communication_order=fence_order))
            final_dependencies = (fence_id,)
            for calls in manifests.values():
                calls.append(CommunicationCall(fence_order, "world", "all_reduce_sum", (1,), "float32"))
        graph.add(Task(completion_id, Lane.CPU, lambda ctx: None, final_dependencies))
        graph.validate()
        return PipelineGraphPlan(
            graph, local_forward, local_backward, local_inputs, local_gradients,
            dict(local_forward), {rank: tuple(calls) for rank, calls in manifests.items()},
            completion_id, schedule.max_live_microbatches(self.stage), dependencies, communication,
            retirement_ids,
        )


def _validate_lowered_dependencies(
    graph: TaskGraph, required: Mapping[str, tuple[str, ...]],
) -> None:
    """Check the compiler contract without executing a task or importing torch."""
    for key in required:
        if key not in graph.tasks:
            raise ValueError(f"Stage lowerer did not emit required output task {key!r}")
    graph.topological_order()
    for key, dependencies in required.items():
        missing = set(dependencies)
        visited: set[str] = set()
        pending = list(graph.tasks[key].dependencies)
        # Stop as soon as the small set of public entry dependencies is found;
        # retaining an ancestor set for every internal task would be quadratic
        # in memory for a long microbatch/parameter-offload graph.
        while pending and missing:
            predecessor = pending.pop()
            if predecessor in visited:
                continue
            visited.add(predecessor)
            missing.discard(predecessor)
            pending.extend(graph.tasks[predecessor].dependencies)
        if missing:
            raise ValueError(f"Lowered task {key!r} dropped required dependencies: {sorted(missing)}")
