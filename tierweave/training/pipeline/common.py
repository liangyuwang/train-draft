"""Shared contracts and dependency utilities for ordinary and virtual PP."""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
from typing import Any, Callable, Mapping, Protocol, Sequence

from ...core.communication import CommunicationCall
from ...core.graph import Lane, Task, TaskContext, TaskGraph
from ...core.task_values import TaskValue
from ...core.tensors import TensorSpec
from ...core.pipeline_layout import PipelineLayout
from .schedules import Phase, PipelineOperation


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
    forward_ids: Mapping[int | tuple[int, int], str]
    backward_ids: Mapping[int | tuple[int, int], str]
    input_ids: Mapping[int | tuple[int, int], str]
    grad_ids: Mapping[int | tuple[int, int], str]
    output_ids: Mapping[int | tuple[int, int], str]
    manifests: Mapping[int, tuple[CommunicationCall, ...]]
    completion_id: str
    max_live_microbatches: int
    # Merged send/recv logical graph, useful for inspecting correctness offline.
    global_dependencies: Mapping[str, tuple[str, ...]]
    global_communication: tuple[str, ...]
    # CPU completion after stage adapter releases a microbatch's saved state.
    retirement_ids: Mapping[int | tuple[int, int], str] = field(default_factory=dict)
    # VPP maps use (logical stage, microbatch); ordinary PP keeps integer keys.
    virtual_chunks: int = 1
    layout: PipelineLayout | None = None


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
        graph.add(Task(token, Lane.CPU, TaskValue(), (source,), priority=20))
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
