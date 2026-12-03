"""Dependency graph and backend contracts. This module never imports PyTorch."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, Sequence

from .fused import FusedOpContract, SchedulingPolicy, ordered_completion_predecessors


class Lane(str, Enum):
    CPU = "cpu"
    COMPUTE = "compute"
    H2D = "h2d"
    D2H = "d2h"
    COMM = "comm"
    CPU_COMM = "cpu_comm"
    AUX_COMPUTE = "aux_compute"


@dataclass
class TaskContext:
    """Values are available on the task's lane after its dependency waits.

    CUDA actions must register asynchronous distributed Work objects with
    ``track_work``. References in ``retain`` stay alive until device completion.
    Actions must not launch untracked work on unrelated streams.
    """

    task_id: str
    values: Mapping[str, Any]
    backend: Any
    lane: Lane | None = None
    communication_order: int | None = None
    works: list[Any] = field(default_factory=list)
    retained: list[Any] = field(default_factory=list)
    fused: FusedOpContract | None = None
    # Per-invocation state belongs to the bound action, never to graph analysis.
    bindings: Any = None
    communication_queue: str | None = None
    coalesced: tuple[int, ...] = ()

    def get(self, task_id: str) -> Any:
        return self.values[task_id]

    def track_work(self, work: Any) -> None:
        self.works.append(work)

    def retain(self, *objects: Any) -> None:
        self.retained.extend(objects)


@dataclass(frozen=True)
class Task:
    id: str
    lane: Lane
    action: Callable[[TaskContext], Any]
    dependencies: tuple[str, ...] = ()
    priority: int = 0
    estimated_seconds: float = 0.0
    # Resource capacity is held from submission until actual completion.
    resources: Mapping[str, int] = field(default_factory=dict)
    # Ordered distributed calls must carry a unique, predetermined local order.
    communication_order: int | None = None
    fused: FusedOpContract | None = None
    # Named queues assert a compiler/adapter-proven independent buffer and
    # progress contract. None remains a conservative communication boundary.
    communication_queue: str | None = None
    coalesced: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("Task id must be a nonempty string")
        if not isinstance(self.lane, Lane):
            raise ValueError("Task lane must be a Lane value")
        if not callable(self.action):
            raise ValueError("Task action must be callable")
        if isinstance(self.dependencies, (str, bytes)):
            raise ValueError("Dependencies must be a sequence of task ids")
        dependencies = tuple(self.dependencies)
        if any(not isinstance(key, str) or not key for key in dependencies):
            raise ValueError("Dependencies must contain nonempty task ids")
        if len(set(dependencies)) != len(dependencies):
            raise ValueError("Task dependencies must not contain duplicates")
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise ValueError("Priority must be an integer")
        if (isinstance(self.estimated_seconds, bool) or
                not isinstance(self.estimated_seconds, (int, float)) or
                not math.isfinite(self.estimated_seconds) or self.estimated_seconds < 0):
            raise ValueError("Estimated duration must be finite and nonnegative")
        resources = dict(self.resources)
        for name, amount in resources.items():
            if (not isinstance(name, str) or not name or isinstance(amount, bool) or
                    not isinstance(amount, int) or amount <= 0):
                raise ValueError("Resource requests require nonempty names and positive integers")
        if self.fused is not None:
            if not isinstance(self.fused, FusedOpContract):
                raise TypeError("Task fused contract must be a FusedOpContract")
            if self.communication_order is None:
                raise ValueError("Fused operations require an explicit communication_order")
            if self.lane not in {Lane.COMPUTE, Lane.AUX_COMPUTE, Lane.COMM}:
                raise ValueError("Fused operations require a compute, auxiliary compute or communication lane")
        if self.communication_order is not None:
            if (isinstance(self.communication_order, bool) or
                    not isinstance(self.communication_order, int) or self.communication_order < 0):
                raise ValueError("Communication order must be a nonnegative integer")
            if self.fused is None and self.lane not in {Lane.COMM, Lane.CPU_COMM}:
                raise ValueError("Ordered communication must execute on a communication lane")
        if self.communication_queue is not None:
            if (not isinstance(self.communication_queue, str) or not self.communication_queue.strip()
                    or self.lane is not Lane.COMM or self.communication_order is None or self.fused is not None):
                raise ValueError("Communication queues require named, ordered ordinary device communication")
        coalesced = tuple(self.coalesced)
        if coalesced:
            if (len(coalesced) < 2 or any(type(order) is not int or order < 0 for order in coalesced)
                    or coalesced != tuple(sorted(set(coalesced)))
                    or self.communication_order != coalesced[0] or self.lane is not Lane.COMM
                    or self.communication_queue is None or self.fused is not None):
                raise ValueError("Coalesced tasks require ordered members and one ordinary device queue")
        object.__setattr__(self, "coalesced", coalesced)
        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(self, "resources", MappingProxyType(resources))

    @property
    def communication_domain(self) -> str:
        """Host collectives and CUDA communication have independent issue queues."""
        return "cpu" if self.lane is Lane.CPU_COMM else "device"


class Completion(Protocol):
    def done(self) -> bool:
        """Check actual completion and surface an asynchronous execution failure."""
        ...
    def value(self) -> Any:
        """Return a host-visible result; CUDA tensors may still be in flight."""
        ...
    def wait(self) -> Any:
        """Explicit host completion boundary (not used per CUDA dependency)."""
        ...
    def discard_value(self) -> None:
        """Release the output when no unsubmitted consumer needs it."""
        ...


class Backend(Protocol):
    def can_submit(self, task: Task, dependencies: Sequence[Completion]) -> bool: ...
    def submit(
        self, task: Task, dependencies: Mapping[str, Completion]
    ) -> Completion: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class GraphExecutionPlan:
    """Reusable graph analysis, containing no actions or execution state.

    Submission edges include launch ordering; value consumers include only
    completion dependencies. Executors copy the counters for each invocation.
    """

    signature: tuple[Any, ...]
    dependencies: Mapping[str, tuple[str, ...]]
    launch_dependencies: Mapping[str, tuple[str, ...]]
    communication_sequences: Mapping[str, tuple[str, ...]]
    critical_paths: Mapping[str, float]
    submission_successors: Mapping[str, tuple[str, ...]]
    in_degree: Mapping[str, int]
    consumer_counts: Mapping[str, int]
    order: tuple[str, ...]
    declared_order: tuple[str, ...]
    communication_sequence: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("dependencies", "launch_dependencies", "communication_sequences", "submission_successors"):
            object.__setattr__(self, name, MappingProxyType({
                key: tuple(value) for key, value in getattr(self, name).items()
            }))
        for name in ("critical_paths", "in_degree", "consumer_counts"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        for name in ("signature", "order", "declared_order", "communication_sequence"):
            object.__setattr__(self, name, tuple(getattr(self, name)))


def _topological_order(dependencies: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    """Deterministic task order without calling graph dependency construction."""
    import heapq

    indegree = {key: len(set(deps)) for key, deps in dependencies.items()}
    successors: dict[str, list[str]] = {key: [] for key in dependencies}
    for key, deps in dependencies.items():
        for dep in set(deps):
            if dep not in dependencies:
                raise ValueError(f"Task {key!r} depends on missing task {dep!r}")
            successors[dep].append(key)
    ready = [key for key, count in indegree.items() if count == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        key = heapq.heappop(ready)
        order.append(key)
        for successor in successors[key]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                heapq.heappush(ready, successor)
    if len(order) != len(dependencies):
        blocked = sorted(key for key, degree in indegree.items() if degree)
        raise ValueError(f"Dependency cycle: {blocked}")
    return tuple(order)


class TaskGraph:
    """A deterministic DAG. No distributed communication is inferred from timing."""

    def __init__(
        self, *, scheduling: SchedulingPolicy | None = None, communication_concurrency: bool = True,
    ) -> None:
        if scheduling is not None and not isinstance(scheduling, SchedulingPolicy):
            raise TypeError("Graph scheduling must be a SchedulingPolicy")
        if type(communication_concurrency) is not bool:
            raise TypeError("Communication concurrency must be a bool")
        self.tasks: dict[str, Task] = {}
        self.scheduling = scheduling
        self.communication_concurrency = communication_concurrency
        self.fused_certificate: tuple[Any, ...] | None = None
        self._execution_plan: GraphExecutionPlan | None = None

    def add(self, task: Task) -> str:
        if not task.id or task.id in self.tasks:
            raise ValueError(f"Duplicate or empty task id: {task.id!r}")
        self.tasks[task.id] = task
        self.fused_certificate = None
        self._execution_plan = None
        return task.id

    def communication_sequence(self) -> tuple[str, ...]:
        communication = sorted(
            (task.communication_order, key) for key, task in self.tasks.items()
            if task.communication_order is not None
        )
        numbers = [number for number, _ in communication]
        if len(numbers) != len(set(numbers)):
            raise ValueError("Communication order must be unique within a rank")
        expanded = [order for _, key in communication for order in (
            self.tasks[key].coalesced or (self.tasks[key].communication_order,))]
        if len(expanded) != len(set(expanded)):
            raise ValueError("Coalesced communication members must have unique ordinals within a rank")
        for domain in ("device", "cpu"):
            orders = [order for _, key in communication if self.tasks[key].communication_domain == domain
                      for order in (self.tasks[key].coalesced or (self.tasks[key].communication_order,))]
            if orders != sorted(orders):
                raise ValueError("Coalesced communication members must preserve domain submission order")
        return tuple(key for _, key in communication)

    def communication_sequences(self) -> dict[str, tuple[str, ...]]:
        return dict(self.execution_plan().communication_sequences)

    def effective_dependencies(self) -> dict[str, tuple[str, ...]]:
        """Completion dependencies, including certified physical admission gates.

        Launch ordering remains separate: it cannot supply task values or turn
        a launch-only cohort into an implicit completion barrier. A scheduling
        policy makes CUDA/CPU_COMM queue FIFO and capacity gates explicit so
        global certification sees dependencies that the backend and executor
        impose. Ordinary CPU tasks share a bounded worker pool, not one FIFO.
        """
        return dict(self.execution_plan().dependencies)

    def _effective_dependencies(
        self, sequences: Mapping[str, tuple[str, ...]], launches: Mapping[str, tuple[str, ...]],
    ) -> dict[str, tuple[str, ...]]:
        result = {key: task.dependencies for key, task in self.tasks.items()}
        for sequence in sequences.values():
            predecessors = ordered_completion_predecessors(
                tuple(self.tasks[key].fused for key in sequence),
                tuple(self.tasks[key].communication_queue for key in sequence),
                concurrent=self.communication_concurrency,
            )
            for index, current in enumerate(sequence):
                result[current] = tuple(dict.fromkeys(
                    (*result[current], *(sequence[previous] for previous in predecessors[index]))
                ))
        policy = self.scheduling
        if policy is None:
            return result

        combined = {key: tuple(dict.fromkeys((*deps, *launches[key]))) for key, deps in result.items()}
        order = _topological_order(combined)
        previous_lane: dict[tuple[Lane, str | None], str] = {}
        for key in order:
            task = self.tasks[key]
            # CPU workers can run independent tasks concurrently. Data/lease
            # dependencies remain explicit; admission waves below still bound
            # outstanding work. Each physical CUDA queue and CPU collective
            # queue retains FIFO; ordinary COMM queues can use separate streams.
            if task.lane is not Lane.CPU:
                queue = task.communication_queue if self.communication_concurrency else None
                lane_key = (task.lane, queue)
                previous = previous_lane.get(lane_key)
                if previous is not None:
                    result[key] = tuple(dict.fromkeys((*result[key], previous)))
                previous_lane[lane_key] = key
            for resource, amount in task.resources.items():
                if resource not in policy.capacities:
                    raise ValueError(f"No scheduling capacity configured for {resource!r}")
                if amount > policy.capacities[resource]:
                    raise ValueError(f"Task {key!r} exceeds scheduling capacity of {resource!r}")

        # Ordinary tasks retain the existing deterministic admission waves.
        # Host collectives have one independent in-flight slot: otherwise a
        # collective waiting on remote progress could consume the only slot
        # needed by local producers. Its lane/order edges bound it.
        previous_wave: tuple[str, ...] = ()
        current_wave: list[str] = []
        used = {resource: 0 for resource in policy.capacities}
        for key in order:
            if self.tasks[key].lane is Lane.CPU_COMM:
                continue
            resources = self.tasks[key].resources
            if (len(current_wave) >= policy.max_in_flight or any(
                used[resource] + amount > policy.capacities[resource]
                for resource, amount in resources.items()
            )):
                previous_wave = tuple(current_wave)
                current_wave = []
                used = {resource: 0 for resource in policy.capacities}
            result[key] = tuple(dict.fromkeys((*result[key], *previous_wave)))
            current_wave.append(key)
            for resource, amount in resources.items():
                used[resource] += amount
        # Explicit hardware resources still apply across both execution
        # domains. Include host collectives in a resource's capacity waves
        # whenever they claim it; no implicit device/host serialization is
        # introduced for resources that CPU communication does not use.
        host_resources = {resource for task in self.tasks.values() if task.lane is Lane.CPU_COMM
                          for resource in task.resources}
        for resource in sorted(host_resources):
            previous_resource_wave: tuple[str, ...] = ()
            resource_wave: list[str] = []
            resource_used = 0
            for key in order:
                amount = self.tasks[key].resources.get(resource, 0)
                if not amount:
                    continue
                if resource_used + amount > policy.capacities[resource]:
                    previous_resource_wave = tuple(resource_wave)
                    resource_wave = []
                    resource_used = 0
                result[key] = tuple(dict.fromkeys((*result[key], *previous_resource_wave)))
                resource_wave.append(key)
                resource_used += amount
        return result

    def launch_dependencies(self) -> dict[str, tuple[str, ...]]:
        """Host submission order only; these edges never carry input values."""
        return dict(self.execution_plan().launch_dependencies)

    def execution_signature(self) -> tuple[Any, ...]:
        """Immutable declared execution identity, excluding Python action identity.

        A certificate attests to metadata and dependencies, not to arbitrary
        callback code. Fused adapter implementations have separate protocol
        registration obligations. Direct task/policy replacement is detected
        by comparing this signature again before execution.
        """
        policy = self.scheduling
        if type(self.communication_concurrency) is not bool:
            raise TypeError("Communication concurrency must be a bool")
        if policy is not None and not isinstance(policy, SchedulingPolicy):
            raise TypeError("Graph scheduling must be a SchedulingPolicy")
        scheduling = None if policy is None else (
            tuple(sorted(policy.capacities.items())), policy.max_in_flight,
        )
        tasks = []
        for key, task in sorted(self.tasks.items()):
            if key != task.id:
                raise ValueError(f"Task graph key {key!r} does not match task id {task.id!r}")
            contract = task.fused
            fused = None if contract is None else (
                contract.protocol, contract.group, contract.signature, contract.ordering,
                contract.launch_domain, contract.completion, contract.progress,
            )
            tasks.append((
                key, task.lane.value, task.dependencies, tuple(sorted(task.resources.items())),
                task.priority, task.estimated_seconds, task.communication_order, fused, task.communication_queue,
                task.coalesced,
            ))
        return ("tierweave.execution.v2", scheduling, self.communication_concurrency, tuple(tasks))

    def copy(self) -> TaskGraph:
        """Snapshot graph membership; immutable task descriptors can be shared."""
        result = TaskGraph(scheduling=self.scheduling, communication_concurrency=self.communication_concurrency)
        for key, task in self.tasks.items():
            if key != task.id:
                raise ValueError(f"Task graph key {key!r} does not match task id {task.id!r}")
            result.add(task)
        result.fused_certificate = self.fused_certificate
        # Metadata is immutable and action-free. execution_plan() checks its
        # signature even after direct replacement of tasks or scheduling.
        result._execution_plan = self._execution_plan
        return result

    def topological_order(self, *, include_communication: bool = False) -> tuple[str, ...]:
        if include_communication:
            return self.execution_plan().order
        if self._execution_plan is not None and self._execution_plan.signature == self.execution_signature():
            return self._execution_plan.declared_order
        return _topological_order({key: task.dependencies for key, task in self.tasks.items()})

    def validate(self) -> None:
        self.execution_plan()

    def critical_paths(self) -> dict[str, float]:
        return dict(self.execution_plan().critical_paths)

    def execution_plan(self) -> GraphExecutionPlan:
        """Validate and cache structural analysis, checking mutable membership.

        Replacing actions alone preserves the plan. Changing any execution
        metadata, including policy, requires fresh analysis and certification.
        This cache never carries task values, events, leases or versions.
        """
        signature = self.execution_signature()
        if self._execution_plan is not None and self._execution_plan.signature == signature:
            return self._execution_plan
        declared_order = _topological_order({key: task.dependencies for key, task in self.tasks.items()})
        if any(task.fused is not None for task in self.tasks.values()) and self.scheduling is None:
            raise ValueError("Fused operations require an explicit SchedulingPolicy")
        sequence = self.communication_sequence()
        sequences = {domain: tuple(key for key in sequence
                                   if self.tasks[key].communication_domain == domain)
                     for domain in ("device", "cpu")}
        launches: dict[str, tuple[str, ...]] = {key: () for key in self.tasks}
        for domain_sequence in sequences.values():
            for previous, current in zip(domain_sequence, domain_sequence[1:]):
                launches[current] = (previous,)
        try:
            dependencies = self._effective_dependencies(sequences, launches)
            submission_dependencies = {
                key: tuple(dict.fromkeys((*deps, *launches[key]))) for key, deps in dependencies.items()
            }
            order = _topological_order(submission_dependencies)
        except ValueError as error:
            raise ValueError(f"Communication order conflicts with dependencies: {error}") from error
        successors: dict[str, list[str]] = {key: [] for key in order}
        submission_successors: dict[str, list[str]] = {key: [] for key in order}
        for key in order:
            for dep in dependencies[key]:
                successors[dep].append(key)
            for dep in submission_dependencies[key]:
                submission_successors[dep].append(key)
        # Launch-only edges affect issue order, not value lifetime or the
        # predecessor's full duration in critical-path estimates.
        scores: dict[str, float] = {}
        for key in reversed(order):
            scores[key] = self.tasks[key].estimated_seconds + max(
                (scores[child] for child in successors[key]), default=0.0
            )
        plan = GraphExecutionPlan(
            signature=signature, dependencies=dependencies, launch_dependencies=launches,
            communication_sequences=sequences, critical_paths=scores,
            submission_successors={key: tuple(children) for key, children in submission_successors.items()},
            in_degree={key: len(deps) for key, deps in submission_dependencies.items()},
            consumer_counts={key: len(children) for key, children in successors.items()},
            order=order, declared_order=declared_order, communication_sequence=sequence,
        )
        self._execution_plan = plan
        return plan
