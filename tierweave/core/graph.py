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
    OPTIMIZER = "optimizer"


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
            if self.lane not in {Lane.COMPUTE, Lane.OPTIMIZER, Lane.COMM}:
                raise ValueError("Fused operations require a compute, optimizer or communication lane")
        if self.communication_order is not None:
            if (isinstance(self.communication_order, bool) or
                    not isinstance(self.communication_order, int) or self.communication_order < 0):
                raise ValueError("Communication order must be a nonnegative integer")
            if self.fused is None and self.lane not in {Lane.COMM, Lane.CPU_COMM}:
                raise ValueError("Ordered communication must execute on a communication lane")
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

    def __init__(self, *, scheduling: SchedulingPolicy | None = None) -> None:
        if scheduling is not None and not isinstance(scheduling, SchedulingPolicy):
            raise TypeError("Graph scheduling must be a SchedulingPolicy")
        self.tasks: dict[str, Task] = {}
        self.scheduling = scheduling
        self.fused_certificate: tuple[Any, ...] | None = None

    def add(self, task: Task) -> str:
        if not task.id or task.id in self.tasks:
            raise ValueError(f"Duplicate or empty task id: {task.id!r}")
        self.tasks[task.id] = task
        self.fused_certificate = None
        return task.id

    def communication_sequence(self) -> tuple[str, ...]:
        communication = sorted(
            (task.communication_order, key) for key, task in self.tasks.items()
            if task.communication_order is not None
        )
        numbers = [number for number, _ in communication]
        if len(numbers) != len(set(numbers)):
            raise ValueError("Communication order must be unique within a rank")
        return tuple(key for _, key in communication)

    def communication_sequences(self) -> dict[str, tuple[str, ...]]:
        sequence = self.communication_sequence()
        return {domain: tuple(key for key in sequence
                              if self.tasks[key].communication_domain == domain)
                for domain in ("device", "cpu")}

    def effective_dependencies(self) -> dict[str, tuple[str, ...]]:
        """Completion dependencies, including certified physical admission gates.

        Launch ordering remains separate: it cannot supply task values or turn
        a launch-only cohort into an implicit completion barrier. A scheduling
        policy makes physical lane FIFO and capacity gates explicit so global
        certification sees dependencies that the device and executor impose.
        """
        if any(task.fused is not None for task in self.tasks.values()) and self.scheduling is None:
            raise ValueError("Fused operations require an explicit SchedulingPolicy")
        if self.scheduling is not None and not isinstance(self.scheduling, SchedulingPolicy):
            raise TypeError("Graph scheduling must be a SchedulingPolicy")
        result = {key: task.dependencies for key, task in self.tasks.items()}
        for sequence in self.communication_sequences().values():
            predecessors = ordered_completion_predecessors(tuple(self.tasks[key].fused for key in sequence))
            for index, current in enumerate(sequence):
                result[current] = tuple(dict.fromkeys(
                    (*result[current], *(sequence[previous] for previous in predecessors[index]))
                ))
        policy = self.scheduling
        if policy is None:
            return result

        launches = self.launch_dependencies()
        combined = {key: tuple(dict.fromkeys((*deps, *launches[key]))) for key, deps in result.items()}
        order = _topological_order(combined)
        previous_lane: dict[Lane, str] = {}
        for key in order:
            task = self.tasks[key]
            previous = previous_lane.get(task.lane)
            if previous is not None:
                result[key] = tuple(dict.fromkeys((*result[key], previous)))
            previous_lane[task.lane] = key
            for resource, amount in task.resources.items():
                if resource not in policy.capacities:
                    raise ValueError(f"No scheduling capacity configured for {resource!r}")
                if amount > policy.capacities[resource]:
                    raise ValueError(f"Task {key!r} exceeds scheduling capacity of {resource!r}")

        # Ordinary tasks retain the existing deterministic admission waves.
        # Host collectives have one independent in-flight slot: otherwise a
        # collective waiting on remote backward could consume the only slot
        # needed for local PP/backward progress. Its lane/order edges bound it.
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
        result: dict[str, tuple[str, ...]] = {key: () for key in self.tasks}
        for sequence in self.communication_sequences().values():
            for previous, current in zip(sequence, sequence[1:]):
                result[current] = (previous,)
        return result

    def execution_signature(self) -> tuple[Any, ...]:
        """Immutable declared execution identity, excluding Python action identity.

        A certificate attests to metadata and dependencies, not to arbitrary
        callback code. Fused adapter implementations have separate protocol
        registration obligations. Direct task/policy replacement is detected
        by comparing this signature again before execution.
        """
        policy = self.scheduling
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
                task.priority, task.estimated_seconds, task.communication_order, fused,
            ))
        return ("tierweave.execution.v1", scheduling, tuple(tasks))

    def copy(self) -> TaskGraph:
        """Snapshot graph membership; immutable task descriptors can be shared."""
        result = TaskGraph(scheduling=self.scheduling)
        for key, task in self.tasks.items():
            if key != task.id:
                raise ValueError(f"Task graph key {key!r} does not match task id {task.id!r}")
            result.add(task)
        result.fused_certificate = self.fused_certificate
        return result

    def topological_order(self, *, include_communication: bool = False) -> tuple[str, ...]:
        dependencies = (self.effective_dependencies() if include_communication else
                        {key: task.dependencies for key, task in self.tasks.items()})
        if include_communication:
            launches = self.launch_dependencies()
            dependencies = {key: tuple(dict.fromkeys((*deps, *launches[key])))
                            for key, deps in dependencies.items()}
        return _topological_order(dependencies)

    def validate(self) -> None:
        self.topological_order()
        if any(task.fused is not None for task in self.tasks.values()) and self.scheduling is None:
            raise ValueError("Fused operations require an explicit SchedulingPolicy")
        # Validate the actual graph used by both backends and the simulator,
        # rather than maintaining a second approximation of implicit ordering.
        self.communication_sequence()
        try:
            self.topological_order(include_communication=True)
        except ValueError as error:
            raise ValueError(f"Communication order conflicts with dependencies: {error}") from error

    def critical_paths(self) -> dict[str, float]:
        dependencies = self.effective_dependencies()
        launches = self.launch_dependencies()
        # Check the full issue order, but do not charge a predecessor's entire
        # duration to a launch-only edge. These scores omit host issue costs.
        order = _topological_order({
            key: tuple(dict.fromkeys((*deps, *launches[key]))) for key, deps in dependencies.items()
        })
        successors: dict[str, list[str]] = {key: [] for key in order}
        for key in order:
            for dep in dependencies[key]:
                successors[dep].append(key)
        scores: dict[str, float] = {}
        for key in reversed(order):
            scores[key] = self.tasks[key].estimated_seconds + max(
                (scores[child] for child in successors[key]), default=0.0
            )
        return scores
