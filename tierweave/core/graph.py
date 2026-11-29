"""Dependency graph and backend contracts. This module never imports PyTorch."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, Sequence


class Lane(str, Enum):
    CPU = "cpu"
    COMPUTE = "compute"
    H2D = "h2d"
    D2H = "d2h"
    COMM = "comm"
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
        if self.communication_order is not None:
            if (isinstance(self.communication_order, bool) or
                    not isinstance(self.communication_order, int) or self.communication_order < 0):
                raise ValueError("Communication order must be a nonnegative integer")
            if self.lane is not Lane.COMM:
                raise ValueError("Ordered communication must execute on the COMM lane")
        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(self, "resources", MappingProxyType(resources))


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


class TaskGraph:
    """A deterministic DAG. No distributed communication is inferred from timing."""

    def __init__(self) -> None:
        self.tasks: dict[str, Task] = {}

    def add(self, task: Task) -> str:
        if not task.id or task.id in self.tasks:
            raise ValueError(f"Duplicate or empty task id: {task.id!r}")
        self.tasks[task.id] = task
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

    def effective_dependencies(self) -> dict[str, tuple[str, ...]]:
        """Explicit data dependencies plus the deterministic communication chain."""
        result = {key: task.dependencies for key, task in self.tasks.items()}
        sequence = self.communication_sequence()
        for previous, current in zip(sequence, sequence[1:]):
            result[current] = tuple(dict.fromkeys((*result[current], previous)))
        return result

    def copy(self) -> TaskGraph:
        """Snapshot graph membership; immutable task descriptors can be shared."""
        result = TaskGraph()
        for key, task in self.tasks.items():
            if key != task.id:
                raise ValueError(f"Task graph key {key!r} does not match task id {task.id!r}")
            result.add(task)
        return result

    def topological_order(self, *, include_communication: bool = False) -> tuple[str, ...]:
        import heapq

        dependencies = (self.effective_dependencies() if include_communication else
                        {key: task.dependencies for key, task in self.tasks.items()})
        indegree = {key: len(deps) for key, deps in dependencies.items()}
        successors: dict[str, list[str]] = {key: [] for key in self.tasks}
        for key, deps in dependencies.items():
            for dep in deps:
                if dep not in self.tasks:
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
        if len(order) != len(self.tasks):
            blocked = sorted(key for key, degree in indegree.items() if degree)
            raise ValueError(f"Dependency cycle: {blocked}")
        return tuple(order)

    def validate(self) -> None:
        self.topological_order()
        # Validate the actual graph used by both backends and the simulator,
        # rather than maintaining a second approximation of implicit ordering.
        self.communication_sequence()
        try:
            self.topological_order(include_communication=True)
        except ValueError as error:
            raise ValueError(f"Communication order conflicts with dependencies: {error}") from error

    def critical_paths(self) -> dict[str, float]:
        order = self.topological_order(include_communication=True)
        dependencies = self.effective_dependencies()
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
