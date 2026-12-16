"""Dependency graph and backend contracts. This module never imports PyTorch."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, Sequence

from .fused import FusedOpContract, SchedulingPolicy, ordered_completion_predecessors
from .cache import VersionedDict
from .execution_bindings import BoundTasks
from .task_values import TaskValue


class Lane(str, Enum):
    CPU = "cpu"
    COMPUTE = "compute"
    H2D = "h2d"
    D2H = "d2h"
    COMM = "comm"
    CPU_COMM = "cpu_comm"
    AUX_COMPUTE = "aux_compute"


def _wait_for_work(work: Any) -> BaseException | None:
    try:
        # Some adapters complete without a return value. Only an
        # explicit False reports that the wait did not complete.
        if work.wait() is False:
            raise RuntimeError("Asynchronous Work.wait() returned False")
    except BaseException as error:
        return error
    return None


def wait_for_works(works: Sequence[Any]) -> None:
    """Attempt every outstanding join, preserving the first unconfirmed wait."""
    failure = None
    for work in works:
        error = _wait_for_work(work)
        if failure is None:
            failure = error
    if failure is not None:
        raise failure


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
    # The task's admitted requests, independent of total executor capacity.
    resources: Mapping[str, int] = field(default_factory=dict)
    _attempted_works: int = field(default=0, init=False, repr=False)
    _completion_error: BaseException | None = field(default=None, init=False, repr=False)

    def get(self, task_id: str) -> Any:
        return self.values[task_id]

    def track_work(self, work: Any) -> None:
        self.works.append(work)

    def record_completion_failure(self, error: BaseException) -> None:
        """Keep the first unconfirmed launch or join through task cleanup."""
        if self._completion_error is None:
            self._completion_error = error

    def track_works(self, works: Sequence[Any]) -> None:
        """Register the completion handles for a nonempty asynchronous batch."""
        if not works:
            error = RuntimeError("Asynchronous batch returned no completion")
            self.record_completion_failure(error)
            raise error
        self.works.extend(works)

    def join_works(self) -> None:
        """Join new work once. A failed join remains unsafe for later calls."""
        failure = self._finish_works()
        if failure is not None:
            raise failure

    def _finish_works(self) -> BaseException | None:
        """Also attempt work registered by finalizers after a prior failure."""
        while self._attempted_works < len(self.works):
            work = self.works[self._attempted_works]
            # A wait can itself register and join new work. Reserve its
            # record before entering it, independently of the outcome.
            self._attempted_works += 1
            error = _wait_for_work(work)
            if error is not None:
                self.record_completion_failure(error)
        return self._completion_error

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
        if type(self.action) is TaskValue and self.action.source is not None and self.action.source not in dependencies:
            raise ValueError("TaskValue source must be a direct task dependency")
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

    def with_action(self, action: Callable[[TaskContext], Any]) -> Task:
        """Share validated immutable metadata when only execution binding changes."""
        if not callable(action):
            raise TypeError("Task action must be callable")
        if type(action) is TaskValue and action.source is not None and action.source not in self.dependencies:
            raise ValueError("TaskValue source must be a direct task dependency")
        if type(self) is not Task:
            return replace(self, action=action)
        result = object.__new__(Task)
        result.__dict__.update(self.__dict__)
        object.__setattr__(result, "action", action)
        return result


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
    """Reusable graph analysis, containing no opaque actions or execution state.

    Submission edges include launch ordering; value consumers include only
    completion dependencies. Executors copy the counters for each invocation.
    Logical value declarations contain only source names and selectors.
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
    task_values: Mapping[str, TaskValue] = field(default_factory=dict)
    shared_resource_requests: Mapping[str, tuple[tuple[str, int], ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("dependencies", "launch_dependencies", "communication_sequences", "submission_successors"):
            object.__setattr__(self, name, MappingProxyType({
                key: tuple(value) for key, value in getattr(self, name).items()
            }))
        for name in ("critical_paths", "in_degree", "consumer_counts"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        for name in ("signature", "order", "declared_order", "communication_sequence"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "task_values", MappingProxyType(dict(self.task_values)))
        object.__setattr__(self, "shared_resource_requests", MappingProxyType({
            key: tuple(items) for key, items in self.shared_resource_requests.items()
        }))


def _shared_resource_requests(tasks: Mapping[str, Task]) -> dict[str, tuple[tuple[str, int], ...]]:
    """Identify repeated multi-resource claims within each admission domain."""
    groups: dict[tuple[bool, frozenset[tuple[str, int]]], list[str]] = {}
    for key, task in tasks.items():
        resources = task.resources
        if len(resources) < 2 or any(type(amount) is not int for amount in resources.values()):
            continue
        group = (task.lane is Lane.CPU_COMM, frozenset(resources.items()))
        groups.setdefault(group, []).append(key)
    shared = {}
    for (_, items), keys in groups.items():
        if len(keys) > 1:
            # Preserve the signature's order independence. Profiling still
            # observes each task's original declaration during admission.
            request = tuple(sorted(items))
            shared.update(dict.fromkeys(keys, request))
    return shared


def _topological_order(
    dependencies: Mapping[str, Sequence[str]], *, priorities: Mapping[str, int] | None = None,
) -> tuple[str, ...]:
    """Deterministic task order without calling graph dependency construction."""
    import heapq

    indegree = {key: len(set(deps)) for key, deps in dependencies.items()}
    successors: dict[str, list[str]] = {key: [] for key in dependencies}
    for key, deps in dependencies.items():
        for dep in set(deps):
            if dep not in dependencies:
                raise ValueError(f"Task {key!r} depends on missing task {dep!r}")
            successors[dep].append(key)
    priorities = {} if priorities is None else priorities
    ready = [(-priorities.get(key, 0), key) for key, count in indegree.items() if count == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        _, key = heapq.heappop(ready)
        order.append(key)
        for successor in successors[key]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                heapq.heappush(ready, (-priorities.get(successor, 0), successor))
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
        self._structure_revision = 0
        self._tasks: VersionedDict[str, Task] = VersionedDict()
        self._bindings: Any = None
        self._bound_tasks: BoundTasks | None = None
        self.scheduling = scheduling
        self.communication_concurrency = communication_concurrency
        self.fused_certificate: tuple[Any, ...] | None = None
        self._execution_plan: GraphExecutionPlan | None = None
        self._signature_token: Any = None
        self._signature: tuple[Any, ...] | None = None
        self._features_token: Any = None
        self._features: Any = None

    @property
    def tasks(self) -> Any:
        if self._bindings is None:
            return self._tasks
        if self._bound_tasks is None:
            self._bound_tasks = BoundTasks(self._tasks, self._bindings)
        return self._bound_tasks

    @tasks.setter
    def tasks(self, values: Mapping[str, Task]) -> None:
        self._tasks = values.copy() if isinstance(values, VersionedDict) else VersionedDict(values)
        self._bound_tasks = None
        self._structure_revision += 1

    @property
    def scheduling(self) -> SchedulingPolicy | None:
        return self._scheduling

    @scheduling.setter
    def scheduling(self, policy: SchedulingPolicy | None) -> None:
        if getattr(self, "_scheduling", None) is not policy:
            self._structure_revision += 1
        self._scheduling = policy

    @property
    def communication_concurrency(self) -> bool:
        return self._communication_concurrency

    @communication_concurrency.setter
    def communication_concurrency(self, enabled: bool) -> None:
        if getattr(self, "_communication_concurrency", None) is not enabled:
            self._structure_revision += 1
        self._communication_concurrency = enabled

    @property
    def execution_tasks(self) -> Mapping[str, Task]:
        """Unbound immutable descriptors for runtimes accepting execution bindings."""
        return self._tasks

    @property
    def execution_bindings(self) -> Any:
        return self._bindings

    @property
    def revision(self) -> tuple[Any, ...]:
        return (self._structure_revision, self._tasks.revision)

    def bind(self, bindings: Any) -> TaskGraph:
        """Bind fresh run state without recreating or validating any Task."""
        if self._bindings is not None:
            raise ValueError("Bind a template, not an already bound execution graph")
        if bindings is None:
            raise ValueError("Execution bindings must not be None")
        # Prepare the reusable template, not only the short-lived bound copy.
        self.execution_plan()
        self.execution_features()
        result = self.copy()
        result._bindings = bindings
        return result

    def execution_features(self) -> tuple[bool, bool, frozenset[str], Mapping[str, int]]:
        """Cached backend requirements; dynamic completion state is never stored."""
        token = self.revision
        if self._features_token != token:
            fused, coalesced, queues, resources = False, False, set(), {}
            for task in self._tasks.values():
                fused |= task.fused is not None
                coalesced |= bool(task.coalesced)
                if task.communication_queue is not None:
                    queues.add(task.communication_queue)
                for name, amount in task.resources.items():
                    resources[name] = max(resources.get(name, 0), amount)
            self._features = (fused, coalesced, frozenset(queues), MappingProxyType(resources))
            self._features_token = token
        return self._features

    def add(self, task: Task) -> str:
        if not task.id or task.id in self.tasks:
            raise ValueError(f"Duplicate or empty task id: {task.id!r}")
        self.tasks[task.id] = task
        self.fused_certificate = None
        self._execution_plan = None
        return task.id

    def communication_sequence(self) -> tuple[str, ...]:
        communication = sorted(
            (task.communication_order, key) for key, task in self._tasks.items()
            if task.communication_order is not None
        )
        numbers = [number for number, _ in communication]
        if len(numbers) != len(set(numbers)):
            raise ValueError("Communication order must be unique within a rank")
        expanded = [order for _, key in communication for order in (
            self._tasks[key].coalesced or (self._tasks[key].communication_order,))]
        if len(expanded) != len(set(expanded)):
            raise ValueError("Coalesced communication members must have unique ordinals within a rank")
        for domain in ("device", "cpu"):
            orders = [order for _, key in communication if self._tasks[key].communication_domain == domain
                      for order in (self._tasks[key].coalesced or (self._tasks[key].communication_order,))]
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
        result = {key: task.dependencies for key, task in self._tasks.items()}
        for sequence in sequences.values():
            predecessors = ordered_completion_predecessors(
                tuple(self._tasks[key].fused for key in sequence),
                tuple(self._tasks[key].communication_queue for key in sequence),
                concurrent=self.communication_concurrency,
            )
            for index, current in enumerate(sequence):
                result[current] = tuple(dict.fromkeys(
                    (*result[current], *(sequence[previous] for previous in predecessors[index]))
                ))
        policy = self.scheduling
        if policy is None:
            # A collective holding scratch may block a producer needed for
            # remote progress. Only a single ordered domain has implicit gates.
            domains = {task.communication_domain if task.communication_order is not None else None
                       for task in self._tasks.values() if "communication_temporary_bytes" in task.resources}
            if len(domains) > 1:
                raise ValueError("Sharing communication_temporary_bytes across task domains requires a SchedulingPolicy")
            return result

        combined = {key: tuple(dict.fromkeys((*deps, *launches[key]))) for key, deps in result.items()}
        # Use the executor's declared priority before imposing FIFO/capacity
        # gates. Lexical task names must not push ready high-priority work
        # behind later producers; dependencies and launch order still win.
        order = _topological_order(combined, priorities={key: task.priority for key, task in self._tasks.items()})
        previous_lane: dict[tuple[Lane, str | None], str] = {}
        for key in order:
            task = self._tasks[key]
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
            if self._tasks[key].lane is Lane.CPU_COMM:
                continue
            resources = self._tasks[key].resources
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
        host_resources = {resource for task in self._tasks.values() if task.lane is Lane.CPU_COMM
                          for resource in task.resources}
        for resource in sorted(host_resources):
            previous_resource_wave: tuple[str, ...] = ()
            resource_wave: list[str] = []
            resource_used = 0
            for key in order:
                amount = self._tasks[key].resources.get(resource, 0)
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
        by comparing this signature again before execution. Explicit TaskValue
        selectors are execution metadata, unlike opaque action identity.
        """
        token = self.revision
        if self._signature_token == token and self._signature is not None:
            return self._signature
        policy = self.scheduling
        if type(self.communication_concurrency) is not bool:
            raise TypeError("Communication concurrency must be a bool")
        if policy is not None and not isinstance(policy, SchedulingPolicy):
            raise TypeError("Graph scheduling must be a SchedulingPolicy")
        scheduling = None if policy is None else (
            tuple(sorted(policy.capacities.items())), policy.max_in_flight,
        )
        tasks = []
        for key, task in sorted(self._tasks.items()):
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
                ((task.action.source, task.action.item)
                 if type(task) is Task and type(task.action) is TaskValue else None),
            ))
        signature = ("tierweave.execution.v3", scheduling, self.communication_concurrency, tuple(tasks))
        if self._signature != signature:
            self._signature = signature
        self._signature_token = token
        return self._signature

    def copy(self) -> TaskGraph:
        """Snapshot graph membership; immutable task descriptors can be shared."""
        result = TaskGraph(scheduling=self.scheduling, communication_concurrency=self.communication_concurrency)
        signature = self.execution_signature()
        result._tasks = self._tasks.copy()
        result._bindings = self._bindings
        result.fused_certificate = self.fused_certificate
        # Metadata is immutable and action-free. execution_plan() checks its
        # signature even after direct replacement of tasks or scheduling.
        result._execution_plan = self._execution_plan
        result._signature = signature
        result._signature_token = result.revision
        if self._features_token == self.revision:
            result._features = self._features
            result._features_token = result.revision
        return result

    def topological_order(self, *, include_communication: bool = False) -> tuple[str, ...]:
        if include_communication:
            return self.execution_plan().order
        if self._execution_plan is not None and self._execution_plan.signature == self.execution_signature():
            return self._execution_plan.declared_order
        return _topological_order({key: task.dependencies for key, task in self._tasks.items()})

    def validate(self) -> None:
        self.execution_plan()

    def critical_paths(self) -> dict[str, float]:
        return dict(self.execution_plan().critical_paths)

    def execution_plan(self) -> GraphExecutionPlan:
        """Validate and cache structural analysis, checking mutable membership.

        Replacing opaque actions alone preserves the plan. Changing any execution
        metadata, including policy, requires fresh analysis and certification.
        This cache never carries task values, events, leases or versions.
        """
        signature = self.execution_signature()
        if self._execution_plan is not None and self._execution_plan.signature == signature:
            return self._execution_plan
        declared_order = _topological_order({key: task.dependencies for key, task in self._tasks.items()})
        if any(task.fused is not None for task in self._tasks.values()) and self.scheduling is None:
            raise ValueError("Fused operations require an explicit SchedulingPolicy")
        sequence = self.communication_sequence()
        sequences = {domain: tuple(key for key in sequence
                                   if self._tasks[key].communication_domain == domain)
                     for domain in ("device", "cpu")}
        launches: dict[str, tuple[str, ...]] = {key: () for key in self._tasks}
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
            scores[key] = self._tasks[key].estimated_seconds + max(
                (scores[child] for child in successors[key]), default=0.0
            )
        plan = GraphExecutionPlan(
            signature=signature, dependencies=dependencies, launch_dependencies=launches,
            communication_sequences=sequences, critical_paths=scores,
            submission_successors={key: tuple(children) for key, children in submission_successors.items()},
            in_degree={key: len(deps) for key, deps in submission_dependencies.items()},
            consumer_counts={key: len(children) for key, children in successors.items()},
            order=order, declared_order=declared_order, communication_sequence=sequence,
            shared_resource_requests=_shared_resource_requests(self._tasks),
            task_values={key: task.action for key, task in self._tasks.items()
                         if type(task) is Task and type(task.action) is TaskValue
                         and not task.resources and task.communication_order is None
                         and task.fused is None and task.communication_queue is None
                         and not task.coalesced and task.lane not in (Lane.COMM, Lane.CPU_COMM)},
        )
        self._execution_plan = plan
        return plan
