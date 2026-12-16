"""Event-driven DAG execution with bounded in-flight resource reservations."""
from __future__ import annotations

import heapq
import json
import math
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from ..core.graph import Backend, Completion, GraphExecutionPlan, Lane, Task, TaskContext, TaskGraph
from ..core.execution_bindings import StaticStepContextBindings, prepare_execution_context
from ..core.step_context import run_with_step_context
from .fused import _ExecutionLease
from .completion import _ValueCompletion
from .profiling import DeviceTiming, RuntimeProfiler, RuntimeSpan, profile_task


@dataclass(frozen=True)
class TraceSpan:
    task_id: str
    lane: str
    submitted: float
    completed: float


@dataclass(frozen=True)
class ExecutionResult:
    outputs: Mapping[str, Any]
    spans: tuple[TraceSpan, ...]
    elapsed_seconds: float
    runtime_spans: tuple[RuntimeSpan, ...] = ()
    device_timings: tuple[DeviceTiming, ...] = ()

    def write_trace(self, path: str | Path) -> None:
        """Write host spans plus separate, unaligned CUDA event measurements."""
        dependency_ids = {span.task_id: span.metadata.get("dependencies", [])
                          for span in self.runtime_spans if span.category == "admission_wait"}
        events = [{
            "name": span.task_id, "cat": "host_observed", "ph": "X",
            "pid": 0, "tid": span.lane, "ts": span.submitted * 1e6,
            "dur": (span.completed - span.submitted) * 1e6,
            "args": {"dependencies": dependency_ids.get(span.task_id, [])},
        } for span in self.spans]
        events.extend({
            "name": span.name, "cat": span.category, "ph": "X",
            "pid": 0, "tid": f"host/{span.thread_id}", "ts": span.started * 1e6,
            "dur": (span.completed - span.started) * 1e6,
            "args": {**span.metadata, "task_id": span.task_id, "lane": span.lane},
        } for span in self.runtime_spans)
        Path(path).write_text(json.dumps({
            "traceEvents": events,
            "deviceTimings": [{"task_id": item.task_id, "lane": item.lane,
                               "seconds": item.seconds, "source": "cuda_event_lane"}
                              for item in self.device_timings],
        }, indent=2))


def _poll_interval(seconds: float) -> float:
    if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds) or seconds < 0):
        raise ValueError("Completion polling requires a finite nonnegative interval")
    return seconds


_ReadyEntry = tuple[int, float, str]
_Request = tuple[bool, tuple[tuple[str, int], ...]]
_Blocker = tuple[bool, str, int]


def _blocking_resource(resources: Mapping[str, int], available: Mapping[str, int]) -> str | None:
    for name, amount in resources.items():
        if amount > available[name]:
            return name
    return None


class _ResourceWaiters:
    """Merge eligible resource queues into the two ready heaps one head at a time."""

    def __init__(
        self, ready: dict[bool, list[_ReadyEntry]], available: Mapping[str, int],
        plan: GraphExecutionPlan, *, profile: bool,
    ) -> None:
        self.ready = ready
        self.available = available
        self.shared = plan.shared_resource_requests
        self.profile = profile
        self.individual: dict[str, list[tuple[bool, _ReadyEntry]]] = {}
        self.groups: dict[_Request, list[_ReadyEntry]] = {}
        self.queues: dict[_Blocker, list[_ReadyEntry]] = {}
        self.thresholds: dict[str, list[tuple[int, bool]]] = {}
        # Each nonempty queue either waits for a capacity threshold or has
        # one representative in ready. A representative owns no capacity.
        self.heads: dict[_Blocker, str] = {}
        self.sources: dict[str, _Blocker] = {}

    def block(self, name: str, resources: Mapping[str, int], domain: bool, entry: _ReadyEntry) -> None:
        # Moving to a different blocker may leave eligible tasks behind.
        key = entry[2]
        if self.sources:
            self._advance_queue(key)
        # Even a partial release can change a profiled task's first observed
        # blocker. Integer subclasses need not be hashable.
        amount = resources[name]
        if (self.profile and len(resources) > 1) or type(amount) is not int:
            self.individual.setdefault(name, []).append((domain, entry))
            return
        claims = self.shared.get(key)
        if claims:
            # Only the minimum also waits for capacity or competes in ready.
            request = (domain, claims)
            group = self.groups.get(request)
            if group is None:
                self.groups[request] = [entry]
            elif entry < group[0]:
                # Use the same less-than comparison as heapq. A smaller root
                # preserves heap order. The displaced task stays in its queue.
                group[0] = entry
            elif entry[2] != group[0][2]:
                heapq.heappush(group, entry)
                return
        self._park(domain, name, amount, entry)

    def _park(self, domain: bool, name: str, amount: int, entry: _ReadyEntry) -> None:
        # A single candidate needs no threshold heap.
        if not self.queues and name not in self.individual:
            self.individual[name] = [(domain, entry)]
            return
        blocker = (domain, name, amount)
        queue = self.queues.setdefault(blocker, [])
        head = self.heads.pop(blocker, None)
        if head is not None:
            # A competing submission consumed capacity. A head still in
            # ready now competes independently of the queue.
            del self.sources[head]
        if not queue or head is not None:
            heapq.heappush(self.thresholds.setdefault(name, []), (amount, domain))
        heapq.heappush(queue, entry)

    def release(self, name: str) -> None:
        thresholds = self.thresholds.get(name)
        while thresholds and thresholds[0][0] <= self.available[name]:
            amount, domain = heapq.heappop(thresholds)
            self._promote((domain, name, amount))
        for domain, entry in self.individual.pop(name, ()):
            heapq.heappush(self.ready[domain], entry)

    def advance(self, key: str, domain: bool) -> None:
        """After submission or refusal, advance the blocker queue and any identical claims."""
        if self.sources:
            self._advance_queue(key)
        if not self.groups:
            return
        claims = self.shared.get(key)
        if not claims:
            return
        request = (domain, claims)
        group = self.groups.get(request)
        if not group or group[0][2] != key:
            return
        heapq.heappop(group)
        if not group:
            del self.groups[request]
            return
        for name, amount in claims:
            if amount > self.available[name]:
                self._park(domain, name, amount, group[0])
                return
        heapq.heappush(self.ready[domain], group[0])

    def _advance_queue(self, key: str) -> None:
        blocker = self.sources.pop(key, None)
        if blocker is None:
            return
        del self.heads[blocker]
        domain, name, amount = blocker
        if amount > self.available[name]:
            heapq.heappush(self.thresholds.setdefault(name, []), (amount, domain))
        else:
            self._promote(blocker)

    def _promote(self, blocker: _Blocker) -> None:
        queue = self.queues[blocker]
        entry = heapq.heappop(queue)
        heapq.heappush(self.ready[blocker[0]], entry)
        if queue:
            self.heads[blocker] = entry[2]
            self.sources[entry[2]] = blocker
        else:
            del self.queues[blocker]


class Executor:
    """Submit independent work without turning CUDA dependencies into host waits.

    The backend decides whether a dependency can be expressed by a device event
    or must actually finish (notably CUDA -> CPU consumers). Resource tokens are
    released on completion, never merely on enqueue. Distributed calls follow
    their predeclared order even when different ranks become ready differently.
    ``max_in_flight`` bounds ordinary tasks. One independent CPU collective may
    also be in flight, so remote host waits cannot consume every progress slot.
    """

    def __init__(
        self, backend: Backend, *, capacities: Mapping[str, int] | None = None,
        max_in_flight: int = 64, poll_seconds: float = 0.0005, trace: bool = True,
    ) -> None:
        if isinstance(max_in_flight, bool) or not isinstance(max_in_flight, int) or max_in_flight <= 0:
            raise ValueError("Invalid executor bounds")
        self.backend = backend
        configured = dict(capacities or {})
        for name, value in configured.items():
            if (not isinstance(name, str) or not name or isinstance(value, bool) or
                    not isinstance(value, int) or value <= 0):
                raise ValueError("Resource capacities require nonempty names and positive integers")
        self.capacities = MappingProxyType(configured)
        self.max_in_flight = max_in_flight
        self.poll_seconds = _poll_interval(poll_seconds)
        if type(trace) is not bool:
            raise TypeError("trace must be a bool")
        self.trace = trace
        self._run_lock = threading.Lock()

    def run(self, graph: TaskGraph, *, outputs: Sequence[str] = (),
            max_poll_seconds: float | None = None) -> ExecutionResult:
        """Execute the graph, optionally capping idle polling sleeps for this call."""
        poll_seconds = self.poll_seconds
        if max_poll_seconds is not None:
            poll_seconds = min(poll_seconds, _poll_interval(max_poll_seconds))
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("Executor.run is not reentrant")
        acquired_backend = False
        execution_started = False
        failed = False
        release_backend = None
        try:
            acquire_backend = getattr(self.backend, "acquire_execution", None)
            release_backend = getattr(self.backend, "release_execution", None)
            has_lease = callable(acquire_backend) and callable(release_backend)
            if callable(acquire_backend) != callable(release_backend):
                raise ValueError("Backend execution ownership requires both acquire and release hooks")
            if has_lease:
                acquire_backend()
                acquired_backend = True
            # An action may close over the original graph. Its subsequent
            # edits must not change the in-flight run or its liveness counts.
            # Warm the source graph so repeated runs share structural analysis;
            # the snapshot still checks its own signature before execution.
            graph.execution_plan()
            graph.execution_features()
            graph = graph.copy()
            plan = graph.execution_plan()
            fused, coalesced, queues, resources = graph.execution_features()
            queued = graph.communication_concurrency and bool(queues)
            if fused and graph.fused_certificate != plan.signature:
                raise ValueError("Fused execution requires certification of the current graph")
            if queued and graph.fused_certificate != plan.signature:
                raise ValueError("Concurrent communication requires certification of the current graph")
            if coalesced and graph.fused_certificate != plan.signature:
                raise ValueError("Coalesced communication requires certification of the current graph")
            if graph.scheduling is not None and (
                dict(graph.scheduling.capacities) != dict(self.capacities)
                or graph.scheduling.max_in_flight != self.max_in_flight
            ):
                raise ValueError("Executor capacities/max_in_flight differ from the certified scheduling policy")
            validate_backend = getattr(self.backend, "validate_graph", None)
            if (fused or queued or coalesced) and not callable(validate_backend):
                raise ValueError("Backend must explicitly validate fused/concurrent communication support")
            if (fused or queued or coalesced) and not has_lease:
                raise ValueError("Fused/concurrent communication requires backend execution ownership hooks")
            if callable(validate_backend):
                validate_backend(graph)
            wanted = set(outputs)
            if wanted - graph.tasks.keys():
                raise ValueError(f"Unknown output tasks: {sorted(wanted - graph.tasks.keys())}")
            for resource, amount in resources.items():
                if resource not in self.capacities:
                    raise ValueError(f"No capacity configured for {resource!r}")
                if amount > self.capacities[resource]:
                    raise ValueError(f"Task exceeds capacity of {resource!r}")
            begin_graph = getattr(self.backend, "begin_graph", None)
            if callable(begin_graph):
                begin_graph(graph)
            execution_started = True
            return self._run(graph, wanted, plan, poll_seconds)
        except BaseException:
            failed = True
            raise
        finally:
            try:
                if acquired_backend:
                    try:
                        release_backend(failed=failed and execution_started)
                    except BaseException:
                        # Ownership cleanup must not replace the execution error.
                        if not failed:
                            raise
            finally:
                self._run_lock.release()

    def _run(
        self, graph: TaskGraph, wanted: set[str], plan: GraphExecutionPlan, poll_seconds: float,
    ) -> ExecutionResult:
        bound_natively = (
            getattr(self.backend, "supports_execution_bindings", False)
            and getattr(self.backend, "_execution_bindings", None) is graph.execution_bindings
        )
        tasks = graph.execution_tasks if bound_natively else graph.tasks
        submit = getattr(self.backend, "_submit_ready", self.backend.submit)
        poll_completed = getattr(self.backend, "_poll_completed", None)
        dependencies = plan.dependencies
        task_values = plan.task_values
        has_task_values = (bool(task_values) and StaticStepContextBindings.allows_task_values(graph.execution_bindings)
                           and getattr(self.backend, "supports_task_values", False) is True)
        consumers = dict(plan.consumer_counts)
        in_degree = dict(plan.in_degree)
        remaining = len(graph.tasks)
        # Separate admission queues let CPU communication make progress even
        # while all ordinary slots are occupied, without rescanning that heap.
        ready: dict[bool, list[_ReadyEntry]] = {False: [], True: []}
        resource_waiters: _ResourceWaiters | None = None
        completion_waiters: dict[str, set[str]] = {}
        waiting_dependencies: dict[str, set[str]] = {}
        backend_waiters: set[str] = set()
        handles: dict[str, Completion] = {}
        active: dict[str, None] = {}
        if has_task_values:
            value_waiters: dict[str, list[str]] = {}
            value_pending: dict[str, int] = {}
            value_completed: deque[str] = deque()

            def completed_tasks(native):
                # Native polling retains its submission order and error
                # behavior. Notifications may append more logical completions
                # while this queue is being drained.
                yield from native
                while value_completed:
                    yield value_completed.popleft()
        ordinary_active = 0
        cpu_communication_active = False
        available = dict(self.capacities)
        start_times: dict[str, float] = {}
        spans: list[TraceSpan] = []
        started = time.monotonic()
        profiler = getattr(self.backend, "profiler", None)
        ready_times: dict[str, float] = {}
        observed_waits: dict[str, set[str]] = {}
        initial_delay = min(poll_seconds, 0.00001)
        delay = initial_delay

        def enqueue(key: str) -> None:
            task = tasks[key]
            if profiler is not None:
                ready_times.setdefault(key, time.monotonic())
            heapq.heappush(ready[task.lane is Lane.CPU_COMM], (
                -task.priority, -plan.critical_paths[key], key,
            ))

        for key, count in in_degree.items():
            if count == 0:
                enqueue(key)

        def discard(key: str) -> None:
            if consumers[key] == 0 and key not in wanted:
                method = getattr(handles[key], "discard_value", None)
                if method is not None:
                    method()

        try:
            while remaining or active:
                progress = False
                # A custom backend may have admission gates unrelated to task
                # dependencies. Those gates still need periodic rechecking.
                for key in backend_waiters:
                    enqueue(key)
                backend_waiters.clear()
                # Preserve submission order for backends with ordered native
                # completion domains. Other backends keep per-handle polling.
                if has_task_values:
                    pending = ((key, handles[key]) for key in tuple(active) if key not in task_values)
                else:
                    pending = ((key, handles[key]) for key in tuple(active))
                completed = (poll_completed(pending) if poll_completed is not None else
                             (key for key, handle in pending if handle.done()))
                if has_task_values:
                    completed = completed_tasks(completed)
                for key in completed:
                    # Polling must surface exceptions; backend admission also
                    # checks values before dependency consumers launch.
                    del active[key]
                    if has_task_values:
                        for successor in value_waiters.pop(key, ()):
                            value_pending[successor] -= 1
                            if value_pending[successor] == 0:
                                del value_pending[successor]
                                handles[successor].complete()
                                value_completed.append(successor)
                    task = tasks[key]
                    if task.lane is Lane.CPU_COMM:
                        cpu_communication_active = False
                    else:
                        ordinary_active -= 1
                    for name, amount in task.resources.items():
                        available[name] += amount
                        if resource_waiters is not None:
                            resource_waiters.release(name)
                    for waiter in completion_waiters.pop(key, ()):
                        for dependency in waiting_dependencies.pop(waiter):
                            others = completion_waiters.get(dependency)
                            if others is not None:
                                others.discard(waiter)
                                if not others:
                                    del completion_waiters[dependency]
                        enqueue(waiter)
                    if self.trace:
                        spans.append(TraceSpan(key, task.lane.value,
                                               start_times.pop(key), time.monotonic() - started))
                    discard(key)
                    progress = True
                while True:
                    eligible = []
                    if ready[False] and ordinary_active < self.max_in_flight:
                        eligible.append(False)
                    if ready[True] and not cpu_communication_active:
                        eligible.append(True)
                    if not eligible:
                        break
                    queue = min(eligible, key=lambda domain: ready[domain][0])
                    entry = heapq.heappop(ready[queue])
                    key = entry[2]
                    task = tasks[key]
                    blocked_resource = _blocking_resource(task.resources, available) if task.resources else None
                    if blocked_resource is not None:
                        if profiler is not None:
                            observed_waits.setdefault(key, set()).add(f"resource:{blocked_resource}")
                        if resource_waiters is None:
                            resource_waiters = _ResourceWaiters(ready, available, plan, profile=profiler is not None)
                        resource_waiters.block(blocked_resource, task.resources, queue, entry)
                        continue
                    dep_handles = {dep: handles[dep] for dep in dependencies[key]}
                    if not self.backend.can_submit(task, tuple(dep_handles.values())):
                        unfinished = set(dependencies[key]).intersection(active)
                        if profiler is not None:
                            observed_waits.setdefault(key, set()).update(
                                f"dependency:{dep}" for dep in unfinished)
                            if not unfinished:
                                observed_waits.setdefault(key, set()).add("backend")
                        if unfinished:
                            waiting_dependencies[key] = unfinished
                            for dep in unfinished:
                                completion_waiters.setdefault(dep, set()).add(key)
                        else:
                            backend_waiters.add(key)
                        if resource_waiters is not None:
                            resource_waiters.advance(key, queue)
                        continue
                    submitted = time.monotonic() - started if self.trace or profiler is not None else 0.0
                    if profiler is not None:
                        profiler.record(RuntimeSpan(
                            key, task.lane.value, "task.admission", "admission_wait",
                            ready_times.pop(key), started + submitted, threading.get_ident(),
                            {"dependencies": list(dependencies[key]),
                             "observed_waits": sorted(observed_waits.pop(key, ()))},
                        ))
                    value = task_values.get(key) if has_task_values else None
                    if value is None:
                        handle = submit(task, dep_handles)
                    else:
                        # Resolve while dependencies are retained. A local reference
                        # to the result would outlive the completion's discard.
                        handle = _ValueCompletion(
                            value.resolve(None if value.source is None else dep_handles[value.source].value()),
                            dep_handles.values(),
                        )
                        unfinished = tuple(dep for dep in dependencies[key] if dep in active)
                        if unfinished:
                            value_pending[key] = len(unfinished)
                            for dep in unfinished:
                                value_waiters.setdefault(dep, []).append(key)
                        else:
                            handle.complete()
                            value_completed.append(key)
                    handles[key] = handle
                    if self.trace:
                        start_times[key] = submitted
                    remaining -= 1
                    active[key] = None
                    if task.lane is Lane.CPU_COMM:
                        cpu_communication_active = True
                    else:
                        ordinary_active += 1
                    for name, amount in task.resources.items():
                        available[name] -= amount
                    if resource_waiters is not None:
                        resource_waiters.advance(key, queue)
                    for dep in dependencies[key]:
                        consumers[dep] -= 1
                        discard(dep)
                    # Both value and launch edges wake successors on enqueue.
                    # Only value edges participate in backend completion waits
                    # and output lifetimes; launch edges keep each communication
                    # domain ordered without introducing a device event wait.
                    for successor in plan.submission_successors[key]:
                        in_degree[successor] -= 1
                        if in_degree[successor] == 0:
                            enqueue(successor)
                    progress = True
                if not progress:
                    if not active:
                        pending = sorted(graph.tasks.keys() - handles.keys())
                        raise RuntimeError(f"Scheduler stalled with pending tasks: {pending}")
                    # CUDA events still need polling. Start with a short yield
                    # after progress and back off only while nothing changes.
                    time.sleep(delay)
                    delay = min(poll_seconds, delay * 2)
                else:
                    delay = initial_delay
        except BaseException:
            # Let the owner close/drain the backend. Do not mask the originating
            # failure with a second cleanup exception or silently run new work.
            raise
        values = {key: handles[key].value() for key in wanted}
        runtime_spans, device_timings = profiler.snapshot() if profiler is not None else ((), ())
        return ExecutionResult(
            values, tuple(spans), time.monotonic() - started,
            tuple(replace(span, started=span.started - started, completed=span.completed - started)
                  for span in runtime_spans), device_timings,
        )


class _FutureCompletion:
    def __init__(self, future: Future[Any]) -> None:
        self._future: Future[Any] | None = future
        self._value: Any = None
        self._error: BaseException | None = None
        self._discarded = False

    def done(self) -> bool:
        if self._future is not None:
            if not self._future.done():
                return False
            try:
                result = self._future.result()
                if not self._discarded:
                    self._value = result
            except BaseException as error:
                self._error = error
            self._future = None
        if self._error is not None:
            raise self._error
        return True

    def value(self) -> Any:
        if not self.done():
            raise RuntimeError("CPU task result is not ready")
        if self._discarded:
            raise RuntimeError("Task result has been retired")
        return self._value

    def wait(self) -> Any:
        if self._future is not None:
            # done() owns error retention so repeated checks are consistent.
            try:
                self._future.result()
            except BaseException:
                pass
        self.done()
        return None if self._discarded else self._value

    def discard_value(self) -> None:
        self._discarded = True
        self._value = None


class ThreadBackend:
    """Standard-library backend for dependency tests and CPU orchestration.

    It executes Python actions, not CUDA emulation. Use the simulator to study
    device-lane timing; use TorchBackend to run actual tensor operations.
    """

    @property
    def supports_execution_bindings(self) -> bool:
        # A custom submit implementation may construct its own TaskContext.
        # Preserve the action-wrapper protocol unless it explicitly opts in.
        return (type(self).submit is ThreadBackend.submit and "submit" not in self.__dict__
                and type(self)._submit is ThreadBackend._submit and "_submit" not in self.__dict__)

    @property
    def supports_task_values(self) -> bool:
        # An unknown subclass may add effects outside the submit/admission
        # hooks checked below. It must explicitly declare this capability.
        return (type(self) is ThreadBackend and self.supports_execution_bindings
                and type(self)._submit_ready is ThreadBackend._submit_ready and "_submit_ready" not in self.__dict__
                and type(self).can_submit is ThreadBackend.can_submit and "can_submit" not in self.__dict__)

    def __init__(self, workers: int = 4, *, profile: bool = False) -> None:
        if isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0:
            raise ValueError("workers must be a positive integer")
        if not isinstance(profile, bool):
            raise ValueError("profile must be a boolean")
        self._execution_lease = _ExecutionLease()
        self._pool = self._execution_lease.worker_pool(workers, "tierweave-cpu")
        self._communication_pool = self._execution_lease.worker_pool(1, "tierweave-cpu-comm")
        self._pending: list[_FutureCompletion] = []
        self.profiler = RuntimeProfiler() if profile else None
        self._execution_bindings: Any = None
        self._graph_running = False

    def acquire_execution(self) -> None:
        self._execution_lease.acquire()
        try:
            if any(not completion.done() for completion in self._pending):
                raise RuntimeError("Cannot start a graph while prior backend work is unfinished")
            if self.profiler is not None:
                self.profiler.reset()
        except BaseException:
            self._execution_lease.release()
            raise

    def release_execution(self, *, failed: bool = False) -> None:
        self._execution_bindings = None
        self._graph_running = False
        if not failed:
            self._pending = [completion for completion in self._pending if not completion.done()]
        self._execution_lease.release(failed=failed)

    def retire_on_close(self, callback: Callable[[], None]) -> Callable[[], None]:
        return self._execution_lease.retire_on_close(callback)

    def begin_graph(self, graph: TaskGraph) -> None:
        self._execution_bindings = graph.execution_bindings
        self._graph_running = True

    def validate_graph(self, graph: TaskGraph) -> None:
        fused, coalesced, queues, _ = graph.execution_features()
        if coalesced:
            raise ValueError("ThreadBackend does not support coalesced NCCL communication")
        if fused:
            raise ValueError("ThreadBackend does not implement fused distributed protocols")
        if graph.communication_concurrency and queues:
            raise ValueError("ThreadBackend requires a serial communication plan")

    def can_submit(self, task: Task, dependencies: Sequence[Completion]) -> bool:
        if task.coalesced:
            raise ValueError("ThreadBackend does not support coalesced NCCL communication")
        if self._execution_lease.admission_closed:
            raise RuntimeError("Backend is closed")
        if task.fused is not None:
            raise ValueError("ThreadBackend does not implement fused distributed protocols")
        return all(dep.done() for dep in dependencies)

    def submit(self, task: Task, dependencies: Mapping[str, Completion]) -> Completion:
        with self._execution_lease.submission():
            return self._submit(task, dependencies)

    def _submit_ready(self, task: Task, dependencies: Mapping[str, Completion]) -> Completion:
        if (not self._graph_running or type(self).submit is not ThreadBackend.submit
                or "submit" in self.__dict__ or type(self)._submit is not ThreadBackend._submit
                or "_submit" in self.__dict__):
            return self.submit(task, dependencies)
        # An executor owns admission and checked these exact dependencies.
        with self._execution_lease.submission():
            return self._submit(task, dependencies, ready=True)

    def _submit(self, task: Task, dependencies: Mapping[str, Completion], *, ready: bool = False) -> Completion:
        if not ready and not self.can_submit(task, tuple(dependencies.values())):
            raise RuntimeError(f"Task {task.id!r} has unfinished dependencies")
        if not self._graph_running:
            self._pending = [completion for completion in self._pending if not completion.done()]
        context = TaskContext(
            task.id, {key: dep.value() for key, dep in dependencies.items()}, self,
            lane=task.lane, communication_order=task.communication_order,
            fused=task.fused,
            communication_queue=task.communication_queue,
            resources=task.resources,
            bindings=self._execution_bindings,
        )
        prepare_execution_context(task.action, context)

        def run(context: TaskContext) -> Any:
            result = None
            error: BaseException | None = None
            try:
                if self.profiler is None:
                    result = task.action(context)
                else:
                    with profile_task(self.profiler, task.id, task.lane.value):
                        result = task.action(context)
            except BaseException as exc:
                error = exc
            failure = context._finish_works()
            if failure is not None:
                self._execution_lease.retain_unconfirmed_worker(context, result, failure)
                if error is None:
                    error = failure
            if error is not None:
                raise error
            return result

        pool = self._communication_pool if task.lane is Lane.CPU_COMM else self._pool
        completion = _FutureCompletion(pool.submit(run_with_step_context, run, context))
        self._pending.append(completion)
        return completion

    def close(self) -> None:
        self._execution_lease.close(self._drain)

    def _drain(self) -> BaseException | None:
        first_error: BaseException | None = None
        for completion in self._pending:
            if completion._error is not None:
                # A prior done()/value()/wait() already delivered this failure
                # to the caller. Closing a drained worker must not report it
                # a second time after the caller intentionally handled it.
                continue
            try:
                completion.wait()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        self._pool.shutdown(wait=True, cancel_futures=False)
        self._communication_pool.shutdown(wait=True, cancel_futures=False)
        self._pending.clear()
        self._execution_lease.require_workers_drained(first_error)
        return first_error

    def __enter__(self) -> ThreadBackend:
        return self

    def __exit__(self, exc_type: Any, *_: Any) -> None:
        try:
            self.close()
        except BaseException:
            if exc_type is None:
                raise
