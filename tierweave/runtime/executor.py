"""Event-driven DAG execution with bounded in-flight resource reservations."""
from __future__ import annotations

import json
import math
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from ..core.graph import Backend, Completion, Lane, Task, TaskContext, TaskGraph
from .fused import _ExecutionLease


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

    def write_trace(self, path: str | Path) -> None:
        """Write host-observed submission/completion spans, not GPU kernel timings."""
        events = [{
            "name": span.task_id, "cat": "host_observed", "ph": "X",
            "pid": 0, "tid": span.lane, "ts": span.submitted * 1e6,
            "dur": (span.completed - span.submitted) * 1e6,
        } for span in self.spans]
        Path(path).write_text(json.dumps({"traceEvents": events}, indent=2))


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
        max_in_flight: int = 64, poll_seconds: float = 0.0005,
    ) -> None:
        if (isinstance(max_in_flight, bool) or not isinstance(max_in_flight, int) or
                max_in_flight <= 0 or isinstance(poll_seconds, bool) or
                not isinstance(poll_seconds, (int, float)) or
                not math.isfinite(poll_seconds) or poll_seconds < 0):
            raise ValueError("Invalid executor bounds")
        self.backend = backend
        configured = dict(capacities or {})
        for name, value in configured.items():
            if (not isinstance(name, str) or not name or isinstance(value, bool) or
                    not isinstance(value, int) or value <= 0):
                raise ValueError("Resource capacities require nonempty names and positive integers")
        self.capacities = MappingProxyType(configured)
        self.max_in_flight = max_in_flight
        self.poll_seconds = poll_seconds
        self._run_lock = threading.Lock()

    def run(self, graph: TaskGraph, *, outputs: Sequence[str] = ()) -> ExecutionResult:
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
            graph = graph.copy()
            graph.validate()
            fused = any(task.fused is not None for task in graph.tasks.values())
            if fused and graph.fused_certificate != graph.execution_signature():
                raise ValueError("Fused execution requires certification of the current graph")
            if graph.scheduling is not None and (
                dict(graph.scheduling.capacities) != dict(self.capacities)
                or graph.scheduling.max_in_flight != self.max_in_flight
            ):
                raise ValueError("Executor capacities/max_in_flight differ from the certified scheduling policy")
            validate_backend = getattr(self.backend, "validate_graph", None)
            if fused and not callable(validate_backend):
                raise ValueError("Backend must explicitly validate fused operation support")
            if fused and not has_lease:
                raise ValueError("Fused execution requires backend execution ownership hooks")
            if callable(validate_backend):
                validate_backend(graph)
            wanted = set(outputs)
            if wanted - graph.tasks.keys():
                raise ValueError(f"Unknown output tasks: {sorted(wanted - graph.tasks.keys())}")
            for task in graph.tasks.values():
                for resource, amount in task.resources.items():
                    if resource not in self.capacities:
                        raise ValueError(f"No capacity configured for {resource!r}")
                    if amount > self.capacities[resource]:
                        raise ValueError(f"Task {task.id!r} exceeds capacity of {resource!r}")
            execution_started = True
            return self._run(graph, wanted)
        except BaseException:
            failed = True
            raise
        finally:
            try:
                if acquired_backend:
                    try:
                        release_backend(failed=failed and execution_started)
                    except BaseException:
                        # Ownership cleanup must not replace the training error.
                        if not failed:
                            raise
            finally:
                self._run_lock.release()

    def _run(self, graph: TaskGraph, wanted: set[str]) -> ExecutionResult:
        scores = graph.critical_paths()
        communication = graph.communication_sequences()
        dependencies = graph.effective_dependencies()
        launch_dependencies = graph.launch_dependencies()
        consumers = {key: 0 for key in graph.tasks}
        for deps in dependencies.values():
            for dep in deps:
                consumers[dep] += 1
        pending = set(graph.tasks)
        handles: dict[str, Completion] = {}
        active: set[str] = set()
        used = {name: 0 for name in self.capacities}
        start_times: dict[str, float] = {}
        spans: list[TraceSpan] = []
        next_communication = {domain: 0 for domain in communication}
        started = time.monotonic()

        def discard(key: str) -> None:
            if consumers[key] == 0 and key not in wanted:
                method = getattr(handles[key], "discard_value", None)
                if method is not None:
                    method()

        try:
            while pending or active:
                progress = False
                for key in sorted(active):
                    if handles[key].done():
                        # done() must surface exceptions, value() is also checked
                        # by the backend before dependency consumers launch.
                        active.remove(key)
                        for name, amount in graph.tasks[key].resources.items():
                            used[name] -= amount
                        spans.append(TraceSpan(key, graph.tasks[key].lane.value,
                                               start_times[key], time.monotonic() - started))
                        discard(key)
                        progress = True
                candidates = sorted(pending, key=lambda key: (
                    -graph.tasks[key].priority, -scores[key], key,
                ))
                cpu_communication_active = any(graph.tasks[key].lane is Lane.CPU_COMM for key in active)
                ordinary_active = len(active) - int(cpu_communication_active)
                for key in candidates:
                    task = graph.tasks[key]
                    if task.lane is Lane.CPU_COMM:
                        if cpu_communication_active:
                            continue
                    elif ordinary_active >= self.max_in_flight:
                        continue
                    if any(dep not in handles for dep in dependencies[key]):
                        continue
                    # A launch edge orders host submission only. It is not a
                    # tensor input, a completion wait, or a lifetime consumer.
                    if any(dep not in handles for dep in launch_dependencies[key]):
                        continue
                    if task.communication_order is not None:
                        domain = task.communication_domain
                        if communication[domain][next_communication[domain]] != key:
                            continue
                    if any(used[name] + amount > self.capacities[name]
                           for name, amount in task.resources.items()):
                        continue
                    dep_handles = {dep: handles[dep] for dep in dependencies[key]}
                    if not self.backend.can_submit(task, tuple(dep_handles.values())):
                        continue
                    submitted = time.monotonic() - started
                    handle = self.backend.submit(task, dep_handles)
                    handles[key] = handle
                    start_times[key] = submitted
                    pending.remove(key)
                    active.add(key)
                    if task.lane is Lane.CPU_COMM:
                        cpu_communication_active = True
                    else:
                        ordinary_active += 1
                    for name, amount in task.resources.items():
                        used[name] += amount
                    if task.communication_order is not None:
                        next_communication[task.communication_domain] += 1
                    for dep in dependencies[key]:
                        consumers[dep] -= 1
                        discard(dep)
                    progress = True
                if not progress:
                    if not active:
                        raise RuntimeError(f"Scheduler stalled with pending tasks: {sorted(pending)}")
                    time.sleep(self.poll_seconds)
        except BaseException:
            # Let the owner close/drain the backend. Do not mask the originating
            # failure with a second cleanup exception or silently run new work.
            raise
        values = {key: handles[key].value() for key in wanted}
        return ExecutionResult(values, tuple(spans), time.monotonic() - started)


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

    def __init__(self, workers: int = 4) -> None:
        if isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0:
            raise ValueError("workers must be a positive integer")
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="train-cpu")
        self._communication_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="train-cpu-comm")
        self._pending: list[_FutureCompletion] = []
        self._closed = False
        self._execution_lease = _ExecutionLease()

    def acquire_execution(self) -> None:
        self._execution_lease.acquire()
        try:
            if any(not completion.done() for completion in self._pending):
                raise RuntimeError("Cannot start a graph while prior backend work is unfinished")
        except BaseException:
            self._execution_lease.release()
            raise

    def release_execution(self, *, failed: bool = False) -> None:
        self._execution_lease.release(failed=failed)

    def validate_graph(self, graph: TaskGraph) -> None:
        if any(task.fused is not None for task in graph.tasks.values()):
            raise ValueError("ThreadBackend does not implement fused distributed protocols")

    def can_submit(self, task: Task, dependencies: Sequence[Completion]) -> bool:
        if self._closed:
            raise RuntimeError("Backend is closed")
        if task.fused is not None:
            raise ValueError("ThreadBackend does not implement fused distributed protocols")
        return all(dep.done() for dep in dependencies)

    def submit(self, task: Task, dependencies: Mapping[str, Completion]) -> Completion:
        with self._execution_lease.submission():
            return self._submit(task, dependencies)

    def _submit(self, task: Task, dependencies: Mapping[str, Completion]) -> Completion:
        if not self.can_submit(task, tuple(dependencies.values())):
            raise RuntimeError(f"Task {task.id!r} has unfinished dependencies")
        self._pending = [completion for completion in self._pending if not completion.done()]
        context = TaskContext(
            task.id, {key: dep.value() for key, dep in dependencies.items()}, self,
            lane=task.lane, communication_order=task.communication_order,
            fused=task.fused,
        )

        def run() -> Any:
            result = task.action(context)
            for work in context.works:
                work.wait()
            return result

        pool = self._communication_pool if task.lane is Lane.CPU_COMM else self._pool
        completion = _FutureCompletion(pool.submit(run))
        self._pending.append(completion)
        return completion

    def close(self) -> None:
        if self._closed:
            return
        self._execution_lease.close()
        self._closed = True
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
        if first_error is not None:
            raise first_error

    def __enter__(self) -> ThreadBackend:
        return self

    def __exit__(self, exc_type: Any, *_: Any) -> None:
        try:
            self.close()
        except BaseException:
            if exc_type is None:
                raise
