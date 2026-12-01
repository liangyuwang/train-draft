"""PyTorch implementation of the task backend.

CUDA dependencies are stream/event dependencies, not host synchronizations.
CPU tasks are dispatched only after their input events really complete. The
backend does not initialize distributed state, select ranks, or install torch.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from ...core.graph import Completion, Lane, Task, TaskContext, TaskGraph
from ..fused import FusedImplementation, _ExecutionLease
from ..profiling import RuntimeProfiler, profile_task


def _run_action(
    task: Task, context: TaskContext, implementation: FusedImplementation | None,
) -> tuple[Any, BaseException | None]:
    """Launch, join tracked work, and finalize even if an earlier phase fails.

    CUDA Work waits join the current stream; CPU waits complete before return.
    Preserve the originating exception while attempting every registered join.
    A finalizer may register additional work, which is joined before the event.
    """
    result = None
    error: BaseException | None = None
    try:
        result = task.action(context)
    except BaseException as exc:
        error = exc
    joined = 0

    def join_work() -> None:
        nonlocal joined, error
        while joined < len(context.works):
            work = context.works[joined]
            joined += 1
            try:
                work.wait()
            except BaseException as exc:
                if error is None:
                    error = exc

    join_work()
    if implementation is not None:
        try:
            implementation.finalize(context)
        except BaseException as exc:
            if error is None:
                error = exc
    join_work()
    return result, error


class _FutureCompletion:
    def __init__(self, future: Future[Any]) -> None:
        self._future: Future[Any] | None = future
        self._result: Any = None
        self._error: BaseException | None = None
        self._error_observed = False
        self._discarded = False

    def _settle(self, *, wait: bool = False) -> bool:
        if self._future is not None:
            if not wait and not self._future.done():
                return False
            try:
                result = self._future.result()
                if not self._discarded:
                    self._result = result
            except BaseException as exc:
                self._error = exc
            self._future = None
        if self._error is not None:
            self._error_observed = True
            raise self._error
        return True

    def done(self) -> bool:
        # Surface worker exceptions during polling, not just at shutdown.
        return self._settle()

    def value(self) -> Any:
        if not self._settle():
            raise RuntimeError("CPU task result is not ready")
        if self._discarded:
            raise RuntimeError("Task result has been discarded")
        return self._result

    def wait(self) -> Any:
        self._settle(wait=True)
        return self._result

    def discard_value(self) -> None:
        self._discarded = True
        self._result = None
        self._settle()


class _CudaCompletion:
    def __init__(
        self, event: Any, device: Any, result: Any, retained: list[Any],
        error: BaseException | None = None,
        timing: tuple[RuntimeProfiler, str, str, Any] | None = None,
    ) -> None:
        self.event = event
        self.device = device
        self._result = result
        self._retained = retained
        self._error = error
        self._error_observed = False
        self._discarded = False
        self._timing = timing

    def _record_timing(self) -> None:
        if self._timing is not None:
            profiler, task_id, lane, start = self._timing
            self._timing = None
            profiler.record_device(task_id, lane, start.elapsed_time(self.event) / 1000)

    def done(self) -> bool:
        if self._error is not None:
            self._error_observed = True
            raise self._error
        if not self.event.query():
            return False
        self._record_timing()
        self._retained.clear()
        return True

    def value(self) -> Any:
        if self._error is not None:
            self._error_observed = True
            raise self._error
        if self._discarded:
            raise RuntimeError("Task result has been discarded")
        return self._result

    def wait(self) -> Any:
        self.event.synchronize()
        self._record_timing()
        self._retained.clear()
        if self._error is not None:
            self._error_observed = True
            raise self._error
        return self._result

    def discard_value(self) -> None:
        self._discarded = True
        self._result = None


class TorchBackend:
    """One process, one CUDA device, and one stream per accelerator lane.

    CPU actions must perform CPU work only. GPU actions must enqueue work on
    their current stream, and register every asynchronous distributed Work via
    ``TaskContext.track_work``. Keep temporary transfer buffers in ``ctx.retain``.
    CPU tensors used for nonblocking transfers must be pinned and must not be
    mutated until the corresponding completion. The backend retains object
    references; it cannot prevent external writers from mutating tensor memory.

    ``device='cpu'`` provides an execution fallback for correctness tests. It
    does not simulate CUDA overlap. PyTorch is imported only on construction.
    """

    def __init__(
        self, device: str | Any = "cuda", *, cpu_workers: int = 2,
        fused_implementations: Sequence[FusedImplementation] = (),
        profile: bool = False,
    ) -> None:
        if not isinstance(profile, bool):
            raise ValueError("profile must be a boolean")
        if cpu_workers < 1:
            raise ValueError("cpu_workers must be positive")
        implementations: dict[str, FusedImplementation] = {}
        for implementation in tuple(fused_implementations):
            if not isinstance(implementation, FusedImplementation):
                raise TypeError("Fused registrations must be FusedImplementation values")
            if implementation.protocol in implementations:
                raise ValueError(f"Duplicate fused implementation protocol: {implementation.protocol}")
            implementations[implementation.protocol] = implementation
        self._fused_implementations = MappingProxyType(implementations)
        import torch

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Only CPU and CUDA devices are supported")
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable; use an existing CUDA-enabled environment")
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
        self._pool = ThreadPoolExecutor(max_workers=cpu_workers, thread_name_prefix="train-cpu")
        # A collective may wait for remote backward progress. It must never
        # occupy the workers needed to accumulate locally offloaded gradients.
        self._communication_pools = {
            domain: ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"train-{domain}-comm")
            for domain in ("cpu", "device")
        }
        self._streams: dict[Lane, Any] = {}
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                self._streams = {
                    lane: torch.cuda.Stream(device=self.device)
                    for lane in Lane if lane not in {Lane.CPU, Lane.CPU_COMM}
                }
        self._pending: list[Completion] = []
        self._last_cpu_communication: dict[str, Completion] = {}
        self._closed = False
        self._execution_lease = _ExecutionLease()
        self.profiler = RuntimeProfiler() if profile else None

    def acquire_execution(self) -> None:
        self._execution_lease.acquire()
        try:
            if any(not completion.done() for completion in self._pending):
                raise RuntimeError("Cannot start a graph while prior backend work is unfinished")
            if getattr(self, "profiler", None) is not None:
                self.profiler.reset()
        except BaseException:
            self._execution_lease.release()
            raise

    def release_execution(self, *, failed: bool = False) -> None:
        self._execution_lease.release(failed=failed)

    @property
    def fused_implementations(self) -> Mapping[str, FusedImplementation]:
        return self._fused_implementations

    def _implementation(self, task: Task) -> FusedImplementation | None:
        if task.fused is None:
            return None
        contract = task.fused
        implementation = self.fused_implementations.get(contract.protocol)
        if implementation is None:
            raise ValueError(f"Backend has no registered fused implementation for {contract.protocol!r}")
        if task.lane not in implementation.lanes:
            raise ValueError(f"Fused implementation {contract.protocol!r} does not support lane {task.lane.value}")
        if contract.ordering == "launch":
            if self.device.type != "cuda":
                raise ValueError("Launch-ordered fused operations require synchronous CUDA host submission")
            if implementation.launch_domain != contract.launch_domain:
                raise ValueError("Fused launch domain is not supported by the registered implementation")
        return implementation

    def validate_graph(self, graph: TaskGraph) -> None:
        """Reject unsupported protocols for the entire graph before any action."""
        if self._closed:
            raise RuntimeError("Backend is closed")
        for task in graph.tasks.values():
            self._implementation(task)

    def stream(self, lane: Lane) -> Any:
        """Expose a lane stream for integration; CPU lanes have no CUDA stream."""
        if self.device.type != "cuda" or lane in {Lane.CPU, Lane.CPU_COMM}:
            raise ValueError(f"No CUDA stream for {lane.value}")
        return self._streams[lane]

    def can_submit(self, task: Task, dependencies: Sequence[Completion]) -> bool:
        if self._closed:
            raise RuntimeError("Backend is closed")
        self._implementation(task)
        host_consumer = task.lane in {Lane.CPU, Lane.CPU_COMM} or self.device.type == "cpu"
        previous = self._last_cpu_communication.get(task.communication_domain)
        if (host_consumer and task.communication_order is not None
                and previous is not None and not previous.done()):
            # CPU collectives run on workers; submission order alone would not
            # prevent another worker from entering the next collective first.
            return False
        for dependency in dependencies:
            if isinstance(dependency, _CudaCompletion):
                if dependency._error is not None:
                    dependency._error_observed = True
                    raise dependency._error
                if host_consumer and not dependency.done():
                    return False
            elif not dependency.done():
                return False
        return True

    def _prune(self) -> None:
        self._pending = [completion for completion in self._pending if not completion.done()]

    def submit(self, task: Task, dependencies: Mapping[str, Completion]) -> Completion:
        with self._execution_lease.submission():
            return self._submit(task, dependencies)

    def _submit(self, task: Task, dependencies: Mapping[str, Completion]) -> Completion:
        if task.lane in {Lane.COMM, Lane.CPU_COMM} and task.communication_order is None:
            raise ValueError("Communication tasks require an explicit communication_order")
        if not self.can_submit(task, tuple(dependencies.values())):
            raise RuntimeError(f"Task {task.id!r} has unavailable CPU dependencies")
        implementation = self._implementation(task)
        self._prune()
        values = {name: completion.value() for name, completion in dependencies.items()}
        context = TaskContext(
            task.id, values, self, lane=task.lane,
            communication_order=task.communication_order,
            fused=task.fused,
        )
        if task.lane in {Lane.CPU, Lane.CPU_COMM} or self.device.type == "cpu":
            def run() -> Any:
                with profile_task(getattr(self, "profiler", None), task.id, task.lane.value):
                    result, error = _run_action(task, context, implementation)
                if error is not None:
                    raise error
                return result

            pool = (self._communication_pools[task.communication_domain]
                    if task.communication_order is not None else self._pool)
            completion: Completion = _FutureCompletion(pool.submit(run))
            self._pending.append(completion)
            if task.communication_order is not None:
                self._last_cpu_communication[task.communication_domain] = completion
            return completion

        torch = self.torch
        stream = self._streams[task.lane]
        retained: list[Any] = [values, *dependencies.values(), context]
        result = None
        error: BaseException | None = None
        profiler = getattr(self, "profiler", None)
        timing = None
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            for dependency in dependencies.values():
                if isinstance(dependency, _CudaCompletion):
                    stream.wait_event(dependency.event)
            # Start after dependency waits. These are lane intervals, not a
            # fabricated GPU timeline aligned to host submission timestamps.
            if profiler is not None and task.lane in {Lane.H2D, Lane.D2H}:
                start = torch.cuda.Event(enable_timing=True)
                start.record(stream)
                timing = (profiler, task.id, task.lane.value, start)
            # Finalization joins internal streams and remote completion before
            # the event that controls consumers, leases, and resource release.
            with profile_task(profiler, task.id, task.lane.value):
                result, error = _run_action(task, context, implementation)
            event = torch.cuda.Event(enable_timing=True) if timing is not None else torch.cuda.Event()
            event.record(stream)
        # Pinned CPU output storage also needs protection until a D2H copy ends.
        retained.append(result)
        completion = _CudaCompletion(event, self.device, result, retained, error, timing)
        self._pending.append(completion)
        if error is not None:
            # Keep pending references alive for close(), even after an action
            # raised after enqueueing part of its GPU work.
            completion._error_observed = True
            raise error
        return completion

    def close(self) -> None:
        """Drain this backend's work before releasing buffers and worker threads."""
        if self._closed:
            return
        self._execution_lease.close()
        self._closed = True
        first_error: BaseException | None = None
        for completion in self._pending:
            observed = getattr(completion, "_error_observed", False)
            try:
                completion.wait()
            except BaseException as exc:
                if not observed and first_error is None:
                    first_error = exc
        self._pool.shutdown(wait=True, cancel_futures=False)
        for pool in self._communication_pools.values():
            pool.shutdown(wait=True, cancel_futures=False)
        self._pending.clear()
        if first_error is not None:
            raise first_error

    def __enter__(self) -> TorchBackend:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        try:
            self.close()
        except BaseException:
            if exc_type is None:
                raise
