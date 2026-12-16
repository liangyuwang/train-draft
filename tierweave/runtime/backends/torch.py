"""PyTorch implementation of the task backend.

CUDA dependencies are stream/event dependencies, not host synchronizations.
CPU tasks are dispatched only after their input events really complete. The
backend does not initialize distributed state, select ranks, or install torch.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from concurrent.futures import Future
from threading import get_ident
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from ...core.graph import Completion, Lane, Task, TaskContext, TaskGraph
from ...core.execution_bindings import prepare_execution_context
from ...core.step_context import run_with_step_context
from ...communication.backends.nccl import communication_validation
from ..fused import FusedImplementation, _ExecutionLease
from ..completion import _ValueCompletion
from ..profiling import RuntimeProfiler, profile_task
from ..communication_policy import CommunicationCapability, claim_device, release_device
from .device import prepare_device_operations
from .placement import resolve_device


def _validate_communication_order(task: Task) -> None:
    if task.lane in (Lane.COMM, Lane.CPU_COMM) and task.communication_order is None:
        raise ValueError("Communication tasks require an explicit communication_order")


def _run_action(
    task: Task, context: TaskContext, implementation: FusedImplementation | None,
) -> tuple[Any, BaseException | None]:
    """Bind execution controls on this thread through all launch cleanup."""
    prepare_execution_context(task.action, context)
    return run_with_step_context(lambda bound: _run_bound_action(task, bound, implementation), context)


def _run_bound_action(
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
    failure = context._finish_works()
    if error is None:
        error = failure
    if implementation is not None:
        try:
            implementation.finalize(context)
        except BaseException as exc:
            # The finalizer owns joins from private streams and remote peers.
            # A local event cannot substitute for a failed join.
            context.record_completion_failure(exc)
        failure = context._finish_works()
        if error is None:
            error = failure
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
        *, stream: Any = None, completion_error: BaseException | None = None,
    ) -> None:
        self.event = event
        self.device = device
        # Keep the native stream alive as long as consumers can use this event.
        # Torch stream equality/hash include both device and native handle.
        self._stream = stream
        self._result = result
        self._retained = retained
        self._completion_error = completion_error
        self._error = error if error is not None else completion_error
        self._error_observed = False
        self._discarded = False
        self._timing = timing
        self._completed = False

    def _record_timing(self) -> None:
        if self._timing is not None:
            profiler, task_id, lane, start = self._timing
            self._timing = None
            profiler.record_device(task_id, lane, start.elapsed_time(self.event) / 1000)

    def done(self) -> bool:
        if self._error is not None:
            self._error_observed = True
            raise self._error
        if self._completed:
            return True
        if not self.event.query():
            return False
        self._record_timing()
        self._retained.clear()
        self._completed = True
        return True

    def value(self) -> Any:
        if self._error is not None:
            self._error_observed = True
            raise self._error
        if self._discarded:
            raise RuntimeError("Task result has been discarded")
        return self._result

    def wait(self) -> Any:
        if not self._completed:
            # A failed record has no usable event. Its submission retains
            # this precise native stream until close confirms completion.
            fence = self.event if self.event is not None else self._stream
            fence.synchronize()
            if self._completion_error is not None:
                raise self._completion_error
            self._record_timing()
            self._retained.clear()
            self._completed = True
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

    @property
    def supports_execution_bindings(self) -> bool:
        return (type(self).submit is TorchBackend.submit and "submit" not in self.__dict__
                and type(self)._submit is TorchBackend._submit and "_submit" not in self.__dict__)

    @property
    def supports_task_values(self) -> bool:
        # Subclasses must explicitly accept omission of the entire native
        # submission, including any additional hooks/finalizers they install.
        return (type(self) is TorchBackend
                and getattr(self, "_task_values_enabled", False) and self.supports_execution_bindings
                and type(self)._submit_ready is TorchBackend._submit_ready and "_submit_ready" not in self.__dict__
                and type(self).can_submit is TorchBackend.can_submit and "can_submit" not in self.__dict__)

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
        self.device = resolve_device(torch, device, execution=True)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Only CPU and CUDA devices are supported")
        self.device_operations = prepare_device_operations(self.device, torch_module=torch)
        self._execution_lease = _ExecutionLease()
        self._pool = self._execution_lease.worker_pool(cpu_workers, "tierweave-cpu")
        # A collective may wait for remote progress. It must never occupy
        # the workers needed by local producers and transfer consumers.
        self._communication_pools = {
            domain: self._execution_lease.worker_pool(1, f"tierweave-{domain}-comm")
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
        self.profiler = RuntimeProfiler() if profile else None
        self._communication_groups: Any = None
        self._communication_enabled = False
        self._communication_handles: dict[str, Any] = {}
        self._communication_streams: dict[str, Any] = {}
        self._graph_communication_concurrency = False
        self._claimed_device: int | None = None
        self._execution_owner: int | None = None
        self._execution_bindings: Any = None
        self._validated_implementation_signature: Any = None
        self._validated_implementation_registry: Any = None
        self._validated_implementation_device: Any = None

    def acquire_execution(self) -> None:
        self._execution_lease.acquire()
        previous_claim = getattr(self, "_claimed_device", None)
        try:
            self._claim_device()
            if any(not completion.done() for completion in self._pending):
                raise RuntimeError("Cannot start a graph while prior backend work is unfinished")
            if getattr(self, "profiler", None) is not None:
                self.profiler.reset()
            self._execution_owner = get_ident()
        except BaseException:
            if previous_claim is None:
                self._release_device()
            self._execution_lease.release()
            raise

    def _claim_device(self) -> None:
        index = getattr(self.device, "index", None)
        if (self.device.type == "cuda" and type(index) is int
                and getattr(self, "_claimed_device", None) != index):
            claim_device(index, self)
            self._claimed_device = index

    def release_execution(self, *, failed: bool = False) -> None:
        if getattr(self, "_execution_owner", None) != get_ident():
            raise RuntimeError("Only the execution owner may release the backend")
        # Failed asynchronous work may still be using the device. Keep its
        # submission ownership until close() drains all recorded completions.
        self._graph_communication_concurrency = False
        self._execution_bindings = None
        self._execution_owner = None
        if not failed:
            self._prune()
            self._release_device()
        self._execution_lease.release(failed=failed)

    def _release_device(self) -> None:
        index = getattr(self, "_claimed_device", None)
        if index is not None:
            release_device(index, self)
            self._claimed_device = None

    def retire_on_close(self, callback: Callable[[], None]) -> Callable[[], None]:
        return self._execution_lease.retire_on_close(callback)

    def communication_capability(self, groups: Any) -> CommunicationCapability:
        if self.device.type != "cuda":
            return CommunicationCapability(False, "CPU execution uses serial communication")
        get_capability = getattr(groups, "communication_capability", None)
        if not callable(get_capability):
            return CommunicationCapability(False, "Process groups provide no initialization evidence")
        result = get_capability()
        if not isinstance(result, CommunicationCapability):
            return CommunicationCapability(False, "Process groups returned an invalid capability")
        return result

    def configure_communication(self, groups: Any, *, concurrent: bool) -> None:
        """Bind the all-rank negotiated choice before certifying/executing graphs."""
        if type(concurrent) is not bool:
            raise TypeError("Communication concurrency must be a bool")
        if (self._execution_lease.admission_closed or getattr(self, "_execution_owner", None) is not None
                or any(not completion.done() for completion in self._pending)):
            raise RuntimeError("Configure communication only at a drained backend boundary")
        capability = self.communication_capability(groups)
        if concurrent and not capability.supported:
            raise ValueError(f"Concurrent communication is unsupported: {capability.reason}")
        old = getattr(self, "_communication_groups", None)
        if old is not None and (old is not groups or self._communication_enabled != concurrent):
            raise ValueError("Rebuild the backend to change its negotiated communication mode")
        handles = {name: handle for name, handle in getattr(groups, "handles", {}).items()
                   if groups.rank in groups.specs[name].ranks}
        if old is not None and (self._communication_handles.keys() != handles.keys()
                or any(self._communication_handles.get(name) is not handle for name, handle in handles.items())):
            raise ValueError("Bound communication routes changed")
        self._communication_groups = groups
        self._communication_enabled = concurrent
        self._communication_handles = handles
        if not hasattr(self, "_communication_streams"):
            self._communication_streams = {}

    def validate_communication_queue(self, queue: str, groups: Any) -> None:
        if not getattr(self, "_communication_enabled", False):
            return
        if (groups is not getattr(self, "_communication_groups", None)
                or queue not in self._communication_handles
                or groups.handles.get(queue) is not self._communication_handles[queue]):
            raise ValueError("Communication action differs from its bound process-group route")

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
        if self._execution_lease.admission_closed:
            raise RuntimeError("Backend is closed")
        signature = graph.execution_signature()
        registry = self.fused_implementations
        if (signature is not getattr(self, "_validated_implementation_signature", None)
                or registry is not getattr(self, "_validated_implementation_registry", None)
                or self.device != getattr(self, "_validated_implementation_device", None)):
            for task in graph.execution_tasks.values():
                _validate_communication_order(task)
                self._implementation(task)
            self._validated_implementation_signature = signature
            self._validated_implementation_registry = registry
            self._validated_implementation_device = self.device
        _, coalesced, queues, _ = graph.execution_features()
        concurrent = bool(queues and graph.communication_concurrency)
        if coalesced and concurrent:
            # Execution admission is independent of the earlier rank preflight.
            preflight = getattr(self, "_execution_owner", None) != get_ident()
            with communication_validation(reuse=preflight):
                self._validate_communication_routes(coalesced, concurrent, queues)
        elif coalesced or concurrent:
            self._validate_communication_routes(coalesced, concurrent, queues)

    def _validate_communication_routes(self, coalesced: bool, concurrent: bool, queues: frozenset[str]) -> None:
        groups = getattr(self, "_communication_groups", None)
        if coalesced:
            from .coalescing import probe_coalescing_capability

            if groups is None:
                raise ValueError("Coalesced communication requires bound process-group routes")
            capability = probe_coalescing_capability(groups, self.device)
            if not capability.supported:
                raise ValueError(f"Coalesced communication is unsupported: {capability.reason}")
            if queues - self._communication_handles.keys() or any(
                groups.handles.get(queue) is not self._communication_handles[queue] for queue in queues
            ):
                raise ValueError("Coalesced communication routes changed")
        if concurrent:
            if not getattr(self, "_communication_enabled", False) or groups is None:
                raise ValueError("Concurrent communication requires a negotiated backend configuration")
            capability = self.communication_capability(groups)
            if not capability.supported:
                raise ValueError(f"Communication capability changed: {capability.reason}")
            if queues - self._communication_handles.keys():
                raise ValueError("Graph communication queues are outside the bound process groups")
            for queue in queues:
                if groups.handles.get(queue) is not self._communication_handles[queue]:
                    raise ValueError("Bound communication routes changed")

    def begin_graph(self, graph: TaskGraph) -> None:
        """Activate routing only for the executor owning this backend.

        ``validate_graph`` is also used by cross-rank preflight, potentially
        from a different caller. It must never mutate an active graph's mode.
        """
        if getattr(self, "_execution_owner", None) != get_ident():
            raise RuntimeError("Only the execution owner may activate graph routing")
        self._execution_bindings = graph.execution_bindings
        # Device graphs need explicit lane FIFO dependencies before omitting
        # a node that would otherwise insert waits into a physical stream.
        self._task_values_enabled = self.device.type == "cpu" or graph.scheduling is not None
        _, _, queues, _ = graph.execution_features()
        concurrent = bool(queues and graph.communication_concurrency)
        if concurrent:
            if queues is not getattr(self, "_prepared_queue_set", None):
                self._prepared_queue_order = tuple(sorted(queues))
                self._prepared_queue_set = queues
            with self.torch.cuda.device(self.device):
                for queue in self._prepared_queue_order:
                    if queue not in self._communication_streams:
                        self._communication_streams[queue] = self.torch.cuda.Stream(device=self.device)
                    # Integrations may seed a new input/initialization fence
                    # before each graph, including on reused queue streams.
                    # Capture it at this drained boundary, before submissions.
                    self._communication_streams[queue].wait_stream(self._streams[Lane.COMM])
        self._graph_communication_concurrency = concurrent

    def stream(self, lane: Lane) -> Any:
        """Expose a lane stream for integration; CPU lanes have no CUDA stream."""
        if self.device.type != "cuda" or lane in {Lane.CPU, Lane.CPU_COMM}:
            raise ValueError(f"No CUDA stream for {lane.value}")
        return self._streams[lane]

    def can_submit(self, task: Task, dependencies: Sequence[Completion]) -> bool:
        if self._execution_lease.admission_closed:
            raise RuntimeError("Backend is closed")
        if getattr(self, "_execution_owner", None) != get_ident():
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
            elif type(dependency) is _ValueCompletion and not host_consumer:
                # Its native prerequisites are already flat; forwarding a
                # device result must not turn event waits into host polling.
                if not self.can_submit(task, dependency.dependencies):
                    return False
            elif not dependency.done():
                return False
        return True

    def _poll_completed(self, pending: Iterable[tuple[str, Completion]]) -> Iterator[str]:
        """Poll a submission-ordered snapshot without waiting on the host.

        A stream cannot pass an earlier unfinished event. Skip its later native
        queries for this sweep only; independent streams and CPU work progress.
        Unknown completions retain their own done() semantics. Each completed
        event still retires its own resources and timing through done().
        """
        ordered = (type(self).submit is TorchBackend.submit and "submit" not in self.__dict__
                   and type(self)._submit is TorchBackend._submit and "_submit" not in self.__dict__
                   and type(self)._submit_ready is TorchBackend._submit_ready
                   and "_submit_ready" not in self.__dict__)
        blocked = set()
        for key, completion in pending:
            native = ordered and type(completion) is _CudaCompletion and completion._stream is not None
            if (native and completion._error is None and not completion._completed
                    and completion._stream in blocked):
                continue
            if completion.done():
                yield key
            elif native:
                blocked.add(completion._stream)

    def _prune(self) -> None:
        self._pending = [completion for completion in self._pending if not completion.done()]

    def submit(self, task: Task, dependencies: Mapping[str, Completion]) -> Completion:
        with self._execution_lease.submission():
            # Low-level submissions outside a graph obey the same process-local
            # device ownership. Retain the claim until a drained graph boundary
            # or close, since this call may return while CUDA still uses the device.
            self._claim_device()
            return self._submit(task, dependencies)

    def _submit_ready(self, task: Task, dependencies: Mapping[str, Completion]) -> Completion:
        """Executor-only path after admission, under its existing ownership lease."""
        if (getattr(self, "_execution_owner", None) != get_ident()
                or type(self).submit is not TorchBackend.submit or "submit" in self.__dict__
                or type(self)._submit is not TorchBackend._submit or "_submit" in self.__dict__):
            return self.submit(task, dependencies)
        if self._execution_lease.admission_closed:
            raise RuntimeError("Backend is closed")
        return self._submit(task, dependencies, ready=True)

    def _submit(self, task: Task, dependencies: Mapping[str, Completion], *, ready: bool = False) -> Completion:
        _validate_communication_order(task)
        if not ready and not self.can_submit(task, tuple(dependencies.values())):
            raise RuntimeError(f"Task {task.id!r} has unavailable CPU dependencies")
        implementation = self._implementation(task)
        if getattr(self, "_execution_owner", None) is None:
            self._prune()
        values = {name: completion.value() for name, completion in dependencies.items()}
        context = TaskContext(
            task.id, values, self, lane=task.lane,
            communication_order=task.communication_order,
            fused=task.fused,
            communication_queue=task.communication_queue,
            coalesced=task.coalesced,
            resources=task.resources,
            bindings=getattr(self, "_execution_bindings", None),
        )
        if task.lane in {Lane.CPU, Lane.CPU_COMM} or self.device.type == "cpu":
            def run() -> Any:
                profiler = getattr(self, "profiler", None)
                if profiler is None:
                    result, error = _run_action(task, context, implementation)
                else:
                    with profile_task(profiler, task.id, task.lane.value):
                        result, error = _run_action(task, context, implementation)
                if context._completion_error is not None:
                    self._execution_lease.retain_unconfirmed_worker(context, result, context._completion_error)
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
        stream = (self._communication_streams[task.communication_queue]
                  if task.communication_queue is not None
                  and getattr(self, "_graph_communication_concurrency", False)
                  else self._streams[task.lane])
        retained: list[Any] = [values, *dependencies.values(), context]
        result = None
        error: BaseException | None = None
        profiler = getattr(self, "profiler", None)
        timing = None
        launch_started = False
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(stream):
                for dependency in dependencies.values():
                    if type(dependency) is _ValueCompletion:
                        for parent in dependency.dependencies:
                            if isinstance(parent, _CudaCompletion) and (
                                    type(parent) is not _CudaCompletion or parent._stream is None
                                    or parent._stream != stream):
                                stream.wait_event(parent.event)
                    elif isinstance(dependency, _CudaCompletion):
                        if (type(dependency) is not _CudaCompletion or dependency._stream is None
                                or dependency._stream != stream):
                            stream.wait_event(dependency.event)
                # Start after dependency waits. These are lane intervals, not a
                # fabricated GPU timeline aligned to host submission timestamps.
                if profiler is not None and task.lane in {Lane.H2D, Lane.D2H}:
                    start = torch.cuda.Event(enable_timing=True)
                    start.record(stream)
                    timing = (profiler, task.id, task.lane.value, start)
                event = torch.cuda.Event(enable_timing=True) if timing is not None else torch.cuda.Event()
                launch_started = True
                try:
                    # Finalization joins internal streams and remote completion before
                    # the event that controls consumers, leases, and resource release.
                    if profiler is None:
                        result, error = _run_action(task, context, implementation)
                    else:
                        with profile_task(profiler, task.id, task.lane.value):
                            result, error = _run_action(task, context, implementation)
                    event.record(stream)
                except BaseException as exc:
                    # The action may already have enqueued DMA. Keep its normal
                    # completion and references for close, which drains the lane.
                    event = timing = None
                    if error is None:
                        error = exc
        except BaseException as exc:
            # Restoring the previous stream or device can fail after launch.
            # Still register the fence and retain storage until close drains it.
            if not launch_started:
                raise
            if error is None:
                error = exc
        # Pinned CPU output storage also needs protection until a D2H copy ends.
        retained.append(result)
        completion = _CudaCompletion(event, self.device, result, retained, error, timing, stream=stream,
                                     completion_error=context._completion_error)
        self._pending.append(completion)
        if error is not None:
            # Keep pending references alive for close(), even after an action
            # raised after enqueueing part of its GPU work.
            completion._error_observed = True
            raise error
        return completion

    def close(self) -> None:
        """Drain this backend's work before releasing buffers and worker threads."""
        self._execution_lease.close(self._drain)

    def _drain(self) -> BaseException | None:
        first_error: BaseException | None = None
        drain_error: BaseException | None = None
        unfinished: list[Completion] = []
        for completion in self._pending:
            observed = getattr(completion, "_error_observed", False)
            try:
                completion.wait()
            except BaseException as exc:
                if isinstance(completion, _CudaCompletion) and not completion._completed:
                    # An observed action error does not certify later native
                    # event completion. Keep its storage and device claim alive.
                    unfinished.append(completion)
                    if drain_error is None:
                        drain_error = exc
                elif not observed and first_error is None:
                    first_error = exc
        self._pool.shutdown(wait=True, cancel_futures=False)
        for pool in self._communication_pools.values():
            pool.shutdown(wait=True, cancel_futures=False)
        self._pending = unfinished
        if drain_error is not None:
            raise drain_error
        self._execution_lease.require_workers_drained(first_error)
        self._release_device()
        return first_error

    def __enter__(self) -> TorchBackend:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        try:
            self.close()
        except BaseException:
            if exc_type is None:
                raise
