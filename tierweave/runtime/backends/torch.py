"""PyTorch implementation of the task backend.

CUDA dependencies are stream/event dependencies, not host synchronizations.
CPU tasks are dispatched only after their input events really complete. The
backend does not initialize distributed state, select ranks, or install torch.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Mapping, Sequence

from ...core.graph import Completion, Lane, Task, TaskContext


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
    ) -> None:
        self.event = event
        self.device = device
        self._result = result
        self._retained = retained
        self._error = error
        self._error_observed = False
        self._discarded = False

    def done(self) -> bool:
        if self._error is not None:
            self._error_observed = True
            raise self._error
        if not self.event.query():
            return False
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

    def __init__(self, device: str | Any = "cuda", *, cpu_workers: int = 2) -> None:
        if cpu_workers < 1:
            raise ValueError("cpu_workers must be positive")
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
        self._streams: dict[Lane, Any] = {}
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                self._streams = {
                    lane: torch.cuda.Stream(device=self.device)
                    for lane in Lane if lane is not Lane.CPU
                }
        self._pending: list[Completion] = []
        self._last_cpu_communication: Completion | None = None
        self._closed = False

    def stream(self, lane: Lane) -> Any:
        """Expose a lane stream for integration; CPU lanes have no CUDA stream."""
        if self.device.type != "cuda" or lane is Lane.CPU:
            raise ValueError(f"No CUDA stream for {lane.value}")
        return self._streams[lane]

    def can_submit(self, task: Task, dependencies: Sequence[Completion]) -> bool:
        if self._closed:
            raise RuntimeError("Backend is closed")
        if (self.device.type == "cpu" and task.lane is Lane.COMM
                and self._last_cpu_communication is not None
                and not self._last_cpu_communication.done()):
            # CPU collectives run on workers; submission order alone would not
            # prevent another worker from entering the next collective first.
            return False
        host_consumer = task.lane is Lane.CPU or self.device.type == "cpu"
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
        if task.lane is Lane.COMM and task.communication_order is None:
            raise ValueError("COMM tasks require an explicit communication_order")
        if not self.can_submit(task, tuple(dependencies.values())):
            raise RuntimeError(f"Task {task.id!r} has unavailable CPU dependencies")
        self._prune()
        values = {name: completion.value() for name, completion in dependencies.items()}
        context = TaskContext(
            task.id, values, self, lane=task.lane,
            communication_order=task.communication_order,
        )
        if task.lane is Lane.CPU or self.device.type == "cpu":
            def run() -> Any:
                result = task.action(context)
                for work in context.works:
                    work.wait()
                return result

            completion: Completion = _FutureCompletion(self._pool.submit(run))
            self._pending.append(completion)
            if task.lane is Lane.COMM:
                self._last_cpu_communication = completion
            return completion

        torch = self.torch
        stream = self._streams[task.lane]
        retained: list[Any] = [values, *dependencies.values(), context]
        result = None
        error: BaseException | None = None
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            for dependency in dependencies.values():
                if isinstance(dependency, _CudaCompletion):
                    stream.wait_event(dependency.event)
            try:
                result = task.action(context)
                for work in context.works:
                    # NCCL Work.wait orders the current CUDA stream after the
                    # communicator's stream; it is not a device-wide barrier.
                    # Gloo Work.wait is a host completion boundary as required.
                    work.wait()
            except BaseException as exc:
                error = exc
            event = torch.cuda.Event()
            event.record(stream)
        # Pinned CPU output storage also needs protection until a D2H copy ends.
        retained.append(result)
        completion = _CudaCompletion(event, self.device, result, retained, error)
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
