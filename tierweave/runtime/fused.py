"""Explicit backend adapters for declared fused distributed operations."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from threading import Lock, get_ident, local
from traceback import clear_frames
from types import TracebackType
from typing import Any, Callable, Iterator

from ..core.graph import Lane, TaskContext


# A failed worker join has no reusable local event or safe retry protocol.
# Keep these resources alive even if the caller drops the failed backend.
_unconfirmed_workers: list[tuple[TaskContext, Any]] = []
_quarantine_lock = Lock()


class _ExecutionLease:
    """One backend instance's host submission ownership, not a device lock."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._worker = local()
        self._owner: int | None = None
        self._submitting: int | None = None
        self._submission_depth = 0
        self._failed = False
        self.admission_closed = False
        self._closing = False
        self._close_error: tuple[BaseException, TracebackType | None] | None = None
        self._worker_drain_error: BaseException | None = None
        self._retirements: set[Callable[[], None]] | None = set()

    def worker_pool(self, workers: int, name: str) -> ThreadPoolExecutor:
        """Mark each dedicated worker once so it cannot join its own pool."""
        def mark_worker() -> None:
            self._worker.active = True

        return ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name, initializer=mark_worker)

    def retire_on_close(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Arm a fallback for a lease normally released by a later graph task."""
        with self._lock:
            if self._retirements is None:
                raise RuntimeError("Cannot register retirement on a drained backend")
            self._retirements.add(callback)

        def cancel() -> None:
            with self._lock:
                if self._retirements is not None:
                    self._retirements.discard(callback)
        return cancel

    def retire_after_drain(self) -> None:
        """Workers have exited and every recorded device completion is confirmed."""
        with self._lock:
            pending, self._retirements = self._retirements, None
        with ExitStack() as cleanup:
            for callback in pending or ():
                cleanup.callback(callback)

    def retain_unconfirmed_worker(self, context: TaskContext, result: Any, error: BaseException) -> None:
        """A finished worker can still own storage used by an external operation."""
        # A Future can lose its result and traceback as soon as it is observed.
        with _quarantine_lock:
            _unconfirmed_workers.append((context, result))
            if self._worker_drain_error is None:
                self._worker_drain_error = error

    def require_workers_drained(self, task_error: BaseException | None) -> None:
        """Check after all worker pools shut down, before releasing device ownership."""
        if self._worker_drain_error is not None:
            if task_error is not None and task_error is not self._worker_drain_error:
                raise self._worker_drain_error from task_error
            raise self._worker_drain_error

    def acquire(self) -> None:
        with self._lock:
            if self.admission_closed:
                raise RuntimeError("Backend is closed")
            if self._owner is not None or self._submission_depth:
                raise RuntimeError("Backend already has an active execution or submission")
            if self._failed:
                raise RuntimeError("Backend execution failed; close it and create a new backend")
            self._owner = get_ident()

    def release(self, *, failed: bool = False) -> None:
        with self._lock:
            if self._owner != get_ident():
                raise RuntimeError("Only the execution owner may release the backend")
            self._failed = self._failed or failed
            self._owner = None

    @contextmanager
    def submission(self) -> Iterator[None]:
        thread = get_ident()
        with self._lock:
            if self.admission_closed:
                raise RuntimeError("Backend is closed")
            if self._failed:
                raise RuntimeError("Backend execution failed; close it and create a new backend")
            if self._owner is not None and self._owner != thread:
                raise RuntimeError("Only the execution owner may submit work on this backend")
            if self._submitting is not None and self._submitting != thread:
                raise RuntimeError("Concurrent backend submissions are unsupported")
            self._submitting = thread
            self._submission_depth += 1
        try:
            yield
        finally:
            with self._lock:
                self._submission_depth -= 1
                if not self._submission_depth:
                    self._submitting = None

    def close(self, drain: Callable[[], BaseException | None]) -> None:
        """Report returned task errors once and retain failures of drain or retirement."""
        with self._lock:
            if self._closing:
                raise RuntimeError("Backend close is already in progress")
            failure = self._close_error
            if failure is None:
                if self.admission_closed:
                    return
                if self._owner is not None or self._submission_depth:
                    raise RuntimeError("Cannot close a backend during an active execution or submission")
                if getattr(self._worker, "active", False):
                    raise RuntimeError("A backend worker cannot close its own backend")
                self.admission_closed = self._closing = True
        if failure is not None:
            # Reuse the original traceback without retaining every later caller.
            error, origin = failure
            raise error.with_traceback(origin)
        # Workers and retirement callbacks may need the lease while close runs.
        # Reject reentry instead of waiting on a caller we may need to join.
        drained = False
        try:
            task_error = drain()
            drained = True
            self.retire_after_drain()
        except BaseException as error:
            failure = (error, error.__traceback__)
            if drained:
                # A failed callback must not keep completed callbacks alive.
                clear_frames(error.__traceback__)
            raise
        finally:
            with self._lock:
                self._close_error = failure
                self._closing = False
        if task_error is not None:
            raise task_error


@dataclass(frozen=True)
class FusedImplementation:
    """Trusted completion adapter for one versioned distributed protocol.

    The task action launches the implementation. ``finalize`` runs on the same
    task lane after the action (also on failure) and before its completion event
    is recorded. It must join every internal stream and the protocol's remote
    completion into that stream, or complete synchronously on a CPU backend.
    Register newly created asynchronous Work objects with ``ctx.track_work``.
    Arbitrary untracked work is outside the runtime's completion guarantee.
    Finalization cannot repair reads already issued inside the action. Before
    consuming an asynchronously produced value, including calling a device
    GradientSink, the action must order its producer before that read on the
    consuming stream. Retain internal storage through its last asynchronous use.

    A launch domain explicitly certifies that separate task launches in that
    domain can make progress without waiting for predecessor completion. It is
    not inferred from protocol names, streams, or available CUDA hardware.
    """

    protocol: str
    finalize: Callable[[TaskContext], None]
    lanes: tuple[Lane, ...] = (Lane.COMPUTE, Lane.AUX_COMPUTE, Lane.COMM)
    launch_domain: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.protocol, str) or not self.protocol.strip():
            raise ValueError("Fused implementation protocol must be a nonempty string")
        if not callable(self.finalize):
            raise TypeError("Fused implementation finalize must be callable")
        lanes = tuple(self.lanes)
        allowed = {Lane.COMPUTE, Lane.AUX_COMPUTE, Lane.COMM}
        if not lanes or any(not isinstance(lane, Lane) or lane not in allowed for lane in lanes):
            raise ValueError("Fused implementations require compute, auxiliary compute, or communication lanes")
        if len(set(lanes)) != len(lanes):
            raise ValueError("Fused implementation lanes must be unique")
        if self.launch_domain is not None and (
            not isinstance(self.launch_domain, str) or not self.launch_domain.strip()
        ):
            raise ValueError("Fused implementation launch_domain must be a nonempty string")
        object.__setattr__(self, "lanes", lanes)
