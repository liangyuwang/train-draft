"""Explicit backend adapters for declared fused distributed operations."""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import ExitStack, contextmanager
from threading import Lock, get_ident
from typing import Callable, Iterator

from ..core.graph import Lane, TaskContext


class _ExecutionLease:
    """One backend instance's host submission ownership, not a device lock."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._owner: int | None = None
        self._submitting: int | None = None
        self._submission_depth = 0
        self._failed = False
        self._closed = False
        self._retirements: set[Callable[[], None]] | None = set()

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

    def acquire(self) -> None:
        with self._lock:
            if self._closed:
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
            if self._closed:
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

    def close(self) -> None:
        with self._lock:
            if self._owner is not None or self._submission_depth:
                raise RuntimeError("Cannot close a backend during an active execution or submission")
            self._closed = True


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
