"""Opt-in runtime timing; host intervals and CUDA durations stay distinct."""
from __future__ import annotations

import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Iterator


@dataclass(frozen=True)
class RuntimeSpan:
    task_id: str
    lane: str
    name: str
    category: str
    started: float
    completed: float
    thread_id: int
    metadata: dict[str, Any]


@dataclass(frozen=True)
class DeviceTiming:
    task_id: str
    lane: str
    seconds: float


class RuntimeProfiler:
    """Per-backend collector. Reset only at a drained execution boundary."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spans: list[RuntimeSpan] = []
        self._device_timings: list[DeviceTiming] = []

    def reset(self) -> None:
        with self._lock:
            self._spans.clear()
            self._device_timings.clear()

    def record(self, span: RuntimeSpan) -> None:
        with self._lock:
            self._spans.append(span)

    def record_device(self, task_id: str, lane: str, seconds: float) -> None:
        with self._lock:
            self._device_timings.append(DeviceTiming(task_id, lane, seconds))

    def snapshot(self) -> tuple[tuple[RuntimeSpan, ...], tuple[DeviceTiming, ...]]:
        with self._lock:
            return tuple(self._spans), tuple(self._device_timings)


_current: ContextVar[tuple[RuntimeProfiler, str, str] | None] = ContextVar(
    "tierweave_runtime_profile", default=None,
)


@contextmanager
def profile_task(profiler: RuntimeProfiler | None, task_id: str, lane: str) -> Iterator[None]:
    # Install inside the worker: ContextVars do not propagate into a thread pool.
    if profiler is None:
        yield
        return
    token = _current.set((profiler, task_id, lane))
    try:
        yield
    finally:
        _current.reset(token)


def profile_span(name: str, category: str, **metadata: Any) -> Any:
    """Measure synchronous host work, if profiling is active for this task."""
    binding = _current.get()
    if binding is None:
        return nullcontext()
    return _span(binding, name, category, metadata)


@contextmanager
def _span(
    binding: tuple[RuntimeProfiler, str, str], name: str, category: str,
    metadata: dict[str, Any],
) -> Iterator[None]:
    started = time.monotonic()
    try:
        yield
    finally:
        profiler, task_id, lane = binding
        profiler.record(RuntimeSpan(task_id, lane, name, category, started,
                                    time.monotonic(), threading.get_ident(), metadata))


def profile_lock(lock: Any, name: str, **metadata: Any) -> Any:
    """Time acquisition only; preserve the lock/context manager's exit behavior."""
    if _current.get() is None:
        return lock
    return _lock(lock, name, metadata)


@contextmanager
def _lock(lock: Any, name: str, metadata: dict[str, Any]) -> Iterator[Any]:
    with profile_span(name, "lock_wait", **metadata):
        value = lock.__enter__()
    try:
        yield value
    except BaseException:
        if not lock.__exit__(*sys.exc_info()):
            raise
    else:
        lock.__exit__(None, None, None)
