"""Completion handle for one staged, asynchronously persisted checkpoint.

The handle retains only small metrics and the publication future. It owns no
live state, snapshot tensors, executor or process group, and cannot cancel an
in-flight distributed save. Manager.wait/close are the usual collective boundaries.
"""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class CheckpointSave:
    step: int
    path: Path
    staging_seconds: float
    staging_bytes: int
    backpressure_seconds: float
    _completion: Future = field(repr=False, compare=False)

    def done(self) -> bool:
        """Local completion status; do not branch distributed training on it."""
        return self._completion.done()

    def result(self, timeout: float | None = None) -> Path:
        """Wait for durable publication, propagating errors; timeout does not cancel."""
        return self._completion.result(timeout=timeout)


__all__ = ("CheckpointSave",)
