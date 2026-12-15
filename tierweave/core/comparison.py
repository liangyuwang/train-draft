"""One owner-prepared operation with explicit reset, observation and resource lifetime."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping


def _noop():
    pass


def _identity(sample):
    return sample


@dataclass(frozen=True)
class Trial:
    """Private buffers and a completed call. Only run is measured."""

    run: Callable
    reset: Callable = _noop
    observe: Callable = _identity
    start: Callable = _noop
    close: Callable = _noop
    metadata: Mapping[str, Any] = field(default_factory=dict)
    formula: Callable | None = None
