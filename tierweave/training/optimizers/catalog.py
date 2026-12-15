"""Private registry storage shared by config validation and algorithm loading.

This leaf module imports no algorithm or configuration implementation, so
validating a registered configuration never creates a loader import cycle.
"""
from __future__ import annotations

from typing import Any


_algorithms: dict[str, Any] = {}


def registered_algorithms() -> tuple[Any, ...]:
    return tuple(_algorithms.values())


def find_algorithm(kind: str) -> Any:
    try:
        return _algorithms[kind]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Unknown optimizer kind {kind!r}; register its implementation before configuration") from error


def add_algorithm(kind: str, optimizer: Any) -> None:
    if kind in _algorithms:
        raise ValueError(f"Optimizer {kind!r} is already registered")
    _algorithms[kind] = optimizer
