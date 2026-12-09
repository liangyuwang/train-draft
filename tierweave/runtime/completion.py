"""Logical result completion over already submitted native work."""
from __future__ import annotations

from typing import Any, Iterable

from ..core.graph import Completion


class _ValueCompletion:
    """Capture a reference once, retaining every actual completion prerequisite.

    Executor completion notifications advance this node; done() never polls
    ancestors. Native backends expand the prepared flat prerequisites when
    submitting device consumers, preserving event waits without a host wait.
    """

    def __init__(self, value: Any, dependencies: Iterable[Completion]) -> None:
        self._value = value
        self._discarded = False
        self._completed = False
        native = {}
        for dependency in dependencies:
            for parent in (dependency.dependencies if type(dependency) is _ValueCompletion else (dependency,)):
                native[id(parent)] = parent
        self.dependencies = tuple(native.values())

    def complete(self) -> None:
        self._completed = True
        self.dependencies = ()

    def done(self) -> bool:
        return self._completed

    def value(self) -> Any:
        if self._discarded:
            raise RuntimeError("Task result has been retired")
        return self._value

    def wait(self) -> Any:
        for dependency in self.dependencies:
            dependency.wait()
        self.complete()
        return None if self._discarded else self._value

    def discard_value(self) -> None:
        self._discarded = True
        self._value = None
