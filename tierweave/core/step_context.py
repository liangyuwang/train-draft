"""Immutable, invocation-scoped control values without a training dependency.

These values select mathematics inside an already declared execution contract.
They cannot authorize a different graph, storage layout or hidden collective.
Binding occurs on the actual action worker; templates never own a context.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, Callable, Iterator


Scalar = None | bool | int | float | str


def scalar_signature(value: Any) -> tuple[str, Scalar]:
    """Validate inert scalar data and distinguish bool/int/float on the wire."""
    kind = type(value)
    if kind not in (type(None), bool, int, float, str):
        raise TypeError("Step controls must be plain None, bool, int, float or str values")
    if kind is float and not math.isfinite(value):
        raise ValueError("Step control floats must be finite")
    # Preserve signed zero as well: math may inspect its sign, and ranks must
    # agree on the effective value, not Python's looser numeric equality.
    return ("none" if value is None else kind.__name__, value.hex() if kind is float else value)


def freeze_step_values(values: Mapping[str, Scalar]) -> Mapping[str, Scalar]:
    if not isinstance(values, Mapping):
        raise TypeError("Step controls must be a mapping")
    copied = {}
    for name, value in values.items():
        if type(name) is not str or not name or name.strip() != name:
            raise ValueError("Step control names must be nonempty strings without surrounding whitespace")
        scalar_signature(value)
        copied[name] = value
    return MappingProxyType(copied)


@dataclass(frozen=True)
class StepContext:
    """Current execution identity and a snapshot of resolved scalar controls.

    Training supplies its zero-based successful-step/storage epoch as
    step_index. An optimizer's per-parameter update count is a separate value.
    phase identifies the registered execution variant, not forward/backward.
    """

    step_index: int
    phase: str
    values: Mapping[str, Scalar] = field(default_factory=dict, compare=False)
    signature: tuple[Any, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.step_index) is not int or self.step_index < 0:
            raise ValueError("Step index must be a nonnegative integer")
        if type(self.phase) is not str or not self.phase or self.phase.strip() != self.phase:
            raise ValueError("Step phase must be a nonempty name")
        values = freeze_step_values(self.values)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "signature", (
            self.step_index, self.phase,
            tuple((name, *scalar_signature(value)) for name, value in sorted(values.items())),
        ))

    def __reduce__(self) -> Any:
        return type(self), (self.step_index, self.phase, dict(self.values))


_current_step: ContextVar[StepContext | None] = ContextVar("tierweave_step_context", default=None)


def current_step_context() -> StepContext | None:
    """Read the current action/forward context; standalone calls default to None."""
    return _current_step.get()


@contextmanager
def bind_step_context(context: StepContext | None) -> Iterator[None]:
    """Bind on the executing thread and restore the caller even on failure."""
    if context is not None and not isinstance(context, StepContext):
        raise TypeError("Step context must be a StepContext or None")
    if _current_step.get() is context:
        yield
        return
    token = _current_step.set(context)
    try:
        yield
    finally:
        _current_step.reset(token)


def run_with_step_context(action: Callable[[Any], Any], task_context: Any) -> Any:
    """Shared bridge for native workers and legacy bound-action invocation."""
    bindings = getattr(task_context, "bindings", None)
    selected = getattr(bindings, "step_context", None)
    if selected is _current_step.get():
        return action(task_context)
    with bind_step_context(selected):
        return action(task_context)


__all__ = ("Scalar", "StepContext", "current_step_context", "bind_step_context",
           "run_with_step_context", "freeze_step_values", "scalar_signature")
