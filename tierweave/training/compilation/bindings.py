"""Per-execution inputs for a reusable training graph template."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, Callable, Mapping

from ...core.graph import TaskContext, TaskGraph
from ...core.execution_bindings import ExecutionAction as _BoundAction, StaticStepContextBindings
from ...core.step_context import StepContext


@dataclass(frozen=True)
class StepBindings(StaticStepContextBindings):
    version: int
    batches: tuple[Any, ...]
    loss_fn: Callable[[Any, Any], Any] | None
    loss_scale: float
    external_event: Any = None
    step_context: StepContext | None = None
    optimizer_configs: Mapping[int, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 0:
            raise ValueError("Version must be a nonnegative integer")
        if self.loss_fn is not None and not callable(self.loss_fn):
            raise TypeError("loss_fn must be callable or None")
        if (isinstance(self.loss_scale, bool) or not isinstance(self.loss_scale, (int, float))
                or not math.isfinite(self.loss_scale) or self.loss_scale <= 0):
            raise ValueError("loss_scale must be positive and finite")
        object.__setattr__(self, "batches", tuple(self.batches))
        object.__setattr__(self, "optimizer_configs", MappingProxyType(dict(self.optimizer_configs)))
        if self.step_context is not None:
            if not issubclass(type(self.step_context), StepContext):
                raise TypeError("step_context must be a StepContext or None")
            if self.step_context.step_index != self.version:
                raise ValueError("Step context index must match the bound parameter version")


def require_step_bindings(ctx: TaskContext) -> StepBindings:
    if not isinstance(ctx.bindings, StepBindings):
        raise RuntimeError("A reusable training template requires per-step bindings")
    return ctx.bindings


def bind_step_graph(template: TaskGraph, bindings: StepBindings) -> TaskGraph:
    """Bind run state to shared task descriptors without per-task reconstruction.

    Only the returned graph owns this step's tensors, loss callable and event.
    Never put this graph back in the template cache.
    """
    if not isinstance(bindings, StepBindings):
        raise TypeError("bindings must be StepBindings")
    return template.bind(bindings)
