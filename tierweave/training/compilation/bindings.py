"""Per-execution inputs for a reusable training graph template."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Callable

from ...core.graph import TaskContext, TaskGraph


@dataclass(frozen=True)
class StepBindings:
    version: int
    batches: tuple[Any, ...]
    loss_fn: Callable[[Any, Any], Any] | None
    loss_scale: float
    external_event: Any = None

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 0:
            raise ValueError("Version must be a nonnegative integer")
        if self.loss_fn is not None and not callable(self.loss_fn):
            raise TypeError("loss_fn must be callable or None")
        if (isinstance(self.loss_scale, bool) or not isinstance(self.loss_scale, (int, float))
                or not math.isfinite(self.loss_scale) or self.loss_scale <= 0):
            raise ValueError("loss_scale must be positive and finite")
        object.__setattr__(self, "batches", tuple(self.batches))


def require_step_bindings(ctx: TaskContext) -> StepBindings:
    if not isinstance(ctx.bindings, StepBindings):
        raise RuntimeError("A reusable training template requires per-step bindings")
    return ctx.bindings


@dataclass(frozen=True)
class _BoundAction:
    action: Callable[[TaskContext], Any]
    bindings: StepBindings

    def __call__(self, ctx: TaskContext) -> Any:
        # Preserve the context's work/retention lists used by backend completion.
        ctx.bindings = self.bindings
        return self.action(ctx)


def bind_step_graph(template: TaskGraph, bindings: StepBindings) -> TaskGraph:
    """Copy task actions without changing the cached structure or its certificate.

    Only the returned graph owns this step's tensors, loss callable and event.
    Never put this graph back in the template cache.
    """
    if not isinstance(bindings, StepBindings):
        raise TypeError("bindings must be StepBindings")
    if any(isinstance(task.action, _BoundAction) for task in template.tasks.values()):
        raise ValueError("Bind a template, not an already bound step graph")
    graph = template.copy()
    for key, task in template.tasks.items():
        graph.tasks[key] = replace(task, action=_BoundAction(task.action, bindings))
    return graph
