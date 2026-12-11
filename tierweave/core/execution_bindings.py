"""Per-execution action bindings over shared, validated task metadata.

Native runtimes put bindings directly on TaskContext. This lazy compatibility
view also supports callers that invoke graph.tasks[key].action(context) by hand.
It materializes action wrappers only for tasks those callers actually access.
"""
from __future__ import annotations

from collections.abc import Iterator, MutableMapping
from dataclasses import dataclass
from typing import Any

from .step_context import run_with_step_context


class StaticStepContextBindings:
    """A direct binding subtype promises inert, validated step_context lookup.

    Its step_context must remain None or a StepContext for the execution.
    Subclasses of an opted-in type can introduce descriptors and use ordinary
    task dispatch. Exact tuples have no context lookup hooks.
    """

    __slots__ = ()

    @staticmethod
    def allows_task_values(bindings: Any) -> bool:
        kind = type(bindings)
        return (bindings is None or kind is tuple
                or (type(kind) is type and kind.__base__ is StaticStepContextBindings))


@dataclass(frozen=True)
class ExecutionAction:
    action: Any
    bindings: Any

    def __call__(self, context: Any) -> Any:
        context.bindings = self.bindings
        return run_with_step_context(self.action, context)


def prepare_execution_context(action: Any, context: Any) -> None:
    """Expose legacy action bindings before an outer launch/cleanup scope."""
    if isinstance(action, ExecutionAction):
        context.bindings = action.bindings


class BoundTasks(MutableMapping[str, Any]):
    def __init__(self, tasks: Any, bindings: Any) -> None:
        self._tasks = tasks
        self._bindings = bindings
        self._cache: dict[str, tuple[Any, Any]] = {}
        self._revision = tasks.revision

    def __getitem__(self, key: str) -> Any:
        if self._revision != self._tasks.revision:
            self._cache.clear()
            self._revision = self._tasks.revision
        task = self._tasks[key]
        cached = self._cache.get(key)
        if cached is None:
            bound = task.with_action(ExecutionAction(task.action, self._bindings))
            self._cache[key] = (task, bound)
            return bound
        return cached[1]

    def __iter__(self) -> Iterator[str]:
        return iter(self._tasks)

    def __len__(self) -> int:
        return len(self._tasks)

    def __contains__(self, key: object) -> bool:
        return key in self._tasks

    def __setitem__(self, key: str, task: Any) -> None:
        if isinstance(task.action, ExecutionAction):
            if task.action.bindings is not self._bindings:
                raise ValueError("Cannot mix tasks from different executions")
            task = task.with_action(task.action.action)
        self._tasks[key] = task

    def __delitem__(self, key: str) -> None:
        del self._tasks[key]


__all__ = ("ExecutionAction", "BoundTasks", "StaticStepContextBindings", "prepare_execution_context")
