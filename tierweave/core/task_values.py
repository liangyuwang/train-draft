"""Explicit, tensor-free result bindings for logical task nodes.

These declarations read references, not tensor data. They never replace an
arbitrary action merely because its result or estimated duration looks empty.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TaskValue:
    """A dependency join, result alias or built-in sequence projection.

    With no source this is a join returning None. A source must be a direct
    task dependency. An integer selector reads an element of an exact tuple
    or list. Attributes, mappings and custom indexing use ordinary task actions:
    they can invoke user code even when they look like reference reads.
    The selected reference is captured once at the node's admission, before
    dependent consumers can retire or mutate its source.

    The callable form is also the normal execution path for unsupported
    backends or nodes with their own resource/communication obligations.
    """

    source: str | None = None
    item: int | None = None

    def __post_init__(self) -> None:
        if self.source is not None and (type(self.source) is not str or not self.source):
            raise ValueError("TaskValue source must be a nonempty task id")
        if self.item is not None and type(self.item) is not int:
            raise TypeError("TaskValue item must be an exact integer")
        if self.source is None and self.item is not None:
            raise ValueError("TaskValue selectors require a source")

    def resolve(self, value: Any) -> Any:
        if self.source is None:
            return None
        if self.item is not None:
            # Identity checks cannot invoke a custom metaclass's equality.
            kind = type(value)
            if kind is not tuple and kind is not list:
                raise TypeError("TaskValue item requires an exact tuple or list")
            return value[self.item]
        return value

    def __call__(self, context: Any) -> Any:
        return self.resolve(None if self.source is None else context.get(self.source))


__all__ = ("TaskValue",)
