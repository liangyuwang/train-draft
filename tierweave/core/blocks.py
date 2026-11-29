"""Existing block execution contracts, independent of storage or training engines.

These protocols describe the current recomputing block adapter. They do not
trace models, add parallel operators, or prescribe a future inference API.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Protocol


class WeightView(Protocol):
    """Read-only view of a weight lease supplied by the execution owner."""

    @property
    def tensors(self) -> Mapping[str, Any]: ...

    @property
    def version(self) -> int: ...

    @property
    def released(self) -> bool: ...


class GradientSink(Protocol):
    """Version checks and accumulation; model adapters need no store internals."""

    def parameter_version(self, key: str) -> int: ...

    def accumulate(self, key: str, gradient: Any) -> None: ...


class ForwardState(Protocol):
    """Saved values whose lifetime extends through a backward invocation."""

    @property
    def input(self) -> Any: ...

    @property
    def output(self) -> Any: ...

    @property
    def version(self) -> int: ...

    def release(self) -> None: ...


class Block(Protocol):
    """One callable unit; several invocations may share its parameter keys."""

    @property
    def parameter_keys(self) -> tuple[str, ...]: ...

    def forward(self, input: Any, lease: WeightView, version: int) -> ForwardState: ...

    def backward(
        self, record: Any, grad_output: Any, lease: WeightView, store: GradientSink,
    ) -> Any: ...


@dataclass(frozen=True)
class Invocation:
    id: str
    block: Block
    forward_seconds: float = 0.0
    backward_seconds: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("Invocation id must be a nonempty string")
        for value in (self.forward_seconds, self.backward_seconds):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError("Invocation costs must be finite nonnegative seconds")
