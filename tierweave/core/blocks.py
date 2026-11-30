"""Existing block execution contracts, independent of storage or training engines.

These protocols describe blocks with explicit forward/backward lifetimes. They do not
trace models, add parallel operators, or prescribe a future inference API.
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
    """One execution site and its declared activation-storage upper bound.

    ``activation_bytes`` counts forward state retained per microbatch: inputs,
    outputs and saved intermediates, excluding weights. Shared storage may be
    counted conservatively; None means unknown, never an implicit zero.
    Legacy blocks without activation_policy retain the recompute contract.
    """

    id: str
    block: Block
    forward_seconds: float = 0.0
    backward_seconds: float = 0.0
    activation_bytes: int | None = None
    activation_policy: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("Invocation id must be a nonempty string")
        policy = getattr(self.block, "activation_policy", "recompute")
        if policy not in ("recompute", "retain"):
            raise ValueError("Activation policy must be 'recompute' or 'retain'")
        object.__setattr__(self, "activation_policy", policy)
        if self.activation_bytes is not None and (
            isinstance(self.activation_bytes, bool) or not isinstance(self.activation_bytes, int)
            or self.activation_bytes < 0
        ):
            raise ValueError("activation_bytes must be a nonnegative integer or None")
        for value in (self.forward_seconds, self.backward_seconds):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError("Invocation costs must be finite nonnegative seconds")
