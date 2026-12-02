"""Explicit parameter, invocation and bandwidth profiles shared by planners.

These contracts contain measurements and declared byte counts only. They do
not choose a partition, own a tensor or import a training schedule policy.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


class InfeasiblePlacementError(ValueError):
    """A valid candidate cannot satisfy this planner's placement constraints."""


def _nonnegative_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _nonnegative_seconds(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class ParameterProfile:
    """Storage for one unique local parameter, not one use of that parameter.

    ``optimizer_workspace_bytes`` includes the temporary GPU state, update and
    kernel workspaces for this complete optimization unit. It is separate from
    persistent CPU ``optimizer_state_bytes`` (including any FP32 master).
    For packed buckets, include a per-parameter upper bound on state-schema
    padding as well; native algorithm state bytes alone are insufficient when
    different optimizers share a bucket. ``weight_dtype`` identifies separate
    compute-weight transfer slot families; byte counts are still explicit.
    """

    id: str
    weight_bytes: int
    gradient_bytes: int
    optimizer_state_bytes: int = 0
    optimizer_seconds: float = 0.0
    optimizer_workspace_bytes: int = 0
    weight_dtype: str = "float32"

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("Parameter id cannot be empty")
        for name in ("weight_bytes", "gradient_bytes", "optimizer_state_bytes",
                     "optimizer_workspace_bytes"):
            _nonnegative_integer(name, getattr(self, name))
        _nonnegative_seconds("optimizer_seconds", self.optimizer_seconds)
        if self.weight_dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("weight_dtype must describe a supported compute-weight storage dtype")


@dataclass(frozen=True)
class InvocationProfile:
    """One execution site; repeated sites may reference the same parameters.

    ``activation_bytes`` is the retained storage per outstanding microbatch
    under the selected activation policy. ``workspace_bytes`` excludes retained
    activations. Times include the block's measured computation and any local
    communication that cannot overlap with it. ``output_bytes`` sizes a PP
    boundary; its backward gradient is assumed the same size in this model.
    Backward duration includes replay only when activation_policy="recompute".
    """

    id: str
    parameters: tuple[str, ...]
    forward_seconds: float
    backward_seconds: float
    activation_bytes: int = 0
    workspace_bytes: int = 0
    output_bytes: int = 0
    activation_policy: str = "recompute"

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("Invocation id cannot be empty")
        if self.activation_policy not in ("recompute", "retain"):
            raise ValueError("activation_policy must be 'recompute' or 'retain'")
        if len(set(self.parameters)) != len(self.parameters):
            raise ValueError(f"Invocation {self.id!r} repeats a parameter id")
        for name in ("forward_seconds", "backward_seconds"):
            _nonnegative_seconds(name, getattr(self, name))
        for name in ("activation_bytes", "workspace_bytes", "output_bytes"):
            _nonnegative_integer(name, getattr(self, name))


@dataclass(frozen=True)
class BandwidthProfile:
    """Sustained bandwidth measured under the intended concurrent workload."""

    h2d_bytes_per_second: float | None = None
    pipeline_bytes_per_second: float | None = None

    def __post_init__(self) -> None:
        for name in ("h2d_bytes_per_second", "pipeline_bytes_per_second"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive when supplied")


