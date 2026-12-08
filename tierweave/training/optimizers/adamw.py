"""AdamW's elementwise moments and bias-corrected update direction."""
from __future__ import annotations

from typing import Any, Mapping

from .contracts import OptimizerPhaseSpec, OptimizerStateSpec
from .base import Optimizer
from .config import OptimizerConfig


class AdamWOptimizer(Optimizer):
    runtime_fields = frozenset({"lr", "weight_decay", "beta1", "beta2", "eps"})
    kind = "adamw"
    recipe = "tierweave.adamw.v1"
    supports_independent_matrix_batches = True

    def compile_dynamic_fields(self, config: OptimizerConfig) -> tuple[str, ...] | None:
        return (("lr", "weight_decay", "beta1", "beta2", "eps", "momentum")
                if type(self) is AdamWOptimizer else None)

    def plan_cache_key(self, config: OptimizerConfig) -> Any:
        # Subclasses must explicitly declare their own mutable/config inputs.
        return () if type(self) is AdamWOptimizer else None

    def state_specs(self, shape: tuple[int, ...], config: OptimizerConfig) -> tuple[OptimizerStateSpec, ...]:
        return tuple(OptimizerStateSpec(name, shape) for name in ("first_moment", "second_moment"))

    def phases(self, config: OptimizerConfig) -> tuple[OptimizerPhaseSpec, ...]:
        return (OptimizerPhaseSpec("moments", "elementwise", reads_state=True, writes_state=True),
                OptimizerPhaseSpec("direction", "elementwise", reads_state=True))

    def execute_phase(
        self, name: str, value: Any, state: Mapping[str, Any], config: OptimizerConfig, step: int,
    ) -> tuple[Any, Mapping[str, Any]]:
        scalar = value.ndim == 0
        if scalar:
            # A one-element view keeps tensor scalar controls in scalar promotion
            # rules, matching Python controls without losing bias-correction precision.
            value = value.view(1)
            state = {name: tensor.view(1) for name, tensor in state.items()}
        if name == "moments":
            first = state["first_moment"] * config.beta1 + value * (1 - config.beta1)
            second = state["second_moment"] * config.beta2 + value.square() * (1 - config.beta2)
            if scalar:
                value, first, second = value.view(()), first.view(()), second.view(())
            return value, {"first_moment": first, "second_moment": second}
        if name == "direction":
            numerator = state["first_moment"] / (1 - config.beta1 ** step)
            denominator = (state["second_moment"] / (1 - config.beta2 ** step)).sqrt().add_(config.eps)
            direction = numerator / denominator
            return direction.view(()) if scalar else direction, {}
        raise ValueError(f"Unknown AdamW phase {name!r}")
