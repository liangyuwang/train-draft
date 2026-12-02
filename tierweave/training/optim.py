"""Compatible functional optimizer entry points over registered algorithms.

State initialization, phase execution and default FP32 master updates live in
Optimizer. Concrete algorithms compose elementwise, reduction and matrix
phases; the training framework retains ownership, transfer and commit policy.
"""
from __future__ import annotations

from typing import Any, Mapping

from .optimizers import (
    AdamWOptimizer, MuonOptimizer, Optimizer, OptimizerConfig, get_optimizer, register_optimizer,
)


def initial_state(master: Any, config: OptimizerConfig, *, device: Any = None) -> dict[str, Any]:
    return get_optimizer(config).initial_state(master, config, device=device)


def update_direction(
    gradient: Any, state: Mapping[str, Any], config: OptimizerConfig, step: int,
) -> tuple[Any, dict[str, Any]]:
    return get_optimizer(config).update_direction(gradient, state, config, step)


def prepare_muon(gradient: Any, momentum: Any, config: OptimizerConfig) -> tuple[Any, Any]:
    """Compatibility wrapper for Muon's declared CPU preparation phases."""
    if config.kind != "muon":
        raise ValueError("Muon requires complete matrices")
    prepared, states = get_optimizer(config).prepare(gradient, {"momentum": momentum}, config, 1)
    return prepared, states["momentum"]


def finish_muon(normalized: Any, config: OptimizerConfig) -> Any:
    """Compatibility wrapper for Muon's state-free continuation."""
    if config.kind != "muon":
        raise ValueError("Muon requires complete matrices")
    return get_optimizer(config).finish(normalized, config, 1)
