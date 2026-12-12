"""Muon composes elementwise state, matrix reduction, and matrix products."""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Mapping, Sequence

from .contracts import OptimizerPhaseSpec, OptimizerStateSpec
from .base import Optimizer
from .config import OptimizerConfig


def muon_orthogonalize(matrix: Any, ns_steps: int) -> Any:
    """Apply Newton–Schulz iterations to normalized matrices over their last two axes."""
    transpose = matrix.shape[-2] > matrix.shape[-1]
    if transpose:
        matrix = matrix.transpose(-2, -1)
    for _ in range(ns_steps):
        gram = matrix @ matrix.transpose(-2, -1)
        polynomial = -4.775 * gram + 2.0315 * (gram @ gram)
        matrix = 3.4445 * matrix + polynomial @ matrix
    return matrix.transpose(-2, -1) if transpose else matrix


class MuonOptimizer(Optimizer):
    runtime_fields = frozenset({"lr", "weight_decay", "momentum", "nesterov", "ns_steps", "eps"})
    kind = "muon"
    recipe = "tierweave.muon.v1"
    supports_independent_matrix_batches = True

    def eager_matrix_batch_bytes_per_element(self, config: OptimizerConfig) -> int:
        # Packed gradients/momenta, FP32 clipping and normalization, candidates
        # and Newton–Schulz temporaries. Each Gram matrix fits in one payload.
        return 16 * 4 if config.orthogonal_dtype == "float32" else 0

    def compile_dynamic_fields(self, config: OptimizerConfig) -> tuple[str, ...] | None:
        return (("lr", "weight_decay", "momentum", "eps", "beta1", "beta2")
                if type(self) is MuonOptimizer else None)

    def plan_cache_key(self, config: OptimizerConfig) -> Any:
        return (config.orthogonal_dtype,) if type(self) is MuonOptimizer else None

    def validate_shape(self, shape: Sequence[int], config: OptimizerConfig) -> None:
        super().validate_shape(shape, config)
        if len(shape) < 2 or not all(shape[-2:]):
            raise ValueError("Muon requires complete matrices; use AdamW for vectors/scalars")

    def state_specs(self, shape: tuple[int, ...], config: OptimizerConfig) -> tuple[OptimizerStateSpec, ...]:
        return (OptimizerStateSpec("momentum", shape),)

    def phases(self, config: OptimizerConfig) -> tuple[OptimizerPhaseSpec, ...]:
        dtype = config.orthogonal_dtype
        return (OptimizerPhaseSpec("momentum", "elementwise", reads_state=True, writes_state=True),
                OptimizerPhaseSpec("normalize", "reduction", output_dtype=dtype),
                OptimizerPhaseSpec("orthogonalize", "matrix", dtype, dtype),
                OptimizerPhaseSpec("shape_scale", "elementwise", input_dtype=dtype))

    def cpu_offload_boundary(self, config: OptimizerConfig) -> int | None:
        return 2

    def execute_phase(
        self, name: str, value: Any, state: Mapping[str, Any], config: OptimizerConfig, step: int,
    ) -> tuple[Any, Mapping[str, Any]]:
        import torch

        if name == "momentum":
            momentum = state["momentum"] * config.momentum + value * (1 - config.momentum)
            direction = (value * (1 - config.momentum) + momentum * config.momentum
                         if config.nesterov else momentum)
            return direction, {"momentum": momentum}
        if name == "normalize":
            transpose = value.shape[-2] > value.shape[-1]
            matrix = value.transpose(-2, -1) if transpose else value
            largest = matrix.abs().amax(dim=(-2, -1), keepdim=True)
            safe_scale = torch.where(largest > 0, largest, torch.ones_like(largest))
            matrix = matrix / safe_scale
            matrix = matrix / matrix.norm(dim=(-2, -1), keepdim=True).clamp_min(config.eps)
            matrix = matrix.to(getattr(torch, config.orthogonal_dtype))
            return (matrix.transpose(-2, -1) if transpose else matrix), {}
        if name == "orthogonalize":
            return muon_orthogonalize(value, config.ns_steps), {}
        if name == "shape_scale":
            scale = math.sqrt(max(1.0, value.shape[-2] / value.shape[-1]))
            return value.float() * scale, {}
        raise ValueError(f"Unknown Muon phase {name!r}")

    def legacy_precision(self, config: OptimizerConfig) -> str | None:
        return config.orthogonal_dtype

    def apply_precision_overrides(
        self, config: OptimizerConfig, *, muon_orthogonal_dtype: str | None = None,
    ) -> OptimizerConfig:
        return config if muon_orthogonal_dtype is None else replace(config, orthogonal_dtype=muon_orthogonal_dtype)
