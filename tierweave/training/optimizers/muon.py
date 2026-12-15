"""Muon composes elementwise state, matrix reduction, and matrix products."""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Mapping, Sequence

from .contracts import OptimizerBenchmark, OptimizerPhaseSpec, OptimizerStateSpec
from .base import Optimizer
from .config import OptimizerConfig


def _benchmark_reference(
    gradient: Any, state: Mapping[str, Any], config: OptimizerConfig, step: int,
) -> tuple[Any, dict[str, Any]]:
    """Evaluate each complete matrix in the supplied precision, including all Newton–Schulz iterations."""
    increment = (1 - config.momentum) * gradient
    momentum = increment + config.momentum * state["momentum"]
    matrix = increment + config.momentum * momentum if config.nesterov else momentum
    rows, columns = matrix.shape[-2:]
    # Normalize each matrix separately, keeping the largest entry bounded even for extreme gradients.
    peak = matrix.abs().amax(dim=(-2, -1), keepdim=True)
    scaled = matrix / peak.masked_fill(peak == 0, 1)
    norm = scaled.square().sum(dim=(-2, -1), keepdim=True).sqrt()
    matrix = scaled / norm.clamp_min(config.eps)

    # Apply the odd polynomial directly to the matrix using the smaller Gram matrix.
    if rows > columns:
        matrix = matrix.transpose(-1, -2)
    for _ in range(config.ns_steps):
        gram = matrix @ matrix.transpose(-1, -2)
        cubic = gram @ matrix
        matrix = 3.4445 * matrix - 4.775 * cubic + 2.0315 * (gram @ cubic)
    if rows > columns:
        matrix = matrix.transpose(-1, -2)
    return matrix * math.sqrt(max(1.0, rows / columns)), {"momentum": momentum}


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


def _initial_momentum(prior, config, step):
    return {"momentum": prior * (1 - config.momentum ** (step - 1))}


def _direction_formula(gradient, state, config, step):
    """Check the direct odd polynomial independently using a factored Gram polynomial."""
    # Round the two weighted terms separately. At exact cancellation, a lerp
    # residual would be amplified to unit scale by peak normalization.
    weighted = gradient.mul(1 - config.momentum)
    momentum = state["momentum"].mul(config.momentum).add(weighted)
    value = momentum.mul(config.momentum).add(weighted) if config.nesterov else momentum
    rows, columns = value.shape[-2:]
    if rows > columns:
        value = value.transpose(-1, -2)
    peak = value.abs().amax(dim=(-2, -1), keepdim=True)
    scaled = value / peak.where(peak > 0, 1.0)
    value = scaled / scaled.norm(dim=(-2, -1), keepdim=True).clamp_min(config.eps)
    for _ in range(config.ns_steps):
        gram = value @ value.transpose(-1, -2)
        value = 3.4445 * value + (2.0315 * (gram @ gram) - 4.775 * gram) @ value
    if rows > columns:
        value = value.transpose(-1, -2)
    return value * math.sqrt(max(1.0, rows / columns)), {"momentum": momentum}


def _direction_inputs(execution, *, matrices, rows, columns, dtype, step, compile_backend, matrix_batch_bytes,
                      ns_steps, nesterov, orthogonal_dtype, unit_shape=None, coefficient=1.0, momentum=0.95, eps=1e-8):
    if any(type(v) not in (int, float) for v in (momentum, eps)):
        raise ValueError("Expected numeric Muon controls")
    config = OptimizerConfig(kind=execution.algorithm.kind, ns_steps=ns_steps, momentum=momentum, nesterov=nesterov,
                             orthogonal_dtype=orthogonal_dtype, eps=eps)
    low = orthogonal_dtype == "bfloat16"
    setup = execution.direction(
        config=config, calculate=_benchmark_reference, equation=_direction_formula, initial=_initial_momentum,
        matrices=matrices, rows=rows, columns=columns, dtype=dtype, step=step, compile_backend=compile_backend,
        matrix_batch_bytes=matrix_batch_bytes, unit_shape=unit_shape, coefficient=coefficient,
        rtol={"direction": 0.03 if low else 3e-4, "momentum": 1e-6},
        atol={"direction": 0.03 if low else 3e-5, "momentum": 2e-8},
        reference_exclusion="The functional formula requires FP32 orthogonalization" if low else None,
    )
    setup["conditions"].update(momentum=momentum, eps=eps)
    setup["requires_bfloat16"] = low
    return setup


class MuonOptimizer(Optimizer):
    benchmarks = (
        OptimizerBenchmark(
            name="muon_direction", workload="optimizer.muon.direction", operation="muon_direction.v1",
            defaults={"matrices": 4, "rows": 32, "columns": 64, "dtype": "float32", "step": 2,
                      "nesterov": True, "ns_steps": 5, "orthogonal_dtype": "float32",
                      "matrix_batch_bytes": 8388608, "compile_backend": "off"},
            candidates=("eager", "split", "matrix_batch", "compiled", "compiled_matrix_batch"),
            inputs=_direction_inputs,
        ),
    )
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
