"""Functional optimizer kernels shared by CPU/device component update paths.

These functions never modify gradients, parameters, or authoritative state.
Muon uses EMA momentum, optional Nesterov interpolation, and independent
Newton--Schulz iterations over the final two dimensions of each parameter.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping
import math

from ..core.precision import DEFAULT_MUON_ORTHOGONAL_DTYPE


@dataclass(frozen=True)
class OptimizerConfig:
    kind: str = "muon"
    lr: float = 0.02
    weight_decay: float = 0.0
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    orthogonal_dtype: str = DEFAULT_MUON_ORTHOGONAL_DTYPE

    def __post_init__(self) -> None:
        if self.kind not in {"muon", "adamw"}:
            raise ValueError("Optimizer kind must be 'muon' or 'adamw'")
        if not all(math.isfinite(x) for x in (
            self.lr, self.weight_decay, self.momentum, self.beta1, self.beta2, self.eps
        )):
            raise ValueError("Optimizer settings must be finite")
        if self.lr < 0 or self.weight_decay < 0 or self.eps <= 0:
            raise ValueError("Invalid learning rate, weight decay, or epsilon")
        if not all(0 <= beta < 1 for beta in (self.momentum, self.beta1, self.beta2)):
            raise ValueError("Momentum coefficients must be in [0, 1)")
        if isinstance(self.ns_steps, bool) or not isinstance(self.ns_steps, int) or self.ns_steps < 1:
            raise ValueError("ns_steps must be a positive integer")
        if not isinstance(self.nesterov, bool):
            raise TypeError("nesterov must be a bool")
        if self.orthogonal_dtype not in {"float32", "bfloat16"}:
            raise ValueError("Muon orthogonal_dtype must be float32 or bfloat16")


def initial_state(master: Any, config: OptimizerConfig, *, device: Any = None) -> dict[str, Any]:
    import torch

    if config.kind == "muon":
        if master.ndim < 2:
            raise ValueError("Muon requires complete matrices; use AdamW for vectors/scalars")
        return {"momentum": torch.zeros_like(master, dtype=torch.float32, device=device)}
    return {
        "first_moment": torch.zeros_like(master, dtype=torch.float32, device=device),
        "second_moment": torch.zeros_like(master, dtype=torch.float32, device=device),
    }


def update_direction(
    gradient: Any, state: Mapping[str, Any], config: OptimizerConfig, step: int
) -> tuple[Any, dict[str, Any]]:
    """Return FP32 direction and new states without committing a parameter step.

    A tensor shaped [experts, out, in] is a batch of complete matrices, never
    one flattened matrix. Weight decay and learning rate are applied to the
    FP32 master on its declared CPU/device placement after global acceptance.
    """
    import torch

    if step < 1:
        raise ValueError("Optimizer step numbering starts at one")
    with torch.no_grad():
        gradient = gradient.float()
        if config.kind == "adamw":
            first = state["first_moment"] * config.beta1 + gradient * (1 - config.beta1)
            second = state["second_moment"] * config.beta2 + gradient.square() * (1 - config.beta2)
            numerator = first / (1 - config.beta1 ** step)
            denominator = (second / (1 - config.beta2 ** step)).sqrt().add_(config.eps)
            return numerator / denominator, {"first_moment": first, "second_moment": second}

        matrix, momentum = prepare_muon(gradient, state["momentum"], config)
        return finish_muon(matrix, config), {"momentum": momentum}


def prepare_muon(gradient: Any, momentum: Any, config: OptimizerConfig) -> tuple[Any, Any]:
    """Elementwise state update and normalization; may run entirely on CPU.

    Return the normalized orthogonalization input in its original matrix shape,
    in the explicitly configured precision, and the new FP32 momentum. Neither
    authoritative input is mutated; Nesterov sends the combined direction.
    """
    import torch

    with torch.no_grad():
        if config.kind != "muon" or gradient.ndim < 2:
            raise ValueError("Muon requires complete matrices")
        gradient = gradient.float()
        momentum = momentum * config.momentum + gradient * (1 - config.momentum)
        direction = (gradient * (1 - config.momentum) + momentum * config.momentum
                     if config.nesterov else momentum)
        transpose = direction.shape[-2] > direction.shape[-1]
        matrix = direction.transpose(-2, -1) if transpose else direction
        # Squaring a finite FP32 matrix directly can overflow (or underflow)
        # during norm reduction. Scale by max-abs first; every nonzero matrix
        # now has entries <= 1 and a Frobenius norm >= 1. Zero stays zero.
        largest = matrix.abs().amax(dim=(-2, -1), keepdim=True)
        safe_scale = torch.where(largest > 0, largest, torch.ones_like(largest))
        matrix = matrix / safe_scale
        matrix = matrix / matrix.norm(dim=(-2, -1), keepdim=True).clamp_min(config.eps)
        matrix = matrix.to(getattr(torch, config.orthogonal_dtype))
        return (matrix.transpose(-2, -1) if transpose else matrix), momentum


def finish_muon(normalized: Any, config: OptimizerConfig) -> Any:
    """Only Newton--Schulz and shape scaling; never transfers optimizer state."""
    import torch

    with torch.no_grad():
        if config.kind != "muon" or normalized.ndim < 2:
            raise ValueError("Muon requires complete matrices")
        if normalized.dtype != getattr(torch, config.orthogonal_dtype):
            raise ValueError("Muon input precision differs from its configuration")
        transpose = normalized.shape[-2] > normalized.shape[-1]
        matrix = normalized.transpose(-2, -1) if transpose else normalized
        for _ in range(config.ns_steps):
            gram = matrix @ matrix.transpose(-2, -1)
            polynomial = -4.775 * gram + 2.0315 * (gram @ gram)
            matrix = 3.4445 * matrix + polynomial @ matrix
        if transpose:
            matrix = matrix.transpose(-2, -1)
        shape_scale = math.sqrt(max(1.0, normalized.shape[-2] / normalized.shape[-1]))
        return matrix.float() * shape_scale
