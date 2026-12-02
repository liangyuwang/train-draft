"""Compatible optimizer settings; algorithms validate their own extensions."""
from __future__ import annotations

from dataclasses import dataclass
import math

from ..precision_contracts import DEFAULT_MUON_ORTHOGONAL_DTYPE
from .catalog import find_algorithm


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
            raise ValueError("Optimizer orthogonal_dtype must be float32 or bfloat16")
        find_algorithm(self.kind).validate_config(self)
