"""Validated engine scheduling controls; no engine or store imports."""
from __future__ import annotations
from dataclasses import dataclass
from .options import engine_option_default, validate_engine_options


@dataclass(frozen=True)
class EngineConfig:
    prefetch_depth: int = engine_option_default("prefetch_depth")
    optimizer_window: int = engine_option_default("optimizer_window")
    check_finite: bool = engine_option_default("check_finite")
    max_grad_norm: float | None = engine_option_default("max_grad_norm")
    max_retained_bytes: int | None = engine_option_default("max_retained_bytes")
    grad_transfer_window: int = engine_option_default("grad_transfer_window")
    coalescing_mode: str = engine_option_default("coalescing_mode")
    coalescing_max_ops: int = engine_option_default("coalescing_max_ops")
    coalescing_max_bytes: int = engine_option_default("coalescing_max_bytes")
    max_sharded_weight_bytes: int | None = engine_option_default("max_sharded_weight_bytes")

    def __post_init__(self) -> None:
        values = validate_engine_options({
            "prefetch_depth": self.prefetch_depth,
            "optimizer_window": self.optimizer_window,
            "check_finite": self.check_finite,
            "max_grad_norm": self.max_grad_norm,
            "max_retained_bytes": self.max_retained_bytes,
            "grad_transfer_window": self.grad_transfer_window,
            "coalescing_mode": self.coalescing_mode,
            "coalescing_max_ops": self.coalescing_max_ops,
            "coalescing_max_bytes": self.coalescing_max_bytes,
            "max_sharded_weight_bytes": self.max_sharded_weight_bytes,
        })
        for name, value in values.items():
            object.__setattr__(self, name, value)


__all__ = ('EngineConfig',)
