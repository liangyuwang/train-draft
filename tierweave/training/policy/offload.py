"""Declare block component placement before planning or tensor allocation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .options import offload_option_default, validate_offload_options


@dataclass(frozen=True, kw_only=True)
class OffloadPolicy:
    """Which parameter components use CPU storage or offload transfers.

    Master weights and optimizer state independently select owner CPU/device
    storage. Streamed compute weights require CPU master weights. ``grad``
    selects CPU accumulation; gradient dtype belongs to PrecisionPolicy and
    CPU gradients require FP32. Apply both through BlockConfig.
    """

    master_weight: bool = offload_option_default("master_weight")
    weight: bool = offload_option_default("weight")
    grad: bool = offload_option_default("grad")
    optim_state: bool = offload_option_default("optim_state")
    gradient_reduction_device: str | None = offload_option_default("gradient_reduction_device")

    def __post_init__(self) -> None:
        validate_offload_options({
            "master_weight": self.master_weight, "weight": self.weight,
            "grad": self.grad, "optim_state": self.optim_state,
            "gradient_reduction_device": self.gradient_reduction_device,
        })

    @classmethod
    def from_components(cls, components: Sequence[str]) -> OffloadPolicy:
        """Parse a complete offload selection; absent components are not added."""
        if isinstance(components, (str, bytes)) or not isinstance(components, Sequence):
            raise TypeError("Offload choices must be a list of component names, not a mode string")
        if any(not isinstance(name, str) for name in components):
            raise TypeError("Offload component names must be strings")
        selected = set(components)
        if len(selected) != len(components):
            raise ValueError("Offload component names must be unique")
        unknown = selected - {"master_weight", "weight", "grad", "optim_state"}
        if unknown:
            raise ValueError(f"Unknown offload components: {sorted(unknown)}")
        return cls(master_weight="master_weight" in selected, weight="weight" in selected,
                   grad="grad" in selected, optim_state="optim_state" in selected)


__all__ = ["OffloadPolicy"]
