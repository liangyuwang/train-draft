"""Parse explicit Torch ordinals without probing a device or losing its identity."""
from __future__ import annotations

from typing import Any


def resolve_device(torch: Any, value: Any, *, execution: bool = False) -> Any:
    """Validate the requested ordinal before using Torch's narrowed device.

    Explicit metadata is valid on hosts without CUDA. Only an unqualified
    CUDA request needs the current device. Check inventory at execution setup.
    """
    if isinstance(value, bool):
        raise TypeError("A device index cannot be bool")
    if isinstance(value, int):
        if value < 0:
            raise ValueError("A device index must be nonnegative")
        value = f"cuda:{value}"
    # Torch narrows some explicit ordinals to another index or even None.
    # Keep the original spelling until the conversion has been checked.
    ordinal = value.partition(":")[2] if isinstance(value, str) else ""
    device = torch.device(value)
    if ordinal and ordinal != str(device.index):
        raise ValueError("Device index cannot be represented by PyTorch")
    if device.index is not None and device.index < 0:
        raise ValueError("A device index must be nonnegative")
    if device.type == "cuda":
        if execution and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use an existing CUDA-enabled environment")
        if device.index is None:
            index = torch.cuda.current_device()
            device = torch.device("cuda", index)
            if device.index != index:
                raise ValueError("Current CUDA index cannot be represented by PyTorch")
        if execution and device.index >= torch.cuda.device_count():
            raise ValueError("CUDA device index is out of range")
    return device
