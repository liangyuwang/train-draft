"""Native model kernel placement and immutable CUDA architecture information."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Callable


def kernel_device(torch: Any, value: Any) -> Any:
    """Check explicit kernel placement before consulting the native runtime."""
    device = torch.device(value)
    if isinstance(value, str) and ":" in value and str(device) != value:
        raise ValueError("Kernel device index cannot be represented by PyTorch")
    if isinstance(value, int) and device.index != value:
        raise ValueError("Kernel device index cannot be represented by PyTorch")
    return device


@lru_cache(maxsize=128)
def _architecture(probe: Callable, index: int) -> tuple[int, int]:
    # A concrete device's architecture is fixed for the native runtime's lifetime.
    # A different provider or ordinal gets a new entry. Never retain tensors,
    # streams, contexts or module instances, and never cache failed probes.
    return probe(index)


def device_capability(torch: Any, device: Any = None) -> tuple[int, int]:
    """Use the actual operand's ordinal. Ambient selection remains dynamic."""
    probe = torch.cuda.get_device_capability
    if device is None:
        return probe()
    if device.index is None or device.type != "cuda":
        return probe(device)
    return _architecture(probe, device.index)
