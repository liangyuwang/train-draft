"""Native model kernel placement and immutable CUDA architecture information."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Callable


def kernel_device(torch: Any, value: Any) -> Any:
    """Check explicit kernel placement before consulting the native runtime."""
    device = torch.device(value)
    if ((device.index is not None and device.index < 0)
            or (isinstance(value, str) and ":" in value and str(device) != value)
            or (isinstance(value, int) and device.index != value)):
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


@contextmanager
def module_initialization(torch: Any, target: Any = None):
    """Isolate model construction on CPU and any explicitly selected parallel device."""
    devices = [target.index] if target is not None and target.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.device("cpu"):
        yield


def complete_before_release(stack: Any, torch: Any, target: Any) -> None:
    """Register completion after borrowed native resources, so it runs before cleanup."""
    if target.type == "cuda":
        stack.callback(torch.cuda.synchronize, target)
