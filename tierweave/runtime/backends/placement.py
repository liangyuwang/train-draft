"""Parse device ordinals losslessly and prepare device-bound transfers."""
from __future__ import annotations

from contextlib import nullcontext
from functools import partial
from typing import Any, Callable


def parse_device(torch: Any, value: Any) -> Any:
    """Reject lossy ordinals before selecting or probing a device."""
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
    index = getattr(device, "index", None)
    if ordinal and ordinal != str(index):
        raise ValueError("Device index cannot be represented by PyTorch")
    if index is not None and index < 0:
        raise ValueError("A device index must be nonnegative")
    return device


def resolve_device(torch: Any, value: Any, *, execution: bool = False) -> Any:
    """Only an unspecified CUDA ordinal or live execution needs native queries."""
    device = parse_device(torch, value)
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


def prepare_transfer(torch: Any, device: Any) -> tuple[Callable, Callable]:
    """Bind the device scope once and capture the caller's stream per transfer."""
    if device.type == "cpu":
        return nullcontext, lambda: None
    if device.type != "cuda":
        raise ValueError("Transfers require a CPU or CUDA device")

    def current_completion():
        return torch.cuda.current_stream(device).synchronize

    scope = partial(torch.cuda.device, device)
    with scope():
        current_completion()
    return scope, current_completion
