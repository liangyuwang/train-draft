"""Native completion operations for tasks borrowing external CUDA streams.

Adapters retain the streams and decide whether a phase needs failure cleanup.
Successful joins enqueue dependencies on the task's current stream before the
runtime records its completion event.
"""
from __future__ import annotations

from typing import Any


def require_external_stream(stream: Any, name: str) -> None:
    """Check the stream type when binding an external implementation."""
    import torch

    if not isinstance(stream, torch.cuda.Stream):
        raise TypeError(f"{name} must be an explicit CUDA stream")


def validate_stream_devices(device: Any, streams: tuple[Any, ...], owner: str) -> None:
    """Check the current task binding before each external launch."""
    if getattr(device, "type", None) != "cuda" or any(stream.device != device for stream in streams):
        raise ValueError(f"{owner} streams must use the CUDA task backend's device")


def join_streams(device: Any, streams: tuple[Any, ...]) -> None:
    """Join already validated auxiliary streams without a host wait."""
    import torch

    current = torch.cuda.current_stream(device)
    for stream in streams:
        current.wait_stream(stream)


def drain_failed_device(device: Any) -> None:
    """Drain work a failed external launch may have left on undisclosed streams."""
    import torch

    torch.cuda.synchronize(device)
