"""Runtime setup evidence and process-local device execution ownership.

NCCL-specific checks live in communication.backends.nccl. This compatibility
entry point owns the setup evidence lifetime used by existing runtime callers.
"""
from __future__ import annotations

from threading import Lock
from typing import Any

from ..communication.backends.nccl import CommunicationCapability, _nccl_version
from ..communication.backends.nccl import prepare_nccl_environment as _prepare_nccl_environment


_prepared: CommunicationCapability | None = None
_device_lock = Lock()
_device_owners: dict[int, Any] = {}


def prepare_nccl_environment() -> CommunicationCapability:
    """Record backend preparation before any NCCL communicator is initialized."""
    global _prepared
    result = _prepare_nccl_environment(_prepared)
    if result.supported:
        _prepared = result
    return result


def claim_device(index: int, owner: Any) -> None:
    """Prevent two framework backends from interleaving submissions on one GPU."""
    with _device_lock:
        current = _device_owners.get(index)
        if current is not None and current is not owner:
            raise RuntimeError("Another backend is executing on this CUDA device")
        _device_owners[index] = owner


def release_device(index: int, owner: Any) -> None:
    with _device_lock:
        if _device_owners.get(index) is owner:
            del _device_owners[index]
