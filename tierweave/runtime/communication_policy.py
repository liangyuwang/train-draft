"""Setup-time evidence for safe NCCL queue concurrency; no eager torch imports."""
from __future__ import annotations

from dataclasses import dataclass
import os
from threading import Lock
from typing import Any


@dataclass(frozen=True)
class CommunicationCapability:
    """Pickle-friendly local evidence, negotiated before graph certification.

    ``supported`` means independent queues may be submitted safely. It does
    not promise concurrent hardware execution or a throughput improvement.
    """

    supported: bool
    reason: str
    nccl_version: tuple[int, int, int] | None = None
    initialization: str = "unknown"


_prepared: CommunicationCapability | None = None
_device_lock = Lock()
_device_owners: dict[int, Any] = {}


def _nccl_version(torch: Any) -> tuple[int, int, int] | None:
    try:
        value = torch.cuda.nccl.version()
    except (AttributeError, RuntimeError, TypeError):
        return None
    if isinstance(value, tuple) and len(value) == 3 and all(type(part) is int for part in value):
        return value
    # NCCL_VERSION_CODE uses MAJOR*10000 + MINOR*100 + PATCH since NCCL 2.9.
    if type(value) is int and value >= 10000:
        return value // 10000, value % 10000 // 100, value % 100
    return None


def prepare_nccl_environment() -> CommunicationCapability:
    """Prepare automatic ordering BEFORE initializing any NCCL communicator.

    Repository entry points call this before ``dist.init_process_group``.
    Calling it after distributed initialization never changes the environment:
    NCCL may already have cached its parameters, so unknown setups fall back.
    External libraries must likewise not initialize NCCL before this hook.
    """
    global _prepared
    import torch
    import torch.distributed as dist

    version = _nccl_version(torch)
    setting = os.environ.get("NCCL_LAUNCH_ORDER_IMPLICIT")
    if _prepared is not None and _prepared.supported:
        if setting == "1" and version == _prepared.nccl_version:
            return _prepared
        return CommunicationCapability(False, "NCCL configuration changed after preparation", version)
    if dist.is_initialized():
        return CommunicationCapability(False, "NCCL initialization settings were not established by the runtime", version)
    if version is None or version < (2, 26, 0):
        return CommunicationCapability(False, "Loaded NCCL does not support implicit launch ordering", version)
    if setting not in (None, "1"):
        return CommunicationCapability(False, "NCCL implicit ordering was explicitly disabled or unrecognized", version)
    os.environ.setdefault("NCCL_LAUNCH_ORDER_IMPLICIT", "1")
    _prepared = CommunicationCapability(True, "Implicit ordering configured before distributed initialization",
                                        version, "before_distributed_init")
    return _prepared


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
