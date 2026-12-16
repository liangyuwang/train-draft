"""NCCL version and initialization evidence for independent communication queues.

This adapter is lazy and does not initialize distributed state. The caller owns
its previous setup evidence and decides when the bound execution may use it.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import inspect
import os
import re
from threading import local
from typing import Any, Callable, Iterator


# Synchronous checks never suspend. A copied Python context must not carry
# a device reading into a later admission or a worker thread.
_readings = local()


@contextmanager
def communication_validation(*, reuse: bool = False) -> Iterator[None]:
    """Share two lazy native readings within one synchronous local check.

    Only graph validation nested in preflight reuses the enclosing check.
    End preflight before collective agreement. Execution takes fresh readings.
    Environment, group lifecycle, routes and native hooks stay live throughout.
    """
    previous = getattr(_readings, "current", None)
    if reuse and previous is not None:
        yield
        return
    _readings.current = {}
    try:
        yield
    finally:
        _readings.current = previous


def _read(name: str, probe: Callable[[], Any]) -> Any:
    readings = getattr(_readings, "current", None)
    if readings is None:
        return probe()
    previous = readings.get(name)
    if previous is not None and previous[0] is probe:
        return previous[1]
    value = probe()
    readings[name] = (probe, value)
    return value


def cuda_available(torch: Any) -> bool:
    return _read("cuda", torch.cuda.is_available)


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


def _nccl_version(torch: Any) -> tuple[int, int, int] | None:
    try:
        value = _read("nccl", torch.cuda.nccl.version)
    except (AttributeError, RuntimeError, TypeError):
        return None
    if isinstance(value, tuple) and len(value) == 3 and all(type(part) is int for part in value):
        return value
    # NCCL_VERSION_CODE uses MAJOR*10000 + MINOR*100 + PATCH since NCCL 2.9.
    if type(value) is int and value >= 10000:
        return value // 10000, value % 10000 // 100, value % 100
    return None


def coalescing_library_error(version: str, nccl: tuple[int, int, int] | None, manager: Any) -> str | None:
    """Explain an unsupported loaded-library protocol without submitting work."""
    if nccl is None or nccl < (2, 2, 0):
        return "Loaded NCCL does not provide collective grouping"
    version_match = re.match(r"^(\d+)\.(\d+)", version)
    if version_match is None or int(version_match[1]) != 2 or int(version_match[2]) < 5:
        return "Collective coalescing requires the supported PyTorch 2.x API (2.5+)"
    if not callable(manager) or not {"group", "device", "async_ops"}.issubset(inspect.signature(manager).parameters):
        return "PyTorch collective manager has an unsupported interface"
    return None


def coalescing_group_error(backend: str, handle: Any) -> str | None:
    """Inspect one borrowed native group; the caller owns its setup cache."""
    if backend != "nccl":
        return "Device process groups are not uniformly NCCL"
    if any(not callable(getattr(handle, method, None)) for method in (
        "_start_coalescing", "_end_coalescing", "allreduce_coalesced",
    )):
        return "NCCL process group lacks collective coalescing hooks"
    return None


def prepare_nccl_environment(previous: CommunicationCapability | None = None) -> CommunicationCapability:
    """Prepare automatic ordering BEFORE initializing any NCCL communicator.

    Repository entry points call this before ``dist.init_process_group``.
    Calling it after distributed initialization never changes the environment:
    NCCL may already have cached its parameters, so unknown setups fall back.
    External libraries must likewise not initialize NCCL before this hook.
    """
    import torch
    import torch.distributed as dist

    version = _nccl_version(torch)
    setting = os.environ.get("NCCL_LAUNCH_ORDER_IMPLICIT")
    if previous is not None and previous.supported:
        if setting == "1" and version == previous.nccl_version:
            return previous
        return CommunicationCapability(False, "NCCL configuration changed after preparation", version)
    if dist.is_initialized():
        return CommunicationCapability(False, "NCCL initialization settings were not established by the runtime", version)
    if version is None or version < (2, 26, 0):
        return CommunicationCapability(False, "Loaded NCCL does not support implicit launch ordering", version)
    if setting not in (None, "1"):
        return CommunicationCapability(False, "NCCL implicit ordering was explicitly disabled or unrecognized", version)
    os.environ.setdefault("NCCL_LAUNCH_ORDER_IMPLICIT", "1")
    return CommunicationCapability(True, "Implicit ordering configured before distributed initialization",
                                   version, "before_distributed_init")


__all__ = ("CommunicationCapability", "prepare_nccl_environment", "communication_validation", "cuda_available",
           "coalescing_library_error", "coalescing_group_error")
