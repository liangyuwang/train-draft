"""Borrowed PyTorch transport access and explicitly caller-owned group creation."""
from __future__ import annotations

from typing import Any, Sequence

from ..contracts import CommunicationBackend
from ..catalog import register_communication_backend


for _name, _devices in (("nccl", ("cuda",)), ("gloo", ("cpu",))):
    register_communication_backend(CommunicationBackend(
        _name, "torch.distributed", _devices, ("torch>=2.5",),
        ("Caller initializes the distributed world and explicitly owns created subgroup handles.",)))


def distributed(dist_module: Any = None) -> Any:
    if dist_module is not None:
        return dist_module
    import torch.distributed as dist
    return dist


def validate_group_backend(backend: str, *, dist_module: Any = None) -> str:
    """Check a transport selection before callers start creating any groups."""
    if not isinstance(backend, str) or backend.lower() not in ("nccl", "gloo"):
        raise ValueError(f"Unsupported PyTorch communication backend {backend!r}")
    selected = backend.lower()
    available = getattr(distributed(dist_module), f"is_{selected}_available", None)
    if callable(available) and not available():
        raise RuntimeError(f"Selected PyTorch communication backend {selected!r} is unavailable")
    return selected


def create_group(*, ranks: Sequence[int], backend: str, timeout: Any = None, dist_module: Any = None) -> Any:
    dist = distributed(dist_module)
    kwargs = {"ranks": list(ranks), "backend": backend}
    if timeout is not None:
        kwargs["timeout"] = timeout
    return dist.new_group(**kwargs)


def destroy_group(group: Any, *, dist_module: Any = None) -> None:
    distributed(dist_module).destroy_process_group(group)


def probe_backend(backend: str, *, dist_module: Any = None) -> dict[str, Any]:
    """Explicit availability query; metadata listing never calls this function."""
    dist = distributed(dist_module)
    if backend not in ("nccl", "gloo"):
        raise ValueError(f"Unknown PyTorch transport {backend!r}")
    available = bool(dist.is_available() and getattr(dist, f"is_{backend}_available")())
    import torch
    version = None
    if available and backend == "nccl":
        try:
            version = torch.cuda.nccl.version()
        except (AttributeError, RuntimeError):
            pass
    return {"provider": "torch.distributed", "backend": backend, "available": available,
            "torch_version": torch.__version__, "library_version": version}


__all__ = ("distributed", "validate_group_backend", "create_group", "destroy_group", "probe_backend")
