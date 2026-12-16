"""PyTorch transport selection, placement and caller-owned group creation.

describe_group_backend/default_group_backend inspect fixed builtin metadata;
group_device resolves a concrete device only during component construction.
Availability probes and native group operations remain explicit.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Sequence

from ..contracts import CommunicationBackend
from ..catalog import register_communication_backend


GROUP_BACKENDS = MappingProxyType({
    name: CommunicationBackend(
        name, "torch.distributed", devices, ("torch>=2.5",),
        ("Caller initializes the distributed world and explicitly owns created subgroup handles.",))
    for name, devices in (("nccl", ("cuda",)), ("gloo", ("cpu",)))
})
_DEFAULT_GROUP_BACKENDS = MappingProxyType({
    device: info.name for info in GROUP_BACKENDS.values() for device in info.devices
})
for _info in GROUP_BACKENDS.values():
    register_communication_backend(_info)


def describe_group_backend(backend: str) -> CommunicationBackend:
    """Validate supported group metadata without importing or probing PyTorch.

    This is the builtin adapter's support table, shared with its catalogue
    registrations. Registering unrelated metadata does not enable a new native
    transport implementation. Runtime group lifetime checks remain with callers.
    """
    if not isinstance(backend, str) or backend not in GROUP_BACKENDS:
        raise ValueError(f"Unsupported PyTorch communication backend {backend!r}")
    return GROUP_BACKENDS[backend]


def default_group_backend(device_type: str) -> str:
    """Return the declared builtin transport for a metadata-only device type."""
    if not isinstance(device_type, str) or device_type not in _DEFAULT_GROUP_BACKENDS:
        raise ValueError(f"No default PyTorch communication backend for device {device_type!r}")
    return _DEFAULT_GROUP_BACKENDS[device_type]


def group_device(backend: str, *, torch_module: Any = None) -> Any:
    """Resolve the builtin group's placement once at construction, without I/O.

    CPU placement does not inspect CUDA. Accelerator placement uses the current
    explicitly selected device; this helper never changes it or creates groups.
    """
    info = describe_group_backend(backend)
    if len(info.devices) != 1:
        raise ValueError("Group placement requires one declared execution device")
    if torch_module is None:
        import torch as torch_module
    device_type = info.devices[0]
    if device_type == "cpu":
        return torch_module.device(device_type)
    index = getattr(torch_module, device_type).current_device()
    return torch_module.device(device_type, index)


def transport_device(handle: Any, backend: str, endpoint: Any) -> Any:
    """Place transport scratch separately from the owner's tensor storage."""
    devices = describe_group_backend(backend).devices
    if devices == ("cpu",):
        return "cpu"
    if endpoint.type not in devices or endpoint.index is None:
        raise ValueError(f"{backend.upper()} transport requires an explicit {devices[0].upper()} device")
    bound = getattr(handle, "bound_device_id", None)
    if bound is not None and bound != endpoint:
        raise ValueError("Transport and endpoint must use the same bound device")
    return endpoint


def require_nccl_device(handle: Any, owner: str) -> Any:
    """Bind an NCCL-only integration to the selected local accelerator."""
    if distributed().get_backend(handle) != "nccl":
        raise ValueError(f"{owner} require an NCCL process group")
    return transport_device(handle, "nccl", group_device("nccl"))


def distributed(dist_module: Any = None) -> Any:
    if dist_module is not None:
        return dist_module
    import torch.distributed as dist
    return dist


def validate_group_backend(backend: str, *, dist_module: Any = None) -> str:
    """Check a transport selection before callers start creating any groups."""
    selected = describe_group_backend(backend.lower() if isinstance(backend, str) else backend).name
    available = getattr(distributed(dist_module), f"is_{selected}_available", None)
    if callable(available) and not available():
        raise RuntimeError(f"Selected PyTorch communication backend {selected!r} is unavailable")
    return selected


def create_group(*, ranks: Sequence[int], backend: str, timeout: Any = None, dist_module: Any = None,
                 local_synchronization: bool = False) -> Any:
    dist = distributed(dist_module)
    kwargs = {"ranks": list(ranks), "backend": backend}
    if timeout is not None:
        kwargs["timeout"] = timeout
    if local_synchronization:
        kwargs["use_local_synchronization"] = True
    return dist.new_group(**kwargs)


def destroy_group(group: Any, *, dist_module: Any = None) -> None:
    distributed(dist_module).destroy_process_group(group)


def probe_backend(backend: str, *, dist_module: Any = None) -> dict[str, Any]:
    """Explicit availability query; metadata listing never calls this function."""
    dist = distributed(dist_module)
    backend = describe_group_backend(backend).name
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


__all__ = ("describe_group_backend", "default_group_backend", "group_device", "transport_device",
           "require_nccl_device", "distributed",
           "validate_group_backend", "create_group", "destroy_group", "probe_backend")
