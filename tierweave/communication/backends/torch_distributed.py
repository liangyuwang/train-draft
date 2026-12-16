"""PyTorch transport selection, placement and caller-owned group creation.

describe_group_backend/default_group_backend inspect fixed builtin metadata;
group_device resolves a concrete device only during component construction.
Availability probes and native group operations remain explicit.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Callable, Sequence

from ...core.communication import GroupSpec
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


def validate_process_group(group: GroupSpec, process_group: Any, *, before: str) -> Any:
    """Resolve WORLD and check the declared rank order, membership and transport."""
    dist = distributed()
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError(f"Initialize torch.distributed before {before}")
    handle = dist.group.WORLD if process_group is None else process_group
    if handle is dist.GroupMember.NON_GROUP_MEMBER:
        raise ValueError("This rank is not a member of the module group")
    members = tuple(dist.get_process_group_ranks(handle))
    if members != group.ranks or dist.get_rank() not in members:
        raise ValueError("Native process-group membership/order must match the declared GroupSpec")
    describe_group_backend(dist.get_backend(handle))
    return handle


def prepare_group_guard(handle: Any, revalidate: Callable[[], Any], *, local_rank: int | None = None,
                        owner: str = "component") -> Callable[[], Any]:
    """Guard an already validated group. Only native membership is immutable."""
    dist = distributed()
    native_type = getattr(dist, "ProcessGroup", None)
    if not isinstance(native_type, type) or not isinstance(handle, native_type):
        return revalidate
    world = dist.group.WORLD
    if local_rank is None:
        local_rank = dist.get_rank(handle)

    def check() -> Any:
        if not dist.is_initialized() or dist.group.WORLD is not world:
            raise RuntimeError(f"Parallel process-group lifecycle changed; rebuild the {owner}")
        if local_rank < 0 or dist.get_rank(handle) != local_rank:
            raise ValueError("This rank is no longer a member of the bound process group")
        return handle

    return check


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
           "require_nccl_device", "distributed", "validate_process_group", "prepare_group_guard",
           "validate_group_backend", "create_group", "destroy_group", "probe_backend")
