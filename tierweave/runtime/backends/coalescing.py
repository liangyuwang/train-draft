"""Prepare native batch capability evidence for the runtime's process-group routes."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import Any, Mapping

from ...communication.backends.coalescing import coalescing_manager
from ...communication.backends.nccl import (
    _nccl_version, coalescing_group_error, coalescing_library_error, cuda_available,
)
from .placement import parse_device, resolve_device


@dataclass(frozen=True)
class CoalescingCapability:
    """Pickle-friendly local evidence; the signature contains local identities.

    Ranks negotiate ``supported``, not equality of these local signatures.
    A signature is compared only against the same rank's frozen setup evidence.
    """

    supported: bool
    reason: str
    signature: tuple[Any, ...] = ()
    compatibility: tuple[Any, ...] = ()

    @cached_property
    def routes(self) -> Mapping[str, Any]:
        return MappingProxyType({entry[0]: entry for entry in self.signature[5]}
                                if len(self.signature) > 5 else {})

    def __reduce__(self) -> Any:
        # Runtime indexes are derived; serialize only the original evidence.
        return type(self), (self.supported, self.reason, self.signature, self.compatibility)


def probe_coalescing_capability(groups: Any, device: Any) -> CoalescingCapability:
    """Check the PyTorch 2.x private API and actual local NCCL routes.

    The adapter supports the homogeneous manager protocol present since 2.5.
    A future major version must be reviewed explicitly. Grouping on a single
    communicator does not require NCCL 2.26's independent-queue launch policy.
    No collective is issued and no process group is created by this probe.
    """
    try:
        import torch
        import torch.distributed as dist

        selected = parse_device(torch, device)
        version = str(torch.__version__)
        prefix = (version, str(selected))
        if selected.type != "cuda":
            return CoalescingCapability(False, "Collective coalescing requires CUDA/NCCL", prefix)
        if not cuda_available(torch) or not dist.is_available() or not dist.is_initialized():
            return CoalescingCapability(False, "CUDA distributed communication is not initialized", prefix)
        if selected.index is None:
            selected = resolve_device(torch, selected)
        if getattr(groups, "_closed", False):
            return CoalescingCapability(False, "Process groups are closed", prefix)
        nccl = _nccl_version(torch)
        manager = coalescing_manager(dist)
        token_provider = getattr(groups, "route_token", None)
        token = None
        if callable(token_provider):
            token = (token_provider(), version, str(selected), nccl, manager, dist.get_backend)
            cache = getattr(groups, "_coalescing_probe_cache", {})
            previous = cache.get(str(selected))
            if previous is not None and previous[0] == token:
                return previous[1]
        unsupported = coalescing_library_error(version, nccl, manager)
        if unsupported is not None:
            return CoalescingCapability(False, unsupported, prefix)
        routes = []
        for name, spec in sorted(groups.specs.items()):
            if groups.rank not in spec.ranks:
                continue
            handle = groups.handles[name]
            backend = str(dist.get_backend(handle)).lower()
            unsupported = coalescing_group_error(backend, handle)
            if unsupported is not None:
                return CoalescingCapability(False, unsupported, prefix)
            routes.append((name, tuple(spec.ranks), backend, id(handle)))
        if not routes:
            return CoalescingCapability(False, "No local NCCL process groups are available", prefix)
        signature = (version, str(selected), nccl, id(manager), groups.rank, tuple(routes))
        result = CoalescingCapability(True, "Homogeneous NCCL collective batching is available", signature,
                                      ("nccl-collective-batch-v1", version, nccl))
        if token is not None:
            if len(cache) >= 8:
                cache.clear()
            cache[str(selected)] = (token, result)
            groups._coalescing_probe_cache = cache
        return result
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as error:
        return CoalescingCapability(False, f"Cannot verify collective coalescing support: {error}")
