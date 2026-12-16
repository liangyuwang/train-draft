"""Metadata-first catalogue facade; builtin loading has no native side effects."""
from __future__ import annotations

from typing import Any, Collection, Sequence

from . import catalog
from .catalog import CommunicationRegistration
from .contracts import CommunicationBackend, CommunicationImplementation

_loaded = False


def _ensure_builtins() -> None:
    global _loaded
    if not _loaded:
        from .backends import torch_distributed
        from .collectives import (
            all_reduce, reduce, all_gather, reduce_scatter, all_to_all,
            broadcast, p2p, barrier, coalesced, moe_routing,
        )
        _loaded = True


def register_communication_backend(info: CommunicationBackend) -> None:
    _ensure_builtins()
    catalog.register_communication_backend(info)


def register_communication_implementation(info: CommunicationImplementation, execute: Any, *, default: bool = False) -> None:
    _ensure_builtins()
    catalog.register_communication_implementation(info, execute, default=default)


def get_communication_implementation(name: str) -> CommunicationImplementation:
    _ensure_builtins()
    return catalog.get_communication_implementation(name)


def resolve_communication_implementation(operation: str, backend: str, *, name: str | None = None,
                                       topology: str = "unknown", group_size: int | None = None
                                       ) -> CommunicationRegistration:
    _ensure_builtins()
    return catalog.resolve_registered_implementation(operation, backend, name=name,
                                                     topology=topology, group_size=group_size)


def list_communication_implementations(*, operation: str | None = None, backend: str | None = None,
                                      **request: Any) -> tuple[CommunicationImplementation, ...]:
    _ensure_builtins()
    return catalog.list_communication_implementations(operation=operation, backend=backend, **request)


def list_communication_backends() -> tuple[CommunicationBackend, ...]:
    _ensure_builtins()
    return catalog.list_communication_backends()


def default_operations(backend: str, *, provider: str = "torch.distributed") -> tuple[str, ...]:
    _ensure_builtins()
    return catalog.default_operations(backend, provider=provider)


def default_implementations(operations: Sequence[str], *,
                            backends: Collection[str]) -> dict[tuple[str, str], str]:
    _ensure_builtins()
    return catalog.default_implementations(operations, backends=backends)


__all__ = ("CommunicationRegistration", "register_communication_backend", "register_communication_implementation",
           "get_communication_implementation", "resolve_communication_implementation",
           "list_communication_implementations", "list_communication_backends")
