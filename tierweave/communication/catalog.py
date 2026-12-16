"""Inert registration storage; implementations never import the loading facade."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Collection, Sequence

from .contracts import CommunicationBackend, CommunicationImplementation


@dataclass(frozen=True)
class CommunicationRegistration:
    info: CommunicationImplementation
    execute: Callable[..., Any]


_implementations: dict[str, CommunicationRegistration] = {}
_defaults: dict[tuple[str, str], str] = {}
_backends: dict[tuple[str, str], CommunicationBackend] = {}
_semantics: dict[str, str] = {}


def register_communication_backend(info: CommunicationBackend) -> None:
    if not isinstance(info, CommunicationBackend):
        raise TypeError("Expected CommunicationBackend")
    key = (info.provider, info.name)
    if key in _backends:
        raise ValueError(f"Communication backend {key!r} is already registered")
    _backends[key] = info


def register_communication_implementation(info: CommunicationImplementation, execute: Callable[..., Any],
                                        *, default: bool = False) -> CommunicationRegistration:
    if not isinstance(info, CommunicationImplementation) or not callable(execute):
        raise TypeError("Registration requires implementation metadata and an executable")
    if type(default) is not bool:
        raise TypeError("default must be a bool")
    if info.name in _implementations:
        raise ValueError(f"Communication implementation {info.name!r} is already registered")
    if info.operation in _semantics and _semantics[info.operation] != info.semantics:
        raise ValueError("Implementations of one communication operation must preserve its semantic identity")
    keys = {(info.operation, item.backend) for item in info.conditions}
    if default and any(key in _defaults for key in keys):
        raise ValueError("A default implementation is already registered for this operation/backend")
    registration = CommunicationRegistration(info, execute)
    _implementations[info.name] = registration
    _semantics[info.operation] = info.semantics
    if default:
        _defaults.update(dict.fromkeys(keys, info.name))
    return registration


def get_communication_implementation(name: str) -> CommunicationImplementation:
    try:
        return _implementations[name].info
    except KeyError as error:
        raise ValueError(f"Unknown communication implementation {name!r}") from error


def resolve_registered_implementation(operation: str, backend: str, *, name: str | None = None,
                                       topology: str = "unknown", group_size: int | None = None
                                       ) -> CommunicationRegistration:
    selected = name if name is not None else _defaults.get((operation, backend))
    if selected not in _implementations:
        raise ValueError(f"No registered communication implementation for {operation!r} on {backend!r}: {selected!r}")
    registration = _implementations[selected]
    if registration.info.operation != operation:
        raise ValueError(f"Implementation {selected!r} implements {registration.info.operation!r}, not {operation!r}")
    if not any(item.matches_group(backend, topology, group_size) for item in registration.info.conditions):
        raise ValueError(f"Communication implementation {selected!r} does not support the selected backend/topology/group")
    return registration


def list_communication_implementations(*, operation: str | None = None, backend: str | None = None,
                                      **request: Any) -> tuple[CommunicationImplementation, ...]:
    values = []
    for registration in _implementations.values():
        info = registration.info
        if operation is not None and info.operation != operation:
            continue
        if backend is not None and not any(item.backend == backend for item in info.conditions):
            continue
        if request:
            if backend is None:
                raise ValueError("A concrete request filter requires backend")
            if not info.supports(backend=backend, **request):
                continue
        values.append(info)
    return tuple(sorted(values, key=lambda value: (value.operation, value.name)))


def list_communication_backends() -> tuple[CommunicationBackend, ...]:
    return tuple(_backends[key] for key in sorted(_backends))


def default_operations(backend: str, *, provider: str = "torch.distributed") -> tuple[str, ...]:
    return tuple(sorted(operation for (operation, selected), name in _defaults.items()
                        if selected == backend and _implementations[name].info.provider == provider))


def default_implementations(operations: Sequence[str], *, backends: Collection[str]) -> dict[tuple[str, str], str]:
    """Snapshot operation/backend defaults before any rank binds its local groups."""
    return {(operation, backend): name for (operation, backend), name in _defaults.items()
            if operation in operations and backend in backends}


__all__ = ("CommunicationRegistration", "register_communication_backend", "register_communication_implementation",
           "get_communication_implementation", "resolve_registered_implementation",
           "list_communication_implementations", "list_communication_backends")
