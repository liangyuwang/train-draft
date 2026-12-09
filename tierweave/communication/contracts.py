"""Immutable communication declarations, independent of native libraries.

Conditions are correlated recipes, not independent Cartesian dtype/device
lists. A declaration says what an implementation accepts; availability probes
and numerical/performance evidence remain separate.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any


def _text(value: Any, name: str) -> str:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{name} must be nonempty text without surrounding whitespace")
    return value


def _texts(values: Any, name: str, *, empty: bool = False) -> tuple[str, ...]:
    if isinstance(values, str):
        raise TypeError(f"{name} must be a sequence")
    result = tuple(_text(value, name) for value in values)
    if (not result and not empty) or len(set(result)) != len(result):
        raise ValueError(f"{name} must contain distinct values")
    return result


@dataclass(frozen=True)
class CommunicationConditions:
    """One supported transport/device/precision/layout combination.

An empty topologies tuple imposes no topology restriction. A constrained
implementation never accepts unknown topology. Precision describes payload
dtype; reduction arithmetic is explicitly reported by the implementation.
Native graph backends are preparation candidates under this complete combination,
not proof of live-buffer or distributed-capture eligibility. Empty means no
native graph capability is declared, while ordinary execution remains valid.
"""

    backend: str
    devices: tuple[str, ...]
    dtypes: tuple[str, ...]
    reductions: tuple[str, ...] = ("none",)
    split_modes: tuple[str, ...] = ("equal",)
    layouts: tuple[str, ...] = ("contiguous",)
    topologies: tuple[str, ...] = ()
    min_group_size: int = 1
    max_group_size: int | None = None
    async_modes: tuple[bool, ...] = (False, True)
    native_graph_backends: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _text(self.backend, "backend")
        for name in ("devices", "dtypes", "reductions", "split_modes", "layouts", "topologies"):
            object.__setattr__(self, name, _texts(getattr(self, name), name, empty=name == "topologies"))
        if type(self.min_group_size) is not int or self.min_group_size < 1:
            raise ValueError("min_group_size must be positive")
        if self.max_group_size is not None and (type(self.max_group_size) is not int
                                               or self.max_group_size < self.min_group_size):
            raise ValueError("max_group_size must be at least min_group_size")
        modes = tuple(self.async_modes)
        if not modes or any(type(value) is not bool for value in modes) or len(set(modes)) != len(modes):
            raise ValueError("async_modes must contain distinct booleans")
        object.__setattr__(self, "async_modes", modes)
        object.__setattr__(self, "native_graph_backends", _texts(self.native_graph_backends, "native_graph_backends", empty=True))

    def matches_group(self, backend: str, topology: str, group_size: int | None) -> bool:
        size_matches = ((self.min_group_size == 1 and self.max_group_size is None) if group_size is None else
                        type(group_size) is int and group_size >= self.min_group_size and
                        (self.max_group_size is None or group_size <= self.max_group_size))
        return backend == self.backend and (not self.topologies or topology in self.topologies) and size_matches

    def matches(self, *, backend: str, device: str, dtype: str, topology: str = "unknown",
                group_size: int | None = None, reduction: str = "none", split_mode: str = "equal",
                layout: str = "contiguous", async_op: bool = False,
                native_graph_backend: str | None = None) -> bool:
        if native_graph_backend is not None:
            _text(native_graph_backend, "native_graph_backend")
        return (self.matches_group(backend, topology, group_size)
                and device in self.devices and dtype in self.dtypes and reduction in self.reductions
                and split_mode in self.split_modes and layout in self.layouts
                and type(async_op) is bool and async_op in self.async_modes
                and (native_graph_backend is None or native_graph_backend in self.native_graph_backends))

    def to_dict(self) -> dict[str, Any]:
        return {"backend": self.backend, "devices": list(self.devices), "dtypes": list(self.dtypes),
                "reductions": list(self.reductions), "split_modes": list(self.split_modes),
                "layouts": list(self.layouts), "topologies": list(self.topologies),
                "min_group_size": self.min_group_size, "max_group_size": self.max_group_size,
                "async_modes": list(self.async_modes), "native_graph_backends": list(self.native_graph_backends)}

    @property
    def signature(self) -> tuple[Any, ...]:
        return (self.backend, self.devices, self.dtypes, self.reductions, self.split_modes,
                self.layouts, self.topologies, self.min_group_size, self.max_group_size, self.async_modes,
                self.native_graph_backends)


@dataclass(frozen=True)
class CommunicationImplementation:
    """One executable implementation of a versioned communication semantic."""

    name: str
    operation: str
    provider: str
    conditions: tuple[CommunicationConditions, ...]
    semantics: str
    differentiable: bool = False
    coalescing_compatible: bool = False
    constraints: tuple[str, ...] = ()
    reduction_dtype: str = "backend_defined"
    completion: str = "calling_stream_or_work"
    dependencies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("name", "operation", "provider", "semantics", "reduction_dtype", "completion"):
            _text(getattr(self, name), name)
        conditions = tuple(self.conditions)
        if not conditions or any(not isinstance(item, CommunicationConditions) for item in conditions):
            raise TypeError("conditions must contain CommunicationConditions")
        for name in ("differentiable", "coalescing_compatible"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a bool")
        object.__setattr__(self, "conditions", conditions)
        object.__setattr__(self, "constraints", _texts(self.constraints, "constraints", empty=True))
        object.__setattr__(self, "dependencies", _texts(self.dependencies, "dependencies", empty=True))

    def supports(self, **request: Any) -> bool:
        return any(item.matches(**request) for item in self.conditions)

    def require(self, **request: Any) -> None:
        if not self.supports(**request):
            raise ValueError(f"Communication implementation {self.name!r} does not support {request}")

    @cached_property
    def signature(self) -> tuple[Any, ...]:
        return (self.name, self.operation, self.provider, tuple(item.signature for item in self.conditions), self.semantics,
                self.differentiable, self.coalescing_compatible, self.constraints,
                self.reduction_dtype, self.completion, self.dependencies)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "operation": self.operation, "provider": self.provider,
                "conditions": [item.to_dict() for item in self.conditions], "semantics": self.semantics,
                "differentiable": self.differentiable, "coalescing_compatible": self.coalescing_compatible,
                "constraints": list(self.constraints), "reduction_dtype": self.reduction_dtype,
                "completion": self.completion, "dependencies": list(self.dependencies)}


@dataclass(frozen=True)
class CommunicationBackend:
    """Transport metadata; constructing it neither imports nor probes a library."""

    name: str
    provider: str
    devices: tuple[str, ...]
    dependencies: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _text(self.name, "backend name")
        _text(self.provider, "provider")
        object.__setattr__(self, "devices", _texts(self.devices, "devices"))
        for name in ("dependencies", "constraints"):
            object.__setattr__(self, name, _texts(getattr(self, name), name, empty=True))

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "provider": self.provider, "devices": list(self.devices),
                "dependencies": list(self.dependencies), "constraints": list(self.constraints)}


__all__ = ("CommunicationBackend", "CommunicationConditions", "CommunicationImplementation")
