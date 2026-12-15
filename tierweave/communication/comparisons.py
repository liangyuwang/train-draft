"""Operation-owned comparison recipes. Importing a declaration requires no tensor backend."""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping

from .catalog import list_communication_implementations


def _noop():
    pass


def _identity(sample):
    return sample


@dataclass(frozen=True)
class Trial:
    """Private buffers and a completed call. Only run is measured."""

    run: Callable
    reset: Callable = _noop
    observe: Callable = _identity
    start: Callable = _noop
    close: Callable = _noop
    metadata: Mapping[str, Any] = field(default_factory=dict)
    formula: Callable | None = None


@dataclass(frozen=True)
class Plan:
    """Independent local equations and factories for real group executions."""

    reference: Callable
    formula: Callable
    prepare: Callable
    functional: Callable | None = None
    reduction: str = "none"
    async_op: bool = False
    split_mode: str = "equal"
    extra_dtypes: Mapping[str, str] = field(default_factory=dict)
    bind_group: bool = True


@dataclass(frozen=True)
class CommunicationBenchmark:
    name: str
    workload: str
    operation: str
    defaults: Mapping[str, str | int | bool]
    inputs: Callable
    candidates: tuple[str, ...]
    backends: tuple[str, ...]
    requires_buffer: bool
    reference: str = "functional"


_recipes = {}


def comparison(operation, *, requires_buffer=False, **defaults):
    """Declare the shared comparison once per operation, independently of the number of implementations."""
    def declare(factory):
        if operation in _recipes:
            raise ValueError(f"Duplicate communication comparison {operation!r}")
        if any(type(value) not in (str, bool, int) for value in defaults.values()):
            raise TypeError("Communication comparison defaults must be scalar settings")
        # Capture the protocol at declaration time. A later provider's name
        # and sort order cannot change whether the owner measures backward.
        members = list_communication_implementations(operation=operation)
        if not members or len({item.differentiable for item in members}) != 1:
            raise ValueError(f"Expected a registered communication protocol for {operation!r}")
        _recipes[operation] = MappingProxyType(defaults), factory, requires_buffer, members[0].differentiable
        return factory

    return declare
