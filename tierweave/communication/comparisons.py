"""Operation-owned comparison recipes. Importing a declaration requires no tensor backend."""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping

from ..core.comparison import Metric, Trial, logical_bandwidth
from .catalog import list_communication_implementations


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
    metrics: Callable | None = None
    has_payload: bool = True


def payload_metrics(elements, scope, *, per_peer=False, bus_steps=0):
    """Use the average logical payload per participant and the slowest completed group time."""
    def metrics(ctx):
        nbytes = elements * ctx.storage_dtype.itemsize * (ctx.size if per_peer else 1)
        logical = logical_bandwidth(nbytes, scope + " per rank, divided by the slowest rank time")
        if not bus_steps:
            return (logical,)
        definition = f"Logical GB/s times {bus_steps}*(P-1)/P for P ranks, excluding protocol overhead"
        bus = nbytes * bus_steps * (ctx.size - 1) / ctx.size
        return logical, Metric("bus_bandwidth", "GB/s", definition, amount=bus / 1e9, kind="estimated")

    return metrics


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
