"""Registered communication operations and transport adapters.

contracts defines applicability; registry lists inert metadata; binding freezes
per-group callable selection; collectives contains semantic implementation
families; backends adapts external APIs. No import starts distributed work.
"""
from .contracts import CommunicationBackend, CommunicationConditions, CommunicationImplementation
from .registry import (
    CommunicationRegistration, get_communication_implementation, list_communication_backends,
    list_communication_implementations, register_communication_backend,
    register_communication_implementation, resolve_communication_implementation,
)
from .binding import BoundCommunication, bind_communication
from .comparisons import CommunicationBenchmark


def list_group_benchmarks() -> tuple[CommunicationBenchmark, ...]:
    """Resolve operation declarations only on explicit discovery."""
    from .group_inputs import list_group_benchmarks as discover

    return discover()


__all__ = ("CommunicationBackend", "CommunicationConditions", "CommunicationImplementation",
           "CommunicationRegistration", "get_communication_implementation", "list_communication_backends",
           "list_communication_implementations", "register_communication_backend",
           "register_communication_implementation", "resolve_communication_implementation",
           "BoundCommunication", "bind_communication", "CommunicationBenchmark", "list_group_benchmarks")
