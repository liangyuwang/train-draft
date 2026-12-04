"""Call-scoped parameter-validation views; no tensor library or backend imports.

ParameterCheckPlan describes which current injected tensors cover a component.
A present physical view covers all of its validated logical members. Without a
physical view every logical member is checked, preserving standalone behavior.
The context owns no values beyond one call and is never a tensor cache.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Iterator, Mapping


@dataclass(frozen=True)
class ParameterCheckPlan:
    direct: tuple[str, ...]
    packs: tuple[tuple[str, tuple[str, ...]], ...] = ()


_parameter_checks: ContextVar[Any] = ContextVar("tierweave_parameter_checks", default=None)


@contextmanager
def bind_parameter_checks(plans: Mapping[int, ParameterCheckPlan], parameters: Mapping[str, Any],
                          views: Mapping[tuple[int, str], Any]) -> Iterator[None]:
    token = _parameter_checks.set((plans, parameters, views))
    try:
        yield
    finally:
        _parameter_checks.reset(token)


def get_parameter_checks(module: Any) -> tuple[Any, ...] | None:
    """Return current tensors covering the component, or None without evidence."""
    binding = _parameter_checks.get()
    if binding is None:
        return None
    plans, parameters, views = binding
    identifier = id(module)
    plan = plans.get(identifier)
    if plan is None:
        return None
    result = [parameters[name] for name in plan.direct]
    for name, members in plan.packs:
        packed = views.get((identifier, name))
        if packed is None:
            result.extend(parameters[member] for member in members)
        else:
            result.append(packed)
    return tuple(result)


__all__ = ("ParameterCheckPlan", "bind_parameter_checks", "get_parameter_checks")
