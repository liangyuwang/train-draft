"""Construction-time selection and dependency-free capability queries.

Symbol index:
    ComponentInfo        Immutable modes/backend/dependencies/constraints/schema.
    register_component   Register a factory and its capability record.
    get_component_info   Inspect one name, factory or bound partial.
    list_components      Filter declarations by kind and execution mode.
    resolve_components   Resolve GPTComponents selections to factories.
    use_components       Apply local overrides to a Block or Model factory.
    _text/_strings/_kind/_mode  Private declaration validation.

Modes describe a wrapper's input/state contract, not an inference engine,
installed dependencies, or measured kernel performance. Registration never
imports a kernel library, calls its factory, or changes the callable.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial, wraps
from typing import Any, Callable, TypeVar, cast

from ..config import ComponentFactory, GPTComponents


COMPONENT_MODES = ("training", "prefill", "decode")
_KINDS = ("embedding", "attention", "mlp", "norm", "head")
_Factory = TypeVar("_Factory", bound=Callable[..., Any])


def _text(value: str, field: str) -> None:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{field} must be nonempty text without surrounding whitespace")


def _strings(values: tuple[str, ...], field: str) -> tuple[str, ...]:
    if isinstance(values, str):
        raise TypeError(f"{field} must be a sequence of strings, not one string")
    values = tuple(values)
    for value in values:
        _text(value, field)
    if len(set(values)) != len(values):
        raise ValueError(f"{field} must not contain duplicates")
    return values


def _kind(kind: str) -> None:
    if kind not in _KINDS:
        raise ValueError(f"Unknown GPT component kind: {kind!r}")


def _mode(mode: str) -> None:
    if mode not in COMPONENT_MODES:
        raise ValueError(f"Unknown component mode: {mode!r}; expected one of {COMPONENT_MODES}")


@dataclass(frozen=True)
class ComponentInfo:
    """Declared capabilities, separately from local availability or validation.

    Dependencies are distribution requirements, not Python import names.
    Empty device/dtype tuples mean unspecified, not universal support. The
    parameter schema identifies a parameter recipe, not numerical equality or
    compatibility across different dimensions, flags or custom subfactories.
    Constraints include required factory arguments, layouts and precision rules.
    """

    kind: str
    name: str
    modes: tuple[str, ...] = ("training",)
    backend: str = "custom"
    dependencies: tuple[str, ...] = ()
    devices: tuple[str, ...] = ()
    dtypes: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    parameter_schema: str | None = None

    def __post_init__(self) -> None:
        _kind(self.kind)
        _text(self.name, "Component name")
        _text(self.backend, "Backend")
        for field in ("modes", "dependencies", "devices", "dtypes", "constraints"):
            object.__setattr__(self, field, _strings(getattr(self, field), field))
        if not self.modes:
            raise ValueError("Component modes must not be empty")
        for mode in self.modes:
            _mode(mode)
        object.__setattr__(self, "modes", tuple(mode for mode in COMPONENT_MODES if mode in self.modes))
        if self.parameter_schema is not None:
            _text(self.parameter_schema, "Parameter schema")

    def supports(self, mode: str) -> bool:
        _mode(mode)
        return mode in self.modes


_REGISTRY: dict[str, dict[str, tuple[ComponentFactory, ComponentInfo]]] = {kind: {} for kind in _KINDS}


def register_component(
    kind: str, name: str, *, modes: tuple[str, ...] = ("training",), backend: str = "custom",
    dependencies: tuple[str, ...] = (), devices: tuple[str, ...] = (), dtypes: tuple[str, ...] = (),
    constraints: tuple[str, ...] = (), parameter_schema: str | None = None,
) -> Callable[[ComponentFactory], ComponentFactory]:
    """Register a fresh-module factory and its explicit capabilities.

    The existing two-argument decorator remains valid and declares training
    only. A factory may be selected by name or explicitly bound with partial;
    binding a group does not create it or declare a different protocol.
    """
    info = ComponentInfo(kind, name, modes, backend, dependencies, devices, dtypes, constraints, parameter_schema)

    def register(factory: ComponentFactory) -> ComponentFactory:
        if not callable(factory):
            raise TypeError("Component factory must be callable")
        if name in _REGISTRY[kind]:
            raise ValueError(f"Duplicate GPT component: {kind}/{name}")
        _REGISTRY[kind][name] = (factory, info)
        return factory

    return register


def get_component_info(kind: str, selection: str | ComponentFactory) -> ComponentInfo | None:
    """Describe a name or registered callable, including a bound partial.

    Unregistered callables return None: no capabilities are inferred from Python
    names or signatures. Aliases with identical capabilities share a description;
    conflicting declarations require selection by name. No factory or dependency
    is loaded by this query.
    """
    _kind(kind)
    if isinstance(selection, str):
        if selection not in _REGISTRY[kind]:
            raise ValueError(f"Unknown GPT {kind} implementation: {selection!r}")
        return _REGISTRY[kind][selection][1]
    if not callable(selection):
        raise TypeError("Component selection must be a registered name or a callable")
    while isinstance(selection, partial):
        selection = selection.func
    matches = [info for factory, info in _REGISTRY[kind].values() if factory is selection]
    if matches and any(replace(info, name=matches[0].name) != matches[0] for info in matches[1:]):
        raise ValueError("Factory has multiple registrations; select a registered name for its capabilities")
    return matches[0] if matches else None


def list_components(kind: str | None = None, *, mode: str | None = None) -> tuple[ComponentInfo, ...]:
    """List immutable declarations without probing installed libraries/devices."""
    if kind is not None:
        _kind(kind)
    if mode is not None:
        _mode(mode)
    kinds = _KINDS if kind is None else (kind,)
    return tuple(info for current in kinds for _, info in _REGISTRY[current].values()
                 if mode is None or info.supports(mode))


def resolve_components(components: GPTComponents) -> dict[str, ComponentFactory]:
    factories = {}
    for kind in _KINDS:
        selection = getattr(components, kind)
        if callable(selection):
            factories[kind] = selection
        else:
            get_component_info(kind, selection)
            factories[kind] = _REGISTRY[kind][selection][0]
    return factories


def use_components(**overrides: str | ComponentFactory) -> Callable[[_Factory], _Factory]:
    """Locally select implementations for a Block or Model factory.

    The factory receives a scoped GPTBuilder as its first argument. Explicit
    fields replace global and per-layer choices in that scope; omitted fields
    are inherited. Inner decorators take precedence. Names resolve at factory
    invocation, using the same path as GPTComponents. Decoration neither loads
    dependencies nor constructs modules, and the caller's builder is unchanged.
    """
    GPTComponents(**overrides)  # Validate slots/values without resolving names.

    def decorate(factory: _Factory) -> _Factory:
        if not callable(factory):
            raise TypeError("use_components requires a callable Block or Model factory")

        @wraps(factory)
        def construct(builder, *args, **kwargs):
            scope = getattr(builder, "_with_components", None)
            if not callable(scope):
                raise TypeError("A decorated factory requires a GPTBuilder as its first argument")
            return factory(scope(overrides), *args, **kwargs)

        return cast(_Factory, construct)

    return decorate


__all__ = ("COMPONENT_MODES", "ComponentInfo", "register_component", "get_component_info",
           "list_components", "resolve_components", "use_components")
