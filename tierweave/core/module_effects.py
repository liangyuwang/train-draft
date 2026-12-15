"""Explicit module forward effects, independent of tensor libraries.

Authors may declare default-generator use only for a forward implementation
they own. Unknown is conservative. Composition uses explicit child contracts,
never a heuristic scan for Dropout or other module classes. Mutable scalar
attributes affecting the claim must be named so adapters can guard them.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import FunctionType, GetSetDescriptorType, MethodType
from typing import Any, Iterable
from weakref import ReferenceType, ref


_ABSENT = object()
_CALL_FIELDS = ("forward", "__call__", "_call_impl", "_wrapped_call_impl", "_compiled_call_impl",
                "__getattr__", "__getattribute__", "__setattr__")


def module_binding(value: Any) -> tuple[Any, Any, Any]:
    """Snapshot implementation, receiver and any stable attribute object."""
    if type(value) is MethodType:
        return value.__func__, value.__self__, None
    # Only real methods can be recreated on lookup. Wrappers that expose
    # method attributes must also retain their own identity.
    function = getattr(value, "__func__", _ABSENT)
    if function is _ABSENT:
        return value, None, value
    return function, getattr(value, "__self__", None), value


def binding_matches(value: Any, implementation: Any, receiver: Any, original: Any = None) -> bool:
    # Repeated lookups can produce distinct method objects. Neither a shared
    # function nor equal receivers establish the same parameter bindings.
    if type(value) is MethodType:
        return original is None and value.__func__ is implementation and value.__self__ is receiver
    if value is not original:
        return False
    function = getattr(value, "__func__", _ABSENT)
    if function is _ABSENT:
        return value is implementation and receiver is None
    return function is implementation and getattr(value, "__self__", None) is receiver


def configuration_matches(value: Any, original: Any) -> bool:
    """Compare declared immutable fields without coercion or record equality."""
    if value is original:
        return True
    if type(value) is not type(original):
        return False
    if isinstance(original, tuple):
        return len(value) == len(original) and all(
            configuration_matches(current, expected) for current, expected in zip(value, original))
    # Frozen records keep their original identity, including inside a tuple.
    return type(original) in (bool, int, float, str) and value == original


def _class_member(namespaces: tuple[Any, ...], name: str) -> Any:
    # Read the descriptor itself. Class-level getattr can run its __get__
    # and return a different callable from instance lookup.
    for namespace in namespaces:
        if name in namespace:
            return namespace[name]
    return _ABSENT


def _python_code(method: Any) -> Any:
    if type(method) is MethodType:
        method = method.__func__
    return method.__code__ if type(method) is FunctionType else None


class ForwardCallGuard:
    """Identities of the module call targets and their Python implementations."""

    def __init__(self, modules: Iterable[Any]) -> None:
        targets = []
        classes = set()
        for module in modules:
            cls = type(module)
            if type(cls) is not type:
                raise TypeError("Forward call lookup is dynamic")
            if cls not in classes:
                namespaces = tuple(vars(base) for base in cls.__mro__)
                if (_class_member(namespaces, "__getattribute__") is not object.__getattribute__
                        or type(_class_member(namespaces, "__dict__")) is not GetSetDescriptorType):
                    raise TypeError("Forward call lookup is dynamic")
                classes.add(cls)
                targets.append(self._target(cls, None))
            targets.append(self._target(module, ref(cls)))
        self._targets = tuple(targets)

    def __deepcopy__(self, memo: dict[int, Any]) -> ForwardCallGuard:
        # This snapshot stays bound to its original call sites. A copied
        # module must establish its own declaration to skip RNG replay.
        return self

    @staticmethod
    def _target(owner: Any, owner_type: Any) -> tuple[Any, ...]:
        namespace = vars(owner)
        if owner_type is not None and type(namespace) is not dict:
            raise TypeError("Forward call namespace is dynamic")
        namespaces = tuple(vars(base) for base in owner.__mro__) if owner_type is None else ()
        slots = []
        fields = (*_CALL_FIELDS, "__dict__") if owner_type is None else _CALL_FIELDS
        for name in fields:
            target = (namespace.get(name, _ABSENT) if owner_type is not None
                      else _class_member(namespaces, name))
            code = _python_code(target)
            if (target is _ABSENT or target is None or target is object.__getattribute__
                    or target is object.__setattr__ or type(target) is GetSetDescriptorType and name == "__dict__"):
                slots.append((name, target, None))
            elif code is not None:
                slots.append((name, ref(target), code))
            else:
                raise TypeError("Forward call implementation is opaque")
        return ref(owner), owner_type, tuple(slots)

    @classmethod
    def capture(cls, modules: Iterable[Any]) -> ForwardCallGuard | None:
        try:
            return cls(modules)
        except (AttributeError, TypeError):
            return None

    def matches(self) -> bool:
        for owner_ref, owner_type, slots in self._targets:
            owner = owner_ref()
            if owner is None:
                return False
            if owner_type is not None and type(owner) is not owner_type():
                return False
            namespace = vars(owner) if owner_type is not None else None
            if owner_type is not None and type(namespace) is not dict:
                return False
            namespaces = tuple(vars(base) for base in owner.__mro__) if owner_type is None else ()
            for name, previous, code in slots:
                current = (namespace.get(name, _ABSENT) if namespace is not None
                           else _class_member(namespaces, name))
                if code is None:
                    if current is not previous:
                        return False
                elif current is not previous() or _python_code(current) is not code:
                    return False
        return True


@dataclass(frozen=True)
class _ForwardProof:
    """Declaration-time evidence; weak references never retain module tensors."""

    owner: ReferenceType[Any]
    nodes: tuple[Any, ...]
    calls: ForwardCallGuard
    dependencies: tuple[tuple[ReferenceType[Any], ForwardRNGContract], ...] = ()

    def valid(self, module: Any) -> bool:
        if self.owner() is not module or not self.calls.matches():
            return False
        for owner_ref, children in self.nodes:
            owner = owner_ref()
            if owner is None:
                return False
            current = getattr(owner, "_modules", None)
            if not isinstance(current, dict) or len(current) != len(children):
                return False
            for (name, child), (previous_name, previous_ref) in zip(current.items(), children):
                if name != previous_name or child is not (None if previous_ref is None else previous_ref()):
                    return False
        for child_ref, contract in self.dependencies:
            child = child_ref()
            if child is None or getattr(child, "_tierweave_forward_rng", None) is not contract:
                return False
            if get_forward_rng_contract(child) is not contract:
                return False
        return True


def _capture_forward_proof(module: Any) -> _ForwardProof | None:
    """Capture owned topology and implementations at declaration, never on a hit."""
    named_modules = getattr(module, "named_modules", None)
    if not callable(named_modules):
        return None
    nodes = []
    try:
        modules = tuple(child for _, child in named_modules())
        calls = ForwardCallGuard.capture(modules)
        if calls is None:
            return None
        for child in modules:
            children = getattr(child, "_modules", None)
            if not isinstance(children, dict):
                return None
            nodes.append((ref(child),
                          tuple((name, None if value is None else ref(value)) for name, value in children.items())))
        return _ForwardProof(ref(module), tuple(nodes), calls)
    except (AttributeError, TypeError):
        # A custom object without stable, weakly referenceable implementation
        # evidence keeps conservative replay rather than an unchecked promise.
        return None


@dataclass(frozen=True)
class ForwardRNGContract:
    uses_rng: bool
    attributes: tuple[tuple[str, str, Any], ...] = ()
    _proof: _ForwardProof | None = field(default=None, repr=False, compare=False)

    @property
    def call_guard(self) -> ForwardCallGuard | None:
        return self._proof.calls if self._proof is not None else None

    def __post_init__(self) -> None:
        if type(self.uses_rng) is not bool:
            raise TypeError("Forward RNG use must be an explicit bool")
        attributes = tuple(tuple(item) for item in self.attributes)
        for path, name, value in attributes:
            if not isinstance(path, str) or not isinstance(name, str) or not name:
                raise TypeError("Forward RNG guards require module paths and attribute names")
            if value is not None and type(value) not in (bool, int, float, str):
                raise TypeError("Forward RNG attribute guards must contain scalar metadata")
        object.__setattr__(self, "attributes", attributes)


def get_forward_rng_contract(module: Any) -> ForwardRNGContract | None:
    """Return a declaration only while its original implementation evidence holds."""
    contract = getattr(module, "_tierweave_forward_rng", None)
    if contract is not None and not isinstance(contract, ForwardRNGContract):
        raise TypeError("Forward RNG declaration must be a ForwardRNGContract or None")
    if contract is None or contract._proof is None or not contract._proof.valid(module):
        return None
    for path, name, expected in contract.attributes:
        try:
            owner = module.get_submodule(path) if path else module
            if not configuration_matches(getattr(owner, name, _ABSENT), expected):
                return None
        except AttributeError:
            return None
    return contract


def declare_forward_rng(module: Any, uses_rng: bool | None, *,
                        guard_attributes: Iterable[tuple[str, str]] = ()) -> Any:
    """Declare owned forward behavior; hooks remain conservatively RNG-using.

    Each guard is a (submodule path, scalar attribute name) pair. Its current
    value is part of the contract. A changed implementation, declaration, hook
    inventory or guarded value requires rebuilding the functional adapter.
    Declaration-time evidence also prevents pre-adapter mutations or copied
    declarations from inheriting an obsolete RNG-free claim. Unsupported
    evidence is unknown; merely attaching a bare ForwardRNGContract is unknown.
    External generators remain outside FunctionalBlock's replay contract.
    """
    attributes = []
    for path, name in guard_attributes:
        owner = module.get_submodule(path) if path else module
        attributes.append((path, name, getattr(owner, name)))
    module._tierweave_forward_rng = (None if uses_rng is None else
                                    ForwardRNGContract(uses_rng, tuple(attributes), _capture_forward_proof(module)))
    return module


def declare_composed_forward_rng(module: Any, children: Iterable[Any], *, uses_rng: bool = False,
                                 guard_attributes: Iterable[tuple[str, str]] = ()) -> Any:
    """Compose explicitly enumerated calls and this implementation's own effect."""
    if type(uses_rng) is not bool:
        raise TypeError("Composed forward RNG use must be an explicit bool")
    children = tuple(children)
    contracts = tuple(get_forward_rng_contract(child) for child in children)
    effect = None if any(item is None for item in contracts) else uses_rng or any(
        item.uses_rng for item in contracts if item is not None)
    declare_forward_rng(module, effect, guard_attributes=guard_attributes)
    contract = module._tierweave_forward_rng
    if contract is not None and contract._proof is not None:
        proof = contract._proof
        owned = {id(owner()) for owner, _ in proof.nodes}
        if any(child is module or id(child) not in owned for child in children):
            # External, unregistered child lifetimes need a dedicated adapter;
            # the generic module schema cannot guard their mutations.
            module._tierweave_forward_rng = None
        else:
            proof = replace(proof, dependencies=tuple((ref(child), item) for child, item in zip(children, contracts)
                                                     if item is not None))
            module._tierweave_forward_rng = replace(contract, _proof=proof)
    return module


__all__ = ("ForwardRNGContract", "get_forward_rng_contract", "declare_forward_rng",
           "declare_composed_forward_rng")
