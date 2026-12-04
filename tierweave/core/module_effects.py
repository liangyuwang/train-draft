"""Explicit module forward effects, independent of tensor libraries.

Authors may declare default-generator use only for a forward implementation
they own. Unknown is conservative. Composition uses explicit child contracts,
never a heuristic scan for Dropout or other module classes. Mutable scalar
attributes affecting the claim must be named so adapters can guard them.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable
from weakref import ReferenceType, ref


_ABSENT = object()


@dataclass(frozen=True)
class _ForwardProof:
    """Declaration-time evidence; weak references never retain module tensors."""

    owner: ReferenceType[Any]
    nodes: tuple[Any, ...]
    dependencies: tuple[tuple[ReferenceType[Any], ForwardRNGContract], ...] = ()

    def valid(self, module: Any) -> bool:
        if self.owner() is not module:
            return False
        for owner_ref, class_forward, instance_forward, children in self.nodes:
            owner = owner_ref()
            if owner is None or getattr(type(owner), "forward", None) is not class_forward():
                return False
            current_forward = owner.__dict__.get("forward", _ABSENT)
            if ((instance_forward is None and current_forward is not _ABSENT)
                    or (instance_forward is not None and current_forward is not instance_forward())):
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
        for _, child in named_modules():
            children = getattr(child, "_modules", None)
            if not isinstance(children, dict):
                return None
            instance_forward = child.__dict__.get("forward", _ABSENT)
            nodes.append((ref(child), ref(type(child).forward),
                          None if instance_forward is _ABSENT else ref(instance_forward),
                          tuple((name, None if value is None else ref(value)) for name, value in children.items())))
        return _ForwardProof(ref(module), tuple(nodes))
    except (AttributeError, TypeError):
        # A custom object without stable, weakly referenceable implementation
        # evidence keeps conservative replay rather than an unchecked promise.
        return None


@dataclass(frozen=True)
class ForwardRNGContract:
    uses_rng: bool
    attributes: tuple[tuple[str, str, Any], ...] = ()
    _proof: _ForwardProof | None = field(default=None, repr=False, compare=False)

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
            if getattr(owner, name, _ABSENT) != expected:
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
        owned = {id(owner()) for owner, _, _, _ in proof.nodes}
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
