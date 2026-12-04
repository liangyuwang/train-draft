"""Bind module-local physical parameter declarations to logical store keys.

LayoutBinding snapshots one declaration; collect_parameter_layouts produces
the planner input across invocations. These functions allocate no tensor data.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any, Mapping, Sequence

from ...core.parameter_layout import (
    ParameterLayoutContract, ParameterPack, get_parameter_layout_contract,
    validate_parameter_layout_contract,
)


@dataclass(frozen=True)
class LayoutBinding:
    path: str
    module: Any
    local: ParameterPack
    bound: ParameterPack


@dataclass(frozen=True)
class LayoutDeclaration:
    """Known empty, complete and unknown declarations remain distinguishable."""

    path: str
    module: Any
    contract: ParameterLayoutContract | None
    legacy_packs: tuple[ParameterPack, ...]
    explicit: bool

    @property
    def packs(self) -> tuple[ParameterPack, ...]:
        return self.contract.packs if self.contract is not None else (() if self.explicit else self.legacy_packs)


@dataclass(frozen=True)
class ModuleLayoutState:
    declarations: tuple[LayoutDeclaration, ...]
    packs: tuple[LayoutBinding, ...]
    direct: tuple[tuple[str, tuple[int, ...]], ...]


class LayoutGuard:
    """Compare prepared declarations without rebuilding their module inventory."""

    def __init__(self, declarations: Sequence[LayoutDeclaration]) -> None:
        self.declarations = tuple(declarations)

    def check(self) -> None:
        for item in self.declarations:
            child = item.module
            explicit = (getattr(child, "parameter_layout_contract", None) is not None
                        or hasattr(child, "_tierweave_parameter_layout_contract"))
            contract = get_parameter_layout_contract(child)
            if explicit != item.explicit or (contract is not item.contract and contract != item.contract):
                raise RuntimeError("Parameter layout declarations changed; rebuild the adapter and storage plan")
            declaration = None if explicit and contract is None else getattr(child, "parameter_layouts", None)
            if declaration is not None and not callable(declaration):
                raise TypeError("Module parameter_layouts must be callable")
            layouts = () if declaration is None else tuple(declaration())
            if layouts is not item.legacy_packs and layouts != item.legacy_packs:
                raise RuntimeError("Parameter layout declarations changed; rebuild the adapter and storage plan")


def layout_snapshot(module: Any, *, validate: bool = False) -> tuple[LayoutDeclaration, ...]:
    """Read immutable declarations; the hot path never walks parameters or hashes."""
    result: list[LayoutDeclaration] = []
    named_modules = getattr(module, "named_modules", None)
    if not callable(named_modules):
        return ()
    for path, child in named_modules():
        explicit = (getattr(child, "parameter_layout_contract", None) is not None
                    or hasattr(child, "_tierweave_parameter_layout_contract"))
        contract = (validate_parameter_layout_contract(child) if validate
                    else get_parameter_layout_contract(child))
        # Explicit unknown is authoritative. Only modules with no complete
        # declaration retain the historical partial pack-only protocol.
        declaration = (None if explicit and contract is None
                       else getattr(child, "parameter_layouts", None))
        if declaration is not None and not callable(declaration):
            raise TypeError("Module parameter_layouts must be callable")
        layouts = () if declaration is None else tuple(declaration())
        if any(not isinstance(layout, ParameterPack) for layout in layouts):
            raise TypeError("Module parameter_layouts must return ParameterPack entries")
        if len({layout.name for layout in layouts}) != len(layouts):
            raise ValueError("Module parameter layouts must have unique names")
        if contract is not None and declaration is not None and layouts != contract.packs:
            raise ValueError("Complete and legacy parameter layout declarations disagree")
        result.append(LayoutDeclaration(path, child, contract, layouts, explicit))
    return tuple(result)


def same_layout_snapshot(current: Sequence[LayoutDeclaration], previous: Sequence[LayoutDeclaration]) -> bool:
    return len(current) == len(previous) and all(
        new.path == old.path and new.module is old.module and new.contract == old.contract
        and new.legacy_packs == old.legacy_packs and new.explicit == old.explicit
        for new, old in zip(current, previous)
    )


def layout_declarations(module: Any) -> tuple[tuple[str, Any, ParameterPack], ...]:
    """Compatibility view of physical declarations; an empty tuple proves no full contract."""
    return tuple((item.path, item.module, pack) for item in layout_snapshot(module) for pack in item.packs)


def module_layout_state(module: Any, parameter_names: Mapping[str, str]) -> ModuleLayoutState:
    """Validate complete coverage and composition once, retaining logical aliases.

    Contiguous direct views remain valid inside an enclosing physical pack.
    A complete enclosing contract cannot hide a child's independent packed
    requirement: v1 rejects that composition rather than dropping child bindings.
    Legacy pack-only declarations do not claim complete layout knowledge.
    """
    declarations = layout_snapshot(module, validate=True)
    parameters = dict(module.named_parameters(remove_duplicate=False))
    if set(parameters) != set(parameter_names):
        raise ValueError("parameter_names must cover every module parameter name, including aliases")
    result, occupied, direct = [], set(), {}
    for item in declarations:
        if item.packs and any(
            parent.contract is not None and parent.module is not item.module
            and (not parent.path or item.path.startswith(parent.path + "."))
            for parent in declarations
        ):
            raise ValueError("An enclosing complete parameter layout contract cannot hide nested parameter packs")
        if item.contract is not None:
            for view in item.contract.direct:
                full_name = f"{item.path}.{view.key}" if item.path else view.key
                key = parameter_names[full_name]
                if key in direct and direct[key] != view.shape:
                    raise ValueError("Shared direct parameter views require matching shapes")
                direct[key] = view.shape
        for local in item.packs:
            names = {}
            for member in local.members:
                full_name = f"{item.path}.{member.key}" if item.path else member.key
                if (full_name not in parameters or full_name not in parameter_names
                        or tuple(parameters[full_name].shape) != member.shape):
                    raise ValueError("Parameter layout member is unknown or differs from its complete shape")
                names[member.key] = parameter_names[full_name]
            bound = local.bind(names)
            digest = sha256(json.dumps(bound.to_dict(), sort_keys=True).encode()).hexdigest()
            bound = local.bind(names, name=f"parameter_pack/{digest}")
            if occupied.intersection(bound.keys):
                raise ValueError("Parameter layouts cannot overlap or duplicate a shared parameter")
            occupied.update(bound.keys)
            result.append(LayoutBinding(item.path, item.module, local, bound))
    return ModuleLayoutState(declarations, tuple(result), tuple(direct.items()))


def module_layouts(module: Any, parameter_names: Mapping[str, str]) -> tuple[LayoutBinding, ...]:
    return module_layout_state(module, parameter_names).packs


def collect_parameter_layouts(invocations: Sequence[Any]) -> tuple[ParameterPack, ...]:
    """Collect deterministic planner metadata, deduplicating repeated invocations.

    Pass the result as plan_bucket_layout(parameter_layouts=...). Distributed
    plans need declarations for every globally planned parameter, just as their
    ParameterLayoutSpecs do; this function does not perform a control exchange.
    """
    layouts, occupied, checked = {}, {}, set()
    for call in invocations:
        if id(call.block) not in checked:
            validate = getattr(call.block, "validate_parameter_layouts", None)
            if callable(validate):
                validate()
            checked.add(id(call.block))
        for layout in getattr(call.block, "parameter_layouts", ()):
            if not isinstance(layout, ParameterPack):
                raise TypeError("Block parameter_layouts must contain ParameterPack entries")
            if layout.name in layouts and layouts[layout.name] != layout:
                raise ValueError("A layout name denotes conflicting physical parameter requirements")
            for key in layout.keys:
                if key in occupied and occupied[key] != layout:
                    raise ValueError("Invocations require incompatible layouts for a shared parameter")
                occupied[key] = layout
            layouts[layout.name] = layout
    return tuple(layouts[name] for name in sorted(layouts))


def validate_invocation_layouts(invocations: Sequence[Any], layouts: Sequence[ParameterPack]) -> None:
    """Check planned groups are consumed whole with the declared interpretation."""
    collect_parameter_layouts(invocations)  # Detect cross-invocation conflicts even without a packed plan.
    for call in invocations:
        declared = {layout.name: layout for layout in getattr(call.block, "parameter_layouts", ())}
        keys = set(call.block.parameter_keys)
        for layout in layouts:
            if keys.intersection(layout.keys):
                if not set(layout.keys).issubset(keys) or declared.get(layout.name) != layout:
                    raise ValueError("An invocation must consume a planned parameter layout whole and unchanged")


__all__ = ("collect_parameter_layouts",)
