"""Explicit parameter-layout contracts and canonical compute allocations.

Symbol index:
    DirectParameterLayout     One contiguous logical parameter, without packing.
    ParameterPack             Ordered complete parameters and a compute view.
    ParameterLayoutContract   Complete direct/packed coverage for one module.
    declare/get/validate_parameter_layout_contract  Explicit factory declarations.
    parameter_transfer_blocks Typed storage spans and transfer alignment gaps.

Missing contracts are unknown; an empty contract explicitly has no parameters.
Metadata does not merge optimizer units or describe quantization or dispatch.
bind_parameter_views/get_parameter_view scope execution views to one call;
they own no tensors beyond that scope and import no tensor library.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from collections import OrderedDict
import math
from types import MappingProxyType
from typing import Any, Iterator, Mapping, Sequence

from .storage import ParameterRegion


@dataclass(frozen=True)
class ParameterPack:
    """Canonical storage followed by a lossless compute-view permutation.

    Member names are module-local in declarations and store keys after binding.
    Regions cover the allocation exactly, in order, without gaps or aliases.
    Physical adjacency never changes a member's optimizer shape or ownership.
    """

    name: str
    members: tuple[ParameterRegion, ...]
    shape: tuple[int, ...]
    permutation: tuple[int, ...] = ()
    alignment_bytes: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or self.name.strip() != self.name:
            raise ValueError("Parameter pack name must be a nonempty trimmed string")
        if isinstance(self.members, (str, bytes)):
            raise TypeError("Parameter pack members must be ParameterRegion entries")
        members, shape, permutation = tuple(self.members), tuple(self.shape), tuple(self.permutation)
        if not members or any(not isinstance(member, ParameterRegion) for member in members):
            raise ValueError("Parameter packs require complete ParameterRegion entries")
        if len({member.key for member in members}) != len(members):
            raise ValueError("Parameter packs cannot repeat logical parameters")
        end = 0
        for member in members:
            if member.offset_elements != end:
                raise ValueError("Parameter pack regions must be contiguous without padding")
            end += member.numel
        if not shape or any(type(size) is not int or size < 1 for size in shape) or math.prod(shape) != end:
            raise ValueError("Parameter pack shape must cover all member elements exactly")
        if permutation and (any(type(axis) is not int for axis in permutation)
                            or sorted(permutation) != list(range(len(shape)))):
            raise ValueError("Compute permutation must contain every canonical axis once")
        alignment = self.alignment_bytes
        if type(alignment) is not int or alignment < 1 or alignment > 256 or alignment & (alignment - 1):
            raise ValueError("Parameter alignment must be a power of two up to 256 bytes")
        object.__setattr__(self, "members", members)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "permutation", permutation)
        keys = tuple(member.key for member in members)
        stride, strides = 1, []
        for dimension in reversed(shape):
            strides.append(stride)
            stride *= dimension
        object.__setattr__(self, "_keys", keys)
        object.__setattr__(self, "key_set", frozenset(keys))
        object.__setattr__(self, "first_key", keys[0])
        object.__setattr__(self, "strides", tuple(reversed(strides)))
        object.__setattr__(self, "_numel", end)
        object.__setattr__(self, "_signature", (
            self.name, tuple((member.key, member.offset_elements, member.shape) for member in members),
            shape, permutation, alignment,
        ))

    @classmethod
    def from_shapes(cls, name: str, members: Sequence[tuple[str, Sequence[int]]],
                    shape: Sequence[int], *, permutation: Sequence[int] = (),
                    alignment_bytes: int = 1) -> ParameterPack:
        regions, offset = [], 0
        for key, dimensions in members:
            dimensions = tuple(dimensions)
            count = math.prod(dimensions)
            regions.append(ParameterRegion(key, offset, count, dimensions))
            offset += count
        return cls(name, tuple(regions), tuple(shape), tuple(permutation), alignment_bytes)

    @property
    def keys(self) -> tuple[str, ...]:
        return self._keys

    @property
    def numel(self) -> int:
        return self._numel

    @property
    def signature(self) -> tuple[Any, ...]:
        return self._signature

    def bind(self, names: Mapping[str, str], *, name: str | None = None) -> ParameterPack:
        return replace(self, name=self.name if name is None else name,
                       members=tuple(replace(member, key=names[member.key]) for member in self.members))

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "members": [
            {"key": member.key, "offset_elements": member.offset_elements,
             "numel": member.numel, "shape": list(member.shape)} for member in self.members],
            "shape": list(self.shape), "permutation": list(self.permutation),
            "alignment_bytes": self.alignment_bytes}


class ParameterLayoutIndex:
    """Store-scoped metadata index; local requests never scan unrelated packs.

    The immutable declarations are retained, never tensor payloads. Replacing a
    store's layout tuple requires a new index. Selection caching is bounded and
    preserves the declaration order used by storage planning.
    """

    def __init__(self, layouts: Sequence[ParameterPack], *, cache_size: int = 256) -> None:
        if type(cache_size) is not int or cache_size < 1:
            raise ValueError("Layout selection cache size must be positive")
        self.layouts = tuple(layouts)
        names, keys, order = {}, {}, {}
        for position, layout in enumerate(self.layouts):
            if not isinstance(layout, ParameterPack):
                raise TypeError("Layout indexes require ParameterPack entries")
            if layout.name in names or any(key in keys for key in layout.keys):
                raise ValueError("Layout indexes require unique names and disjoint members")
            names[layout.name], order[layout.name] = layout, position
            keys.update((key, layout) for key in layout.keys)
        self.by_name = MappingProxyType(names)
        self.by_key = MappingProxyType(keys)
        self._order = order
        self._cache_size = cache_size
        self._selections: OrderedDict[tuple[str, ...], tuple[ParameterPack, ...]] = OrderedDict()

    def __iter__(self):
        return iter(self.layouts)

    def complete(self, keys: Sequence[str]) -> tuple[ParameterPack, ...]:
        keys = tuple(keys)
        if not keys or not self.layouts:
            return ()
        result = self._selections.get(keys)
        if result is not None:
            return result
        available = frozenset(keys)
        candidates = {layout.name: layout for key in available
                      if (layout := self.by_key.get(key)) is not None}
        result = tuple(layout for name in sorted(candidates, key=self._order.__getitem__)
                       if (layout := candidates[name]).key_set.issubset(available))
        self._selections[keys] = result
        if len(self._selections) > self._cache_size:
            self._selections.popitem(last=False)
        return result


@dataclass(frozen=True)
class DirectParameterLayout:
    """A complete contiguous logical tensor; adjacency/aliasing is permitted.

    This requirement concerns the injected weight, not gradient contiguity.
    A logical member view of a ParameterPack can satisfy the same requirement.
    """

    key: str
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key or self.key.strip() != self.key:
            raise ValueError("Direct parameter key must be a nonempty trimmed string")
        shape = tuple(self.shape)
        if any(type(size) is not int or size < 1 for size in shape):
            raise ValueError("Direct parameter shape requires positive integer dimensions")
        object.__setattr__(self, "shape", shape)

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "shape": list(self.shape), "storage": "contiguous"}


@dataclass(frozen=True)
class ParameterLayoutContract:
    """Complete layout requirements, resolved for a concrete module instance.

    Every parameter name, including aliases, must occur exactly once. Different
    names may alias the same direct tensor; distinct packed regions may not.
    A recipe identifies the declaration, not mathematical equivalence.
    """

    recipe: str
    direct: tuple[DirectParameterLayout, ...] = ()
    packs: tuple[ParameterPack, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.recipe, str) or not self.recipe or self.recipe.strip() != self.recipe:
            raise ValueError("Parameter layout recipe must be a nonempty trimmed string")
        direct, packs = tuple(self.direct), tuple(self.packs)
        if any(not isinstance(item, DirectParameterLayout) for item in direct):
            raise TypeError("Direct layouts require DirectParameterLayout entries")
        if any(not isinstance(item, ParameterPack) for item in packs):
            raise TypeError("Packed layouts require ParameterPack entries")
        if len({pack.name for pack in packs}) != len(packs):
            raise ValueError("Parameter layout pack names must be unique")
        keys = tuple(item.key for item in direct) + tuple(key for pack in packs for key in pack.keys)
        if len(set(keys)) != len(keys):
            raise ValueError("Parameter layout contract cannot duplicate or overlap parameter names")
        object.__setattr__(self, "direct", direct)
        object.__setattr__(self, "packs", packs)

    @property
    def kind(self) -> str:
        return "packed" if self.packs else "direct"

    def to_dict(self) -> dict[str, Any]:
        return {"recipe": self.recipe, "kind": self.kind,
                "direct": [item.to_dict() for item in self.direct],
                "packs": [pack.to_dict() for pack in self.packs]}


def get_parameter_layout_contract(module: Any) -> ParameterLayoutContract | None:
    """Read an explicit declaration; never infer a contract from live tensors.

    A custom module may implement parameter_layout_contract(). Builtin factories
    use declare_parameter_layout(), preserving the original module's type.
    None or absence means unknown, including for a module with no parameters.
    """
    declaration = getattr(module, "parameter_layout_contract", None)
    if declaration is not None:
        if not callable(declaration):
            raise TypeError("Module parameter_layout_contract must be callable")
        contract = declaration()
    else:
        contract = getattr(module, "_tierweave_parameter_layout_contract", None)
    if contract is not None and not isinstance(contract, ParameterLayoutContract):
        raise TypeError("Module parameter layout contract must be ParameterLayoutContract or None")
    return contract


def validate_parameter_layout_contract(module: Any) -> ParameterLayoutContract | None:
    """Check complete logical coverage and shapes without allocating tensor data."""
    contract = get_parameter_layout_contract(module)
    if contract is None:
        return None
    named_parameters = getattr(module, "named_parameters", None)
    if not callable(named_parameters):
        raise TypeError("A parameter layout contract requires named_parameters")
    parameters = dict(named_parameters(remove_duplicate=False))
    expected = {item.key: item.shape for item in contract.direct}
    expected.update((member.key, member.shape) for pack in contract.packs for member in pack.members)
    if set(expected) != set(parameters):
        missing, extra = sorted(set(parameters) - set(expected)), sorted(set(expected) - set(parameters))
        raise ValueError(f"Parameter layout contract must cover all parameters exactly; missing={missing}, extra={extra}")
    for key, shape in expected.items():
        if tuple(parameters[key].shape) != shape:
            raise ValueError(f"Parameter layout shape differs for {key!r}")
    packed_ids = [id(parameters[key]) for pack in contract.packs for key in pack.keys]
    if len(set(packed_ids)) != len(packed_ids):
        raise ValueError("Packed parameter regions cannot duplicate a tied parameter")
    legacy = getattr(module, "parameter_layouts", None)
    if legacy is not None:
        if not callable(legacy):
            raise TypeError("Module parameter_layouts must be callable")
        if tuple(legacy()) != contract.packs:
            raise ValueError("Module parameter_layouts differs from its complete layout contract")
    return contract


def declare_parameter_layout(module: Any, recipe: str | None, *,
                             packs: Sequence[ParameterPack] = ()) -> Any:
    """Explicitly declare packs plus contiguous logical parameters in a factory.

    Calling this helper asserts that every remaining parameter is used directly.
    It records names and shapes only; no weight or gradient is copied, inspected
    for numerical values, or replaced. Passing None declares an unknown layout.
    """
    packs = tuple(packs)
    if recipe is None:
        if packs:
            raise ValueError("An unknown layout cannot declare packed requirements")
        contract = None
    else:
        if any(not isinstance(pack, ParameterPack) for pack in packs):
            raise TypeError("Packed layouts require ParameterPack entries")
        packed = {key for pack in packs for key in pack.keys}
        direct = tuple(DirectParameterLayout(key, tuple(parameter.shape))
                       for key, parameter in module.named_parameters(remove_duplicate=False) if key not in packed)
        contract = ParameterLayoutContract(recipe, direct, packs)
    if getattr(module, "parameter_layout_contract", None) is not None:
        raise ValueError("A module with parameter_layout_contract() must declare through that method")
    module._tierweave_parameter_layout_contract = contract
    validate_parameter_layout_contract(module)
    return module


_views: ContextVar[Mapping[tuple[int, str], Any]] = ContextVar("tierweave_parameter_views", default={})


@contextmanager
def bind_parameter_views(views: Mapping[tuple[int, str], Any]) -> Iterator[None]:
    """Bind fresh autograd-connected views for exactly one functional call."""
    token = _views.set(dict(views))
    try:
        yield
    finally:
        _views.reset(token)


def get_parameter_view(module: Any, name: str) -> Any:
    """Return the planned compute view, or None for ordinary module execution."""
    return _views.get().get((id(module), name))


def parameter_transfer_blocks(
    parameters: Mapping[str, tuple[int, str]], layouts: Sequence[ParameterPack],
) -> tuple[tuple[str | None, int, str], ...]:
    """Plan typed transfer spans, including alignment gaps, without tensors.

    A pack occupies one block identified by its first member. A None identity
    is padding in that dtype's slot. Logical iteration order is preserved at
    each pack's first *declared* member, independent of where other members
    occur. Runtime allocation and slot admission use this exact calculation.
    Persistent arenas retain their separately validated no-padding geometry.
    """
    from .weights import WEIGHT_STORAGE_DTYPES

    widths = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}
    widths.update((dtype, 1) for dtype in WEIGHT_STORAGE_DTYPES - widths.keys())
    selected = tuple(layout for layout in layouts if layout.key_set.issubset(parameters))
    members = {key: layout for layout in selected for key in layout.keys}
    if len(members) != sum(len(layout.keys) for layout in selected):
        raise ValueError("Transfer parameter layouts cannot overlap")
    for layout in selected:
        dtype = parameters[layout.first_key][1]
        if any(parameters[member.key] != (member.numel, dtype) for member in layout.members):
            raise ValueError("Transfer parameter layouts require matching member sizes and one dtype")
    blocks, offsets = [], {}
    for key, (numel, dtype) in parameters.items():
        if type(numel) is not int or numel < 0 or dtype not in widths:
            raise ValueError("Transfer parameters require nonnegative element counts and supported storage dtypes")
        layout = members.get(key)
        if layout is not None and key != layout.first_key:
            continue
        offset = offsets.get(dtype, 0)
        if layout is not None:
            padding = (-(offset * widths[dtype])) % layout.alignment_bytes
            if padding:
                elements = padding // widths[dtype]
                blocks.append((None, elements, dtype))
                offset += elements
            numel = layout.numel
        blocks.append((key, numel, dtype))
        offsets[dtype] = offset + numel
    return tuple(blocks)


__all__ = ("DirectParameterLayout", "ParameterPack", "ParameterLayoutIndex", "ParameterLayoutContract",
           "declare_parameter_layout", "get_parameter_layout_contract", "validate_parameter_layout_contract",
           "get_parameter_view", "bind_parameter_views", "parameter_transfer_blocks")
