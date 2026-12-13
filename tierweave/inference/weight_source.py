"""Bind shared reshard copies to immutable CPU compute-weight sources."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from os import PathLike
from typing import Any, Protocol, runtime_checkable

from ..resharding.layout import Layout, Shard, Slot, TensorLayout
from ..resharding.planner import plan_reshard


def _cpu_tensor(value: Any) -> None:
    import torch

    if (not isinstance(value, torch.Tensor) or value.is_nested or value.layout != torch.strided
            or value.device.type != "cpu" or value.is_quantized or value.numel() == 0):
        raise ValueError("A compute weight must be a nonempty dense CPU tensor")


def _check_conversion(source_dtype: str, target_dtype: str) -> None:
    if target_dtype in ("float16", "bfloat16", "float32"):
        if source_dtype in ("float16", "bfloat16", "float32", "float64"):
            return
    elif source_dtype == target_dtype:
        return
    raise ValueError(f"Weight source dtype {source_dtype!r} cannot load into {target_dtype!r}")


def _region(value, offset, extent):
    return value[tuple(slice(start, start + size) for start, size in zip(offset, extent))]


@runtime_checkable
class WeightReader(Protocol):
    """One consistent source generation visible from every target participant."""

    @property
    def layout(self) -> Layout: ...

    def read(self, slot: Slot, offset: tuple[int, ...], extent: tuple[int, ...]) -> Any:
        """Return the requested CPU rectangle in the declared source dtype."""
        ...


@dataclass(frozen=True)
class WeightSource:
    """An immutable generation's layout and synchronous noncollective rectangle reader.

    read(slot, offset, extent) returns a dense CPU tensor in the source dtype,
    with exactly the requested shape. The reader must keep each returned rectangle
    stable until the next read. Source replicas declared on one shard are interchangeable.
    """

    layout: Layout
    read: Callable[[Slot, tuple[int, ...], tuple[int, ...]], Any]

    def __post_init__(self):
        if not isinstance(self.layout, Layout) or not callable(self.read):
            raise TypeError("WeightSource requires a Layout and a rectangle reader")

    @classmethod
    def from_mapping(cls, layout: Layout, values: Mapping[Slot, Any]) -> WeightSource:
        """Bind slot-local CPU tensors to an explicit source layout without copying them."""
        if not isinstance(layout, Layout) or not isinstance(values, Mapping):
            raise TypeError("Expected a source Layout and slot-to-tensor mapping")
        values = dict(values)
        slots = set()
        for tensor in layout.tensors:
            for shard in tensor.shards:
                for slot in shard.slots:
                    slots.add(slot)
                    if slot not in values:
                        raise ValueError(f"Missing source weight slot {slot!r}")
                    value = values[slot]
                    _cpu_tensor(value)
                    if (tuple(value.shape) != shard.local_shape
                            or str(value.dtype).removeprefix("torch.") != tensor.dtype):
                        raise ValueError(f"Source slot {slot!r} differs from its declared shape or dtype")
        if slots != values.keys():
            raise ValueError("Undeclared source weight slots")
        return cls(layout, lambda slot, offset, extent: _region(values[slot], offset, extent))

    @classmethod
    def from_full(cls, source: Mapping[str, Any] | str | PathLike[str]) -> WeightSource:
        """Declare one complete tensor per canonical model name in a mapping or weights-only file."""
        if isinstance(source, (str, PathLike)):
            import torch

            source = torch.load(source, map_location="cpu", weights_only=True)
        if not isinstance(source, Mapping):
            raise TypeError("Full weights must be a canonical parameter mapping")
        tensors, slots = [], {}
        for name, value in source.items():
            if type(name) is not str or not name or name.strip() != name:
                raise ValueError("Canonical model parameter names must be nonempty strings")
            _cpu_tensor(value)
            slot = Slot(0, name)
            shape = tuple(value.shape)
            tensors.append(TensorLayout(("weight", name), shape, str(value.dtype).removeprefix("torch."),
                                        (Shard.full(shape, (slot,)),)))
            slots[slot] = value
        return cls(Layout(tuple(tensors)), lambda slot, offset, extent: _region(slots[slot], offset, extent))


def _target_layout(adapter, source_dtypes, layout, participant):
    """Bind this adapter's parameters to target regions in the source dtype."""
    declarations = getattr(adapter, "parameter_sharding", {})
    explicit = {}
    if layout is not None:
        if not isinstance(layout, Layout):
            raise TypeError("target_layout must be a Layout")
        for tensor in layout.tensors:
            for shard in tensor.shards:
                slots = tuple(slot for slot in shard.slots if slot.participant == participant)
                if slots:
                    local = shard if slots == shard.slots else Shard(shard.local_shape, shard.pieces, slots)
                    explicit.update((slot.key, (tensor, local)) for slot in slots)
        extra = explicit.keys() - adapter.parameters.keys()
        if extra:
            raise ValueError(f"Unexpected target model parameters: {sorted(extra)}")
        missing = adapter.parameters.keys() - explicit.keys()
        if missing:
            raise ValueError(f"Missing target model parameters: {sorted(missing)}")

    placements = defaultdict(list)
    for name, value in adapter.parameters.items():
        slot = Slot(participant, name)
        shape = tuple(value.shape)
        dtype = str(adapter.parameter_dtypes[name]).removeprefix("torch.")
        identity, global_shape = ("weight", name), shape
        declared_shard = None
        if name in declarations:
            _, declared = declarations[name]
            global_shape = declared.global_shape
            declared_shard = Shard.from_parameter_shard(declared, (slot,))
        if name in explicit:
            tensor, shard = explicit[name]
            if tensor.dtype != dtype:
                raise ValueError(f"Target weight {name!r} differs from the model parameter dtype")
            if declared_shard is not None and (
                    global_shape != tensor.global_shape or not declared_shard.same_mapping(shard)):
                raise ValueError(f"Target weight {name!r} differs from the model's declared partition")
            identity, global_shape = tensor.id, tensor.global_shape
        else:
            shard = declared_shard if declared_shard is not None else Shard.full(shape, (slot,))
        if shard.local_shape != shape:
            raise ValueError(f"Target weight {name!r} differs from the model parameter shape")
        if identity not in source_dtypes:
            raise ValueError(f"Missing source tensor {identity!r}")
        source_dtype = source_dtypes[identity]
        _check_conversion(source_dtype, dtype)
        if slot == shard.slots[0]:  # Check each local replica and emit its shard once.
            placements[identity, global_shape, source_dtype].append(shard)

    return Layout(tuple(TensorLayout(identity, shape, dtype, tuple(shards))
                        for (identity, shape, dtype), shards in placements.items()))


def planned_values(adapter, source, target_layout, participant):
    """Compile before allocating, then assemble one destination-local parameter at a time."""
    import torch

    source_layout, read_region = source.layout, source.read
    if not isinstance(source_layout, Layout) or not callable(read_region):
        raise TypeError("A weight reader must provide a Layout and callable read")
    if participant is None:
        parallel = getattr(adapter, "parallel", None)
        participant = 0 if parallel is None else parallel.group.ranks[parallel.rank]
    if type(participant) is not int or participant < 0:
        raise ValueError("target_participant must be a nonnegative integer")
    source_dtypes = {tensor.id: tensor.dtype for tensor in source_layout.tensors}
    target = _target_layout(adapter, source_dtypes, target_layout, participant)
    plan = plan_reshard(source_layout, target)
    copies = defaultdict(list)
    for copy in plan.copies:
        copies[copy.target_slot].append(copy)

    def read(copy):
        part = read_region(copy.source_slots[0], copy.source_offset, copy.extent)
        _cpu_tensor(part)
        source_dtype = str(part.dtype).removeprefix("torch.")
        if tuple(part.shape) != copy.extent or source_dtype != source_dtypes[copy.tensor_id]:
            raise ValueError(f"Reader returned an incompatible rectangle for {copy.tensor_id!r}")
        return part.detach()

    def materialize(name, shape):
        local_copies = copies[Slot(participant, name)]
        if len(local_copies) == 1:
            # The plan covers the entire target; registration copies this view directly.
            return read(local_copies[0])
        result = torch.empty(shape, device="cpu", dtype=adapter.parameter_dtypes[name])
        for copy in local_copies:
            _region(result, copy.target_offset, copy.extent).copy_(read(copy))
        return result

    return ((name, materialize(name, tuple(value.shape))) for name, value in adapter.parameters.items())


__all__ = ("WeightReader", "WeightSource")
