"""Bounded typed host and device slots with explicit retirement lifetimes."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from collections import OrderedDict
from threading import RLock
from typing import Any, Mapping, TypeVar
from weakref import ref

from .profiling import profile_lock, profile_span


_Handle = TypeVar("_Handle", bound="_IssuedHandle")


class _IssuedHandle:
    """Only the original handle may retire a reader or transfer at its issuer."""

    _owner: ref | None = None

    def _issued_by(self: _Handle, owner: Any) -> _Handle:
        # A copied record must not acquire a second right to retire the same
        # lease. Weak references keep completed handles from pinning a store.
        if self._owner is not None:
            raise RuntimeError("Handle already has an owner")
        self._owner = ref(owner)
        self._original = ref(self)
        return self

    def _require_owner(self, owner: Any = None) -> None:
        # Direct staging release needs only the original handle, even if the
        # issuing store is gone. Store operations also check the receiver.
        if self._owner is None or self._original() is not self or (owner is not None and self._owner() is not owner):
            raise RuntimeError("Handle is not the original issued by this owner")


@dataclass
class HostBatch(_IssuedHandle):
    tensors: dict[str, Any]
    nbytes: int
    pool: "PinnedPool"
    released: bool = False
    slot_group: str | None = None
    slot_index: int | None = None
    generation: int = 0
    canonical_views: dict[str, Any] = field(default_factory=dict)

    def release(self) -> None:
        """Call on CPU only after every transfer using these buffers completed."""
        self._require_owner(self.pool)
        with self.pool.lock:
            if self.released:
                return
            if self.slot_group is not None:
                slot = self.pool._slots[self.slot_group][self.slot_index]
                if not slot.active or slot.generation != self.generation:
                    raise RuntimeError("Stale buffer-slot lease")
                slot.active = False
                if not slot.persistent:
                    self.pool.allocated_bytes -= sum(
                        tensor.numel() * tensor.element_size() for tensor in slot.tensors.values()
                    )
                    slot.tensors.clear()
            self.tensors.clear()
            if hasattr(self.tensors, "_packed_views"):
                self.tensors._packed_views = None
            if hasattr(self.tensors, "_stable_storage_owner"):
                self.tensors._stable_storage_owner = None
            self.canonical_views.clear()
            self.pool.used_bytes -= self.nbytes
            self.pool.active_leases -= 1
            if self.slot_group is None:
                self.pool._dynamic_used_bytes -= self.nbytes
                self.pool.allocated_bytes -= self.nbytes
            self.released = True


@dataclass
class _BufferSlot:
    tensors: dict[str, Any]
    capacities: dict[str, int]
    persistent: bool = True
    active: bool = False
    generation: int = 0
    views: OrderedDict = field(default_factory=OrderedDict)


@dataclass(frozen=True)
class AllocationRecipe:
    """Tensor-free typed offsets for one payload schema, reusable across leases."""

    fields: tuple[tuple[Any, tuple[int, ...], Any, str, int, int], ...]
    required: tuple[tuple[str, int], ...]
    nbytes: int

    @classmethod
    def from_templates(cls, templates: Mapping[Any, Any]) -> AllocationRecipe:
        fields, required, size = [], {}, 0
        for name, tensor in templates.items():
            dtype = str(tensor.dtype).removeprefix("torch.")
            count = tensor.numel()
            offset = required.get(dtype, 0)
            fields.append((name, tuple(tensor.shape), tensor.dtype, dtype, offset, count))
            required[dtype] = offset + count
            size += count * tensor.element_size()
        return cls(tuple(fields), tuple(required.items()), size)


class PinnedPool:
    """Bounded, explicitly leased transfer storage; persistent CPU state is pageable.

    Allocations fail rather than silently pinning unbounded host memory. The
    task compiler must gate prefetch according to this budget. CPU execution
    uses ordinary host buffers and the same accounting. Device slots reuse the
    allocation/retirement mechanism with pin=False and an explicit device.
    """

    def __init__(self, capacity_bytes: int, *, pin: bool, device: Any = "cpu") -> None:
        if isinstance(capacity_bytes, bool) or not isinstance(capacity_bytes, int) or capacity_bytes <= 0:
            raise ValueError("Pinned staging capacity must be a positive integer")
        self.capacity_bytes = capacity_bytes
        self.pin = pin
        self.device = device
        self.used_bytes = 0
        self.active_leases = 0
        self._dynamic_used_bytes = 0
        self.peak_bytes = 0
        self.reserved_bytes = 0
        # Reserved capacity is an admission budget, not necessarily allocated
        # tensor storage. Lease-scoped groups allocate only while in use.
        self.allocated_bytes = 0
        self._slots: dict[str, list[_BufferSlot]] = {}
        self._recipes: OrderedDict[tuple[Any, ...], AllocationRecipe] = OrderedDict()
        self.lock = RLock()

    def allocation_recipe(self, templates: Mapping[Any, Any]) -> AllocationRecipe:
        """Cache metadata only; changing field names, shape or dtype selects a new recipe."""
        signature = tuple((name, tuple(tensor.shape), tensor.dtype) for name, tensor in templates.items())
        with self.lock:
            recipe = self._recipes.get(signature)
            if recipe is None:
                recipe = AllocationRecipe.from_templates(templates)
                self._recipes[signature] = recipe
                if len(self._recipes) > 256:
                    self._recipes.popitem(last=False)
            else:
                self._recipes.move_to_end(signature)
            return recipe

    def cached_views(self, batch: HostBatch, recipe: Any, build: Any) -> Any:
        """Reuse views only of persistent storage already owned by this pool.

        Temporary slots never retain a cached tensor after retirement. A slot's
        generation remains the authority for access, even on a cache hit.
        """
        batch._require_owner(self)
        if batch.released:
            raise RuntimeError("Stale buffer-slot lease")
        if batch.slot_group is None:
            return build()
        with self.lock:
            slot = self._slots[batch.slot_group][batch.slot_index]
            if batch.released or not slot.active or slot.generation != batch.generation:
                raise RuntimeError("Stale buffer-slot lease")
            if not slot.persistent:
                return build()
            value = slot.views.get(recipe)
            if value is None:
                value = build()
                slot.views[recipe] = value
                if len(slot.views) > 32:
                    slot.views.popitem(last=False)
            else:
                slot.views.move_to_end(recipe)
            return value

    def prepare(
        self, group: str, capacities: Mapping[str, int], count: int, *, persistent: bool = True,
    ) -> None:
        """Configure bounded typed slots at an idle initialization boundary.

        Persistent slots are preallocated. Lease-scoped slots reserve only an
        admission budget here, allocate the requested elements on acquisition,
        and return tensor storage to the allocator on release. Allocator caches
        may retain freed memory for reuse; no device cache flush is required.
        """
        import torch

        if not group or isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("Buffer groups need a name and a positive slot count")
        if not isinstance(persistent, bool):
            raise TypeError("Buffer persistence must be a bool")
        if any(isinstance(size, bool) or not isinstance(size, int) or size < 0 for size in capacities.values()):
            raise ValueError("Buffer capacities must be nonnegative element counts")
        capacities = {name: size for name, size in capacities.items() if size}
        with self.lock:
            if self.active_leases:
                raise RuntimeError("Configure buffer slots only at a drained boundary")
            if group in self._slots:
                slots = self._slots[group]
                if len(slots) != count or any(
                    slot.capacities != capacities or slot.persistent != persistent for slot in slots
                ):
                    raise ValueError("Buffer slots are already configured with a different layout")
                return
            size = sum(torch.empty((), dtype=getattr(torch, name)).element_size() * n
                       for name, n in capacities.items()) * count
            if self.reserved_bytes + size > self.capacity_bytes:
                raise MemoryError("Configured buffer slots exceed the byte budget")
            slots = []
            for _ in range(count):
                tensors = ({name: torch.empty(n, dtype=getattr(torch, name), device=self.device,
                                             pin_memory=self.pin)
                            for name, n in capacities.items()} if persistent else {})
                slots.append(_BufferSlot(tensors, dict(capacities), persistent=persistent))
            self._slots[group] = slots
            self.reserved_bytes += size
            if persistent:
                self.allocated_bytes += size

    def allocate(
        self, templates: Mapping[str, Any], *, copy: bool = False, group: str | None = None,
    ) -> HostBatch:
        """Reserve storage before copying, without holding the pool lock over a copy.

        The caller protects source tensors against concurrent mutation. An
        in-progress copy owns its destination lease just like a completed
        batch, so another worker cannot reuse its slot or exceed the budget.
        """
        templates = dict(templates)
        return self.allocate_recipe(self.allocation_recipe(templates),
                                    sources=templates if copy else None, group=group)

    def allocate_recipe(
        self, recipe: AllocationRecipe, *, sources: Mapping[Any, Any] | None = None,
        group: str | None = None,
    ) -> HostBatch:
        """Acquire a fresh lease using a previously compiled payload description."""
        import torch

        if not isinstance(recipe, AllocationRecipe):
            raise TypeError("Allocation requires an AllocationRecipe")
        copy = sources is not None
        templates = {} if sources is None else sources
        if copy and str(self.device) == "cpu" and any(
            template.device.type != "cpu" for template in templates.values()
        ):
            raise ValueError("CPU staging may only copy from a completed CPU tensor")
        if copy and (tuple(templates) != tuple(field[0] for field in recipe.fields) or any(
                tuple(templates[name].shape) != shape or templates[name].dtype != dtype
                for name, shape, dtype, _, _, _ in recipe.fields)):
            raise ValueError("Copy sources differ from the allocation recipe")
        size = recipe.nbytes
        required = dict(recipe.required)
        with profile_lock(self.lock, "staging.pool", group=group or "dynamic"):
            if group is None and size > self.capacity_bytes - self.reserved_bytes - self._dynamic_used_bytes:
                raise MemoryError("Unpooled staging exceeds capacity not reserved by reusable slots")
            if size > self.capacity_bytes - self.used_bytes:
                raise MemoryError(
                    f"Host staging needs {size} bytes; {self.used_bytes}/{self.capacity_bytes} "
                    "already leased. Increase the budget or reduce prefetch concurrency."
                )
            buffers: dict[str, Any] = {}
            slot = None
            slot_index = None
            if group is not None:
                if group not in self._slots:
                    raise RuntimeError(f"Buffer slots are not configured for {group!r}")
                for index, candidate in enumerate(self._slots[group]):
                    if not candidate.active and all(candidate.capacities.get(name, 0) >= n
                                                    for name, n in required.items()):
                        slot, slot_index = candidate, index
                        break
                if slot is None:
                    raise MemoryError(f"No free compatible buffer slot in {group!r}; wait for retirement")
            # Keep new storage local until all views succeed. Commit the lease
            # below before dropping the lock, including while copying.
            storage = slot.tensors if slot is not None else {}
            if slot is not None and not slot.persistent:
                storage = {name: torch.empty(n, dtype=getattr(torch, name), device=self.device,
                                             pin_memory=self.pin)
                           for name, n in required.items() if n}
            cached = None if slot is None or not slot.persistent else slot.views.get(recipe)
            if cached is not None:
                buffers = dict(cached)
            else:
                for name, shape, torch_dtype, dtype, offset, count in recipe.fields:
                    if slot is None:
                        buffers[name] = torch.empty(shape, dtype=torch_dtype, device=self.device, pin_memory=self.pin)
                    else:
                        if dtype not in storage:
                            storage[dtype] = torch.empty(0, dtype=torch_dtype, device=self.device, pin_memory=self.pin)
                        buffers[name] = storage[dtype].narrow(0, offset, count).view(shape)
                if slot is not None and slot.persistent:
                    slot.views[recipe] = dict(buffers)
                    if len(slot.views) > 32:
                        slot.views.popitem(last=False)
            batch = HostBatch(buffers, size, self, slot_group=group, slot_index=slot_index,
                              generation=slot.generation + 1 if slot is not None else 0)._issued_by(self)
            if slot is not None:
                if not slot.persistent:
                    slot.tensors = storage
                    self.allocated_bytes += size
                slot.active = True
                slot.generation = batch.generation
            self.used_bytes += size
            self.active_leases += 1
            if group is None:
                self._dynamic_used_bytes += size
                self.allocated_bytes += size
            self.peak_bytes = max(self.peak_bytes, self.used_bytes)
        try:
            if copy:
                span = (profile_span("staging.copy", "cpu_copy", bytes=size, group=group or "dynamic")
                        if str(self.device) == "cpu" else nullcontext())
                with span:
                    for name, template in templates.items():
                        buffers[name].copy_(template)
        except BaseException:
            batch.release()
            raise
        return batch
