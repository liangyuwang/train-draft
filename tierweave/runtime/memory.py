"""Bounded typed transfer slots shared by weight loads and training updates."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from threading import RLock
from typing import Any, Mapping

from .profiling import profile_lock, profile_span


@dataclass
class HostBatch:
    tensors: dict[str, Any]
    nbytes: int
    pool: "PinnedPool"
    released: bool = False
    slot_group: str | None = None
    slot_index: int | None = None
    generation: int = 0

    def release(self) -> None:
        """Call on CPU only after every transfer using these buffers completed."""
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
        self.lock = RLock()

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
        import torch

        templates = dict(templates)
        if copy and str(self.device) == "cpu" and any(
            template.device.type != "cpu" for template in templates.values()
        ):
            raise ValueError("CPU staging may only copy from a completed CPU tensor")
        size = sum(t.numel() * t.element_size() for t in templates.values())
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
                required: dict[str, int] = {}
                for template in templates.values():
                    dtype = str(template.dtype).removeprefix("torch.")
                    required[dtype] = required.get(dtype, 0) + template.numel()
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
            offsets: dict[str, int] = {}
            for name, template in templates.items():
                if slot is None:
                    buffers[name] = torch.empty(
                        tuple(template.shape), dtype=template.dtype, device=self.device, pin_memory=self.pin
                    )
                else:
                    dtype = str(template.dtype).removeprefix("torch.")
                    offset = offsets.get(dtype, 0)
                    if dtype not in storage:
                        # Empty payload fields still have typed zero-size views.
                        storage[dtype] = torch.empty(0, dtype=template.dtype, device=self.device,
                                                     pin_memory=self.pin)
                    buffers[name] = storage[dtype].narrow(0, offset, template.numel()).view(template.shape)
                    offsets[dtype] = offset + template.numel()
            if slot is not None:
                if not slot.persistent:
                    slot.tensors = storage
                    self.allocated_bytes += size
                slot.active = True
                slot.generation += 1
            self.used_bytes += size
            self.active_leases += 1
            if group is None:
                self._dynamic_used_bytes += size
                self.allocated_bytes += size
            self.peak_bytes = max(self.peak_bytes, self.used_bytes)
            batch = HostBatch(buffers, size, self, slot_group=group, slot_index=slot_index,
                              generation=slot.generation if slot is not None else 0)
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
