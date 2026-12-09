"""Prepared PyTorch cache geometry and live views over runtime-owned storage.

This backend consumes validated host page assignments. Metadata belongs to one
reservation, is prepared once, and rejects in-place mutation. Views retain only
the reservation and state identity; page tensors are resolved through its live
allocation on each operation, never retained by a retired view.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from weakref import ref

from ...core.model_state import KVCacheSpec
from ...runtime.memory import PinnedPool


def allocate_kv_storage(specs: tuple[KVCacheSpec, ...], num_pages: int, page_size: int,
                        dtype: Any, device_operations: Any) -> Any:
    """Return the actual runtime lease; no second storage owner or facade."""
    import torch

    if not isinstance(dtype, torch.dtype) or dtype not in (
            torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("KV dtype must be float16, bfloat16, float32 or float64")
    templates = {(spec.key, kind): torch.empty(
        (num_pages, page_size, spec.num_heads, spec.head_dim), dtype=dtype, device="meta")
        for spec in specs for kind in ("key", "value")}
    capacity = sum(value.numel() * value.element_size() for value in templates.values())
    # Persistent writable storage must not inherit a caller's inference-tensor
    # restriction: later cache calls may legitimately use ordinary no_grad.
    with torch.inference_mode(False), torch.no_grad():
        return PinnedPool(capacity, pin=False, device=device_operations.device).allocate(templates)


@dataclass(frozen=True)
class PreparedKVBatch:
    block_table: Any
    lengths: tuple[int, ...]
    query_length: int
    positions: Any
    slot_mapping: Any
    phase: str
    history_slots: Any
    valid: Any
    pages: tuple[tuple[int, ...], ...]
    prepared: dict = field(default_factory=dict)
    _versions: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_versions", tuple(value._version for value in self._metadata()))

    def _metadata(self) -> tuple[Any, ...]:
        return (self.block_table, self.positions, self.slot_mapping, self.history_slots, self.valid)

    def validate(self) -> None:
        if any(value._version != version for value, version in zip(self._metadata(), self._versions)):
            raise RuntimeError("Prepared KV metadata was mutated; discard this reservation")


def prepare_kv_batch(pages: tuple[tuple[int, ...], ...], lengths: tuple[int, ...],
                     query_length: int, *, page_size: int, phase: str, device: Any) -> PreparedKVBatch:
    """Convert validated allocator metadata once, on the consuming task lane."""
    import torch

    width = max(len(row) for row in pages)
    table = [list(row) + [-1] * (width - len(row)) for row in pages]
    positions = [[length + offset for offset in range(query_length)] for length in lengths]
    slots = [[row[position // page_size] * page_size + position % page_size for position in indices]
             for row, indices in zip(pages, positions)]
    # Metadata remains versioned even when preparation runs under inference_mode.
    with torch.inference_mode(False), torch.no_grad():
        table_tensor = torch.tensor(table, dtype=torch.int32, device=device)
        positions_tensor = torch.tensor(positions, dtype=torch.int64, device=device)
        slot_tensor = torch.tensor(slots, dtype=torch.int64, device=device)
        index = torch.arange(max(lengths) + query_length, device=device)
        totals = torch.tensor(lengths, device=device) + query_length
        valid = index[None, :] < totals[:, None]
        selected = table_tensor[:, index // page_size].long()
        history_slots = torch.where(valid, selected * page_size + index % page_size, 0)
    return PreparedKVBatch(table_tensor, lengths, query_length, positions_tensor, slot_tensor,
                           phase, history_slots, valid, pages)


class PagedAttentionState:
    def __init__(self, reservation: Any, spec: KVCacheSpec) -> None:
        self._owner = ref(reservation)
        self.spec = spec

    @property
    def _reservation(self) -> Any:
        reservation = self._owner()
        if reservation is None:
            raise RuntimeError("Cache reservation has retired")
        reservation._ensure_live()
        return reservation

    def validate(self) -> None:
        self.batch.validate()

    @property
    def batch(self) -> PreparedKVBatch:
        return self._reservation.batch

    @property
    def positions(self) -> Any:
        self.validate()
        return self.batch.positions

    @property
    def dtype(self) -> Any:
        return self._reservation._cache.dtype

    @property
    def device(self) -> Any:
        return self._reservation._cache.device

    @property
    def page_size(self) -> int:
        return self._reservation._cache.page_size

    def _tensor(self, kind: str) -> Any:
        self.validate()
        return self._reservation._cache._storage.tensors[self.spec.key, kind]

    @property
    def key(self) -> Any:
        return self._tensor("key")

    @property
    def value(self) -> Any:
        return self._tensor("value")

    def append(self, key: Any, value: Any) -> None:
        import torch

        self.validate()
        if torch.is_grad_enabled():
            raise RuntimeError("KV cache writes require no_grad or inference_mode")
        shape = (*self.batch.positions.shape, self.spec.num_heads, self.spec.head_dim)
        if any(not isinstance(item, torch.Tensor) or tuple(item.shape) != shape
               or item.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
               or item.device != self.device for item in (key, value)):
            raise ValueError("Appended KV tensors must match state geometry, dtype and device")
        slots = self.batch.slot_mapping.reshape(-1)
        for target, source in ((self.key, key), (self.value, value)):
            target.view(-1, self.spec.num_heads, self.spec.head_dim).index_copy_(
                0, slots, source.reshape(-1, *shape[2:]).to(dtype=self.dtype))

    def read(self) -> tuple[Any, Any, Any]:
        self.validate()
        batch = self.batch
        shape = (*batch.history_slots.shape, self.spec.num_heads, self.spec.head_dim)
        values = tuple(tensor.view(-1, self.spec.num_heads, self.spec.head_dim)
                       [batch.history_slots.reshape(-1)].view(shape).masked_fill(~batch.valid[..., None, None], 0)
                       for tensor in (self.key, self.value))
        return (*values, batch.valid)

    @property
    def supports_attention(self) -> bool:
        return self.spec.key in self._reservation._cache.backends

    def attention(self, query: Any, key: Any, value: Any) -> Any:
        self.validate()
        backend = self._reservation._cache.backends.get(self.spec.key)
        if backend is None:
            raise ValueError("This attention state has no prepared kernel backend")
        return backend.run(self, query, key, value)


__all__ = ("allocate_kv_storage", "PreparedKVBatch", "PagedAttentionState", "prepare_kv_batch")
