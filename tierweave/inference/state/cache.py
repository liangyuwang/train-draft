"""Bounded paged KV ownership with atomic sequence reservations.

PagedKVCache owns one runtime allocation for all state specs. Page IDs identify
the same sequence positions in each spec's separate K/V storage. Reservations
own append ranges until the engine observes actual completion and commits or
rolls back the whole batch. There is no prefix sharing, eviction or offload.
Model-facing views are invocation data; retired views must never be reused.
"""
from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType
from typing import Any, Mapping

from ...core.model_state import AttentionState, KVCacheSpec
from ...runtime.backends.device import prepare_device_operations
from ..backends.torch import PagedAttentionState, PreparedKVBatch, allocate_kv_storage, prepare_kv_batch


def _positive(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _sequence_id(value: Any) -> str:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError("Sequence ID must be nonempty trimmed text")
    return value


def validate_cache_geometry(specs: tuple[KVCacheSpec, ...], num_pages: int,
                            page_size: int, max_seq_len: int) -> None:
    """The same tensor-free admission for preparation and actual allocation."""
    if not isinstance(specs, tuple) or not specs or any(not isinstance(spec, KVCacheSpec) for spec in specs):
        raise TypeError("KV specs must be a nonempty tuple of KVCacheSpec values")
    if len({spec.key for spec in specs}) != len(specs):
        raise ValueError("KV specs must have unique state keys")
    if any(spec.schema != "attention.kv.nhd.v1" for spec in specs):
        raise ValueError("PagedKVCache supports attention.kv.nhd.v1 only")
    for name, value in (("num_pages", num_pages), ("page_size", page_size), ("max_seq_len", max_seq_len)):
        _positive(value, name)
    if num_pages > (1 << 31) - 1 or num_pages * page_size > (1 << 63) - 1:
        raise ValueError("KV page addresses exceed the supported integer range")


@dataclass
class _Sequence:
    pages: tuple[int, ...] = ()
    length: int = 0
    reservation: CacheReservation | None = None


class PagedKVCache:
    """Fixed-capacity KV pages for one immutable model content version.

    ``nbytes`` counts physically allocated K/V payloads, not invocation metadata
    or kernel workspace. A single dynamic PinnedPool lease owns these tensors;
    close retires it without leaving persistent pool slots. Only CPU/CUDA dense
    floating NHD pages are supported. Mutating configuration or raw page tensors
    outside an active view is outside this ownership contract.
    """

    def __init__(self, specs: tuple[KVCacheSpec, ...], *, num_pages: int, page_size: int,
                 max_seq_len: int, dtype: Any, device: Any, model_version: int = 0,
                 backends: Mapping[str, Any] | None = None) -> None:
        validate_cache_geometry(specs, num_pages, page_size, max_seq_len)
        self.num_pages, self.page_size, self.max_seq_len = num_pages, page_size, max_seq_len
        if type(model_version) is not int or model_version < 0:
            raise ValueError("model_version must be a nonnegative integer")
        self.device_operations = prepare_device_operations(device)
        self.specs, self.dtype, self.device = specs, dtype, self.device_operations.device
        self.backends = MappingProxyType(dict(backends or {}))
        if set(self.backends) - {spec.key for spec in specs}:
            raise ValueError("Kernel backend bindings must name declared cache states")
        if any(any(not callable(getattr(backend, name, None)) for name in ("run", "prepare_cache", "close"))
               for backend in self.backends.values() if backend is not None):
            raise TypeError("Cache kernel backends must implement prepare_cache, run and close")
        self._requires_torch_indices = any(getattr(self.backends.get(spec.key), "requires_torch_indices", True)
                                           is not False for spec in specs)
        self._backend_instances = tuple({id(value): value for value in self.backends.values() if value is not None}.values())
        self._metadata_planners = tuple(backend.plan_metadata for backend in self._backend_instances
                                        if callable(getattr(backend, "plan_metadata", None)))
        self._model_version = model_version
        self._sequences: dict[str, _Sequence] = {}
        self._free_pages = list(reversed(range(num_pages)))
        self._reservations: set[CacheReservation] = set()
        self._prepared_views: dict[int, CacheReservation] = {}
        self._closed = False
        self._lock = RLock()
        self._storage = allocate_kv_storage(specs, num_pages, page_size, dtype, self.device_operations)
        try:
            for backend in self._backend_instances:
                tensors = {key: (self._storage.tensors[key, "key"], self._storage.tensors[key, "value"])
                           for key, value in self.backends.items() if value is backend}
                backend.prepare_cache(num_pages, page_size, tensors)
        except BaseException:
            self.close()
            raise

    @property
    def model_version(self) -> int:
        return self._model_version

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def num_free_pages(self) -> int:
        with self._lock:
            return len(self._free_pages)

    @property
    def used_pages(self) -> int:
        with self._lock:
            return 0 if self._closed else self.num_pages - len(self._free_pages)

    @property
    def nbytes(self) -> int:
        with self._lock:
            return self._storage.pool.allocated_bytes

    def prepared_batch(self, views: Mapping[str, AttentionState]) -> PreparedKVBatch | None:
        """Recognize this cache's live canonical views without inspecting caller mappings."""
        with self._lock:
            reservation = self._prepared_views.get(id(views))
            if reservation is not None and reservation._views is views:
                return reservation._batch
            return None

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("KV cache is closed")

    def create(self, sequence_id: str) -> None:
        """Create an empty sequence; physical pages are reserved on append."""
        sequence_id = _sequence_id(sequence_id)
        with self._lock:
            self._ensure_open()
            if sequence_id in self._sequences:
                raise ValueError(f"Sequence {sequence_id!r} already exists")
            self._sequences[sequence_id] = _Sequence()

    def release(self, sequence_id: str) -> None:
        """Release an idle sequence after all its actual device work has ended."""
        sequence_id = _sequence_id(sequence_id)
        with self._lock:
            self._ensure_open()
            sequence = self._sequences[sequence_id]
            if sequence.reservation is not None:
                raise RuntimeError("Cannot release a sequence with an active reservation")
            self._free_pages.extend(sequence.pages)
            del self._sequences[sequence_id]

    def length(self, sequence_id: str) -> int:
        """Return committed length; an in-flight append is not yet visible."""
        sequence_id = _sequence_id(sequence_id)
        with self._lock:
            self._ensure_open()
            return self._sequences[sequence_id].length

    def reserve(self, sequence_ids: tuple[str, ...], query_length: int) -> CacheReservation:
        """Reserve the entire batch, or fail without changing any sequence/page.

        Sequences may have different prefix lengths, but all append the same
        positive query length. Overlapping reservations of one sequence are
        rejected even if its existing last page has spare slots.
        """
        if not isinstance(sequence_ids, tuple) or not sequence_ids:
            raise ValueError("sequence_ids must be a nonempty tuple")
        for sequence_id in sequence_ids:
            _sequence_id(sequence_id)
        if len(set(sequence_ids)) != len(sequence_ids):
            raise ValueError("A cache batch cannot repeat a sequence ID")
        query_length = _positive(query_length, "query_length")
        with self._lock:
            self._ensure_open()
            sequences = tuple(self._sequences[key] for key in sequence_ids)
            counts = []
            for sequence in sequences:
                if sequence.reservation is not None:
                    raise RuntimeError("Sequence already has an active reservation")
                length = sequence.length + query_length
                if length > self.max_seq_len:
                    raise ValueError("Appending exceeds max_seq_len")
                counts.append((length + self.page_size - 1) // self.page_size - len(sequence.pages))
            required = sum(counts)
            if required > len(self._free_pages):
                raise MemoryError(f"KV append needs {required} pages; {len(self._free_pages)} are free")
            end, new_pages = len(self._free_pages), []
            for count in counts:
                new_pages.append(tuple(reversed(self._free_pages[end - count:end])))
                end -= count
            pages = tuple(sequence.pages + added for sequence, added in zip(sequences, new_pages))
            reservation = CacheReservation(self, sequence_ids, sequences, tuple(new_pages), pages, query_length)
            self._reservations.add(reservation)
            del self._free_pages[end:]
            for sequence, reserved in zip(sequences, pages):
                sequence.pages, sequence.reservation = reserved, reservation
            return reservation

    def close(self) -> None:
        """Retire physical storage once every reservation has completed."""
        with self._lock:
            if self._closed:
                return
            if self._reservations:
                raise RuntimeError("Cannot close a KV cache with active reservations")
            # Retire native wrappers borrowing pages before releasing their storage.
            for backend in self._backend_instances:
                backend.close()
            self._storage.release()
            self._sequences.clear()
            self._free_pages.clear()
            self._closed = True


class CacheReservation:
    """One batch's append transaction; completion is the engine's responsibility.

    Call views on the runtime worker so its metadata follows the consuming CUDA
    stream. Only after all readers/writers actually finish may the engine call
    commit on success, or rollback on failure. Rollback restores logical history
    and new-page ownership; unwritten/failed tail values remain inaccessible.
    """

    def __init__(self, cache: PagedKVCache, sequence_ids: tuple[str, ...], sequences: tuple[_Sequence, ...],
                 new_pages: tuple[tuple[int, ...], ...], pages: tuple[tuple[int, ...], ...],
                 query_length: int) -> None:
        self._cache, self.sequence_ids, self.query_length = cache, sequence_ids, query_length
        self._sequences, self._new_pages, self._pages = sequences, new_pages, pages
        self._old_pages = tuple(sequence.pages for sequence in sequences)
        self._lengths = tuple(sequence.length for sequence in sequences)
        self._active = True
        self._batch: PreparedKVBatch | None = None
        self._views: Mapping[str, AttentionState] | None = None

    @property
    def active(self) -> bool:
        return self._active

    def _ensure_live(self) -> None:
        if not self._active or self._cache.closed:
            raise RuntimeError("Cache reservation has retired")

    @property
    def batch(self) -> PreparedKVBatch:
        self._ensure_live()
        if self._batch is None:
            raise RuntimeError("Create reservation views on the runtime worker before accessing metadata")
        return self._batch

    @property
    def positions(self) -> Any:
        return self.batch.positions

    def views(self, phase: str) -> Mapping[str, AttentionState]:
        """Build metadata once for this invocation; all state specs share it."""
        if phase not in ("prefill", "decode") or (phase == "decode" and self.query_length != 1):
            raise ValueError("KV phase must be prefill or single-token decode")
        cache = self._cache
        with cache._lock:
            self._ensure_live()
            if self._batch is None:
                self._batch = prepare_kv_batch(self._pages, self._lengths, self.query_length,
                                               page_size=cache.page_size, phase=phase, device=cache.device,
                                               requires_torch_indices=cache._requires_torch_indices)
                self._views = MappingProxyType({spec.key: PagedAttentionState(self, spec) for spec in cache.specs})
            elif self._batch.phase != phase:
                raise ValueError("Reservation views are already bound to another phase")
            for plan_metadata in cache._metadata_planners:
                plan_metadata(self._batch)
            cache._prepared_views[id(self._views)] = self
            return self._views

    def commit(self) -> None:
        """Publish every appended length together, after successful completion."""
        self._finish(commit=True)

    def rollback(self) -> None:
        """Discard this append after completion; committed prefixes stay intact."""
        self._finish(commit=False)

    def _finish(self, *, commit: bool) -> None:
        cache = self._cache
        with cache._lock:
            self._ensure_live()
            for sequence, old_length, old_pages, new_pages in zip(
                    self._sequences, self._lengths, self._old_pages, self._new_pages):
                if commit:
                    sequence.length = old_length + self.query_length
                else:
                    sequence.pages = old_pages
                    cache._free_pages.extend(new_pages)
                sequence.reservation = None
            cache._reservations.remove(self)
            cache._prepared_views.pop(id(self._views), None)
            self._active = False
            self._batch = self._views = None


__all__ = ("PagedKVCache", "CacheReservation")
