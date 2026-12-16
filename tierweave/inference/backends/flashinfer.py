"""Prepared FlashInfer paged attention and its bounded workspace ownership.

The adapter constructs one backend per fixed head/dtype/device geometry. Calls
are serialized through completion by its inference engine; direct callers must
provide equivalent ordering for shared workspace, metadata and KV. Pinned host
source fencing alone is not a whole-call completion fence. Native resources and
explicit stable KV bindings live here; request views stay with the active reservation.
Wrappers only retain slices of backend-owned metadata storage, bounded by the
attached cache capacity. No invocation tensor is borrowed into a later call.
"""
from __future__ import annotations

from functools import partial
from typing import Any, Mapping

from ...core.model_state import KVCacheSpec
from ...runtime.memory import PinnedPool


_DEFAULT_WORKSPACE_BYTES = 32 << 20
_INT32_MAX = (1 << 31) - 1


def _check_limits(*limits: int | None) -> None:
    if any(value is not None and (type(value) is not int or value < 1) for value in limits):
        raise ValueError("FlashInfer cache and batch limits must be positive integers")


def _reference_capacity(num_pages: int, page_size: int, max_batch_size: int | None,
                        max_seq_len: int | None) -> int:
    # After copy-on-write, each of r appending rows has at least one
    # private page. Any row can reference at most P - r + 1 pages, and
    # no more than its context limit L. The bound r * min(L, P - r + 1)
    # grows linearly up to P - L + 1, then follows a concave parabola.
    rows = min(num_pages, max_batch_size or num_pages)
    limit = num_pages if max_seq_len is None else (max_seq_len + page_size - 1) // page_size
    peak = min(rows, max(num_pages - limit + 1, (num_pages + 1) // 2))
    return peak * min(limit, num_pages - peak + 1)


def supports_auto(spec: KVCacheSpec, dtype: Any, device_operations: Any, *,
                  num_pages: int | None = None, page_size: int | None = None,
                  max_batch_size: int | None = None, max_seq_len: int | None = None) -> bool:
    """Setup-only admission without tensors, wrappers or kernel execution.

    Keep automatic selection within the common paged-attention geometry. This
    checks the installed public interface, not availability of every JIT binary;
    failures during native preparation or execution still propagate to callers.
    Explicit selection retains the backend's own, potentially wider admission.
    """
    _check_limits(num_pages, page_size, max_batch_size, max_seq_len)
    if num_pages is not None and page_size is not None and (
            num_pages * page_size > _INT32_MAX
            or _reference_capacity(num_pages, page_size, max_batch_size, max_seq_len) > _INT32_MAX):
        return False
    device = device_operations.device
    if (not isinstance(spec, KVCacheSpec) or spec.schema != "attention.kv.nhd.v1"
            or spec.head_dim not in (64, 128, 256) or device.type != "cuda"):
        return False
    import inspect
    import torch

    if (dtype not in (torch.float16, torch.bfloat16) or torch.version.hip is not None
            or not torch.cuda.is_available()):
        return False
    capability = torch.cuda.get_device_capability(device)
    if capability < ((8, 0) if dtype == torch.bfloat16 else (7, 5)):
        return False
    try:
        from flashinfer import BatchDecodeWithPagedKVCacheWrapper, BatchPrefillWithPagedKVCacheWrapper
        from flashinfer.page import append_paged_kv_cache
    except (ImportError, OSError):
        return False
    if not callable(append_paged_kv_cache) or not all(
        callable(factory) and all(callable(getattr(factory, name, None)) for name in ("plan", "run"))
        for factory in (BatchDecodeWithPagedKVCacheWrapper, BatchPrefillWithPagedKVCacheWrapper)
    ):
        return False
    try:
        parameters = inspect.signature(BatchDecodeWithPagedKVCacheWrapper).parameters
    except (TypeError, ValueError):
        return False
    return all(name in parameters and parameters[name].kind != inspect.Parameter.POSITIONAL_ONLY
               for name in ("kv_layout", "use_cuda_graph", "paged_kv_indptr_buffer",
                            "paged_kv_indices_buffer", "paged_kv_last_page_len_buffer"))


def default_decode_graph_batches(max_batch_size: int, num_pages: int) -> tuple[int, ...]:
    """Bound automatic graph shapes without probing a device or loading kernels."""
    if any(type(value) is not int or value < 1 for value in (max_batch_size, num_pages)):
        raise ValueError("Decode graph bounds must be positive integers")
    capacity = min(max_batch_size, num_pages)
    batches = tuple(1 << exponent for exponent in range(capacity.bit_length()))
    return batches if batches[-1] == capacity else (*batches, capacity)


def _graph_batches(values: tuple[int, ...], capacity: int | None = None) -> tuple[int, ...]:
    if (not isinstance(values, tuple) or any(type(value) is not int or value < 1 for value in values)
            or len(set(values)) != len(values)):
        raise ValueError("decode_graph_batch_sizes must be distinct positive integers in a tuple")
    if capacity is not None and any(value > capacity for value in values):
        raise ValueError("Decode graph batch exceeds the prepared cache batch capacity")
    return values


def _workspace_counts(workspace_bytes: int) -> dict[str, int]:
    if type(workspace_bytes) is not int or workspace_bytes < 1:
        raise ValueError("workspace_bytes must be a positive integer")
    return {phase: workspace_bytes for phase in ("prefill", "decode")}


def _metadata_counts(num_pages: int, page_size: int, max_batch_size: int | None,
                     max_seq_len: int | None) -> dict[str, int]:
    _check_limits(num_pages, page_size, max_batch_size, max_seq_len)
    if num_pages is None or page_size is None:
        raise ValueError("FlashInfer cache capacity requires num_pages and page_size")
    rows = min(num_pages, max_batch_size or num_pages)
    references = _reference_capacity(num_pages, page_size, max_batch_size, max_seq_len)
    tokens = num_pages * page_size
    if tokens > _INT32_MAX or references > _INT32_MAX:
        raise ValueError("FlashInfer cache addresses and page reference offsets must fit int32")
    if max_seq_len is not None:
        tokens = min(tokens, rows * max_seq_len)
    return {"indptr": rows + 1, "indices": references, "last": rows,
            "qo_indptr": rows + 1, "rows": tokens, "positions": tokens}


def describe_memory(*, num_pages: int, page_size: int,
                    max_batch_size: int | None = None, max_seq_len: int | None = None,
                    workspace_bytes: int = _DEFAULT_WORKSPACE_BYTES,
                    decode_graph_batch_sizes: tuple[int, ...] = ()) -> dict[str, int | None]:
    """The same explicit allocation geometry used by native preparation.

    Native wrapper-private allocations are not specified by the public kernel
    API and remain unknown. This function imports no tensor or kernel library.
    """
    counts = _metadata_counts(num_pages, page_size, max_batch_size, max_seq_len)
    metadata_bytes = 4 * sum(counts.values())
    _graph_batches(decode_graph_batch_sizes, counts["last"])
    return {"workspace": sum(_workspace_counts(workspace_bytes).values()),
            "metadata": metadata_bytes, "host.metadata": metadata_bytes, "native_workspace": None}


def _check_device(torch: Any, device: Any, dtype: Any) -> None:
    if device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_available():
        raise ValueError("FlashInfer requires an available NVIDIA CUDA device")
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("FlashInfer requires explicit float16 or bfloat16 computation")


def _attention(append, wrapper, metadata, pages, query, key, value):
    """Launch only append and attention on an already planned wrapper."""
    import torch

    rows, positions, indptr, indices, last = metadata
    flattened = tuple(tensor.reshape(-1, *tensor.shape[-2:]).contiguous() for tensor in (query, key, value))
    with torch.inference_mode(False), torch.no_grad():
        append(flattened[1], flattened[2], rows, positions, pages, indices, indptr, last, kv_layout="NHD")
        return wrapper.run(flattened[0], pages).reshape(query.shape)


class FlashInferBackend:
    """Fixed workspaces and wrappers; close only after runtime completion.

    ``nbytes`` counts the workspaces and cache-bounded planning metadata. Native wrappers may
    allocate additional implementation-private planning/scratch buffers; these
    remain external backend overhead, not KV pool payload. Changing geometry or
    device requires rebuilding the backend; changed page/length metadata is
    replanned once per invocation and reused by its compatible layers.
    """

    # Both eager and captured attention read paged KV directly.
    requires_torch_indices = False
    memory_depends_on_batch_size = True

    def __init__(self, spec: KVCacheSpec, dtype: Any, device_operations: Any, *,
                 workspace_bytes: int = _DEFAULT_WORKSPACE_BYTES,
                 decode_graph_batch_sizes: tuple[int, ...] = ()) -> None:
        import torch

        if not isinstance(spec, KVCacheSpec) or spec.schema != "attention.kv.nhd.v1":
            raise ValueError("FlashInfer requires the attention.kv.nhd.v1 state schema")
        workspace_counts = _workspace_counts(workspace_bytes)
        self._graph_batches = _graph_batches(decode_graph_batch_sizes)
        self.device, self.dtype = device_operations.device, dtype
        self._operations = device_operations
        self._prepare_drain_error = None
        self.num_heads, self.head_dim = spec.num_heads, spec.head_dim
        _check_device(torch, self.device, self.dtype)
        try:
            from flashinfer import BatchDecodeWithPagedKVCacheWrapper, BatchPrefillWithPagedKVCacheWrapper
            from flashinfer.page import append_paged_kv_cache
        except (ImportError, OSError) as error:
            raise ImportError("Cached flashinfer attention requires a compatible external flashinfer-python installation") from error
        self._append = append_paged_kv_cache
        self._closed = False
        self._wrappers: dict[str, Any] = {}
        self._decode_wrappers = {}
        self._pages = {}
        self._planned_call = None
        self._decode_factory = BatchDecodeWithPagedKVCacheWrapper
        self._geometry: tuple[int, int] | None = None
        self._metadata = None
        self._host_metadata = None
        self._host_event = self._host_upload = None
        self._plan_signature = self._layout_signature = None
        self._plan_generation = 0
        self._pool = PinnedPool(sum(workspace_counts.values()), pin=False, device=self.device)
        templates = {phase: torch.empty(count, dtype=torch.uint8, device="meta")
                     for phase, count in workspace_counts.items()}
        # These buffers outlive this Python context and may later be written
        # from no_grad, even if construction itself runs in inference_mode.
        with torch.inference_mode(False), torch.no_grad():
            self._storage = self._pool.allocate(templates)
        try:
            with torch.inference_mode(False), torch.cuda.device(self.device), torch.no_grad():
                for phase, factory in (("prefill", BatchPrefillWithPagedKVCacheWrapper),
                                       ("decode", BatchDecodeWithPagedKVCacheWrapper)):
                    workspace = self._storage.tensors[phase]
                    workspace.zero_()
                    self._wrappers[phase] = factory(workspace, kv_layout="NHD")
        except BaseException:
            # Construction precedes runtime graph ownership; retire initialized
            # workspace only after the native setup stream has completed.
            complete = self._operations.complete_external_event
            if complete is not None:
                try:
                    complete(None, resources=(self,))
                except BaseException as cause:
                    self._prepare_drain_error = cause
                    raise
            self._wrappers.clear()
            self._storage.release()
            raise

    @property
    def nbytes(self) -> int:
        return (self._pool.allocated_bytes + (0 if self._metadata is None else self._metadata.pool.allocated_bytes)
                + (0 if self._host_metadata is None else self._host_metadata.pool.allocated_bytes))

    def _wait_host_metadata(self) -> None:
        """Protect pinned upload sources even between direct backend calls."""
        if self._host_upload is None:
            return
        try:
            if self._host_upload is not self._host_event or not self._host_event.query():
                self._operations.complete_external_event(self._host_upload, resources=(self,))
        except BaseException as error:
            from ...runtime.backends.device import IncompleteNativeCompletion

            failure = IncompleteNativeCompletion("FlashInfer metadata upload completion was not confirmed")
            self._prepare_drain_error = failure
            failure.retain((self,))
            raise failure from error
        self._host_upload = None

    def prepare_cache(self, num_pages: int, page_size: int,
                      tensors: Mapping[str, tuple[Any, Any]], *,
                      max_batch_size: int | None = None, max_seq_len: int | None = None) -> None:
        """Bind one cache's fixed capacity before execution, without page data.

        Forked rows can reference the same prefix pages. Their append
        slots stay disjoint. Direct callers without batch or sequence
        bounds reserve for every append that can fit in the page pool.
        """
        import torch

        if self._closed:
            raise RuntimeError("FlashInfer backend is closed")
        if self._prepare_drain_error is not None:
            raise RuntimeError("FlashInfer preparation completion was not confirmed") from self._prepare_drain_error
        counts = _metadata_counts(num_pages, page_size, max_batch_size, max_seq_len)
        _graph_batches(self._graph_batches, counts["last"])
        geometry = (num_pages, page_size)
        if self._geometry is not None:
            if geometry != self._geometry or any(count > self._metadata.tensors[name].numel()
                                                 for name, count in counts.items()):
                raise ValueError("FlashInfer cache geometry changed; rebuild the backend")
            if self._graph_batches and (self._pages.keys() != tensors.keys() or any(
                    original.data_ptr() != current.data_ptr() for key, pair in tensors.items()
                    for original, current in zip(self._pages[key], pair))):
                raise ValueError("Prepared decode graphs belong to one cache allocation")
            return
        if self._graph_batches and not tensors:
            raise ValueError("Decode graphs require explicit cache storage at preparation")
        templates = {name: torch.empty(count, dtype=torch.int32, device="meta") for name, count in counts.items()}
        pool = PinnedPool(sum(counts.values()) * 4, pin=False, device=self.device)
        with torch.inference_mode(False), torch.no_grad():
            self._metadata = pool.allocate(templates)
            host_pool = PinnedPool(sum(counts.values()) * 4, pin=self._operations.pin_host_memory, device="cpu")
            self._host_metadata = host_pool.allocate(templates)
        if self._operations.pin_host_memory:
            with torch.cuda.device(self.device):
                self._host_event = torch.cuda.Event()
        self._geometry = geometry
        if not self._graph_batches:
            return
        self._pages = dict(tensors)
        storage = self._metadata.tensors
        workspace = self._storage.tensors["decode"]
        try:
            with torch.cuda.device(self.device), torch.inference_mode(False), torch.no_grad():
                for batch in self._graph_batches:
                    metadata = (storage["rows"][:batch], storage["positions"][:batch], storage["indptr"][:batch + 1],
                                storage["indices"], storage["last"][:batch])
                    wrapper = self._decode_factory(workspace, kv_layout="NHD", use_cuda_graph=True,
                        paged_kv_indptr_buffer=metadata[2], paged_kv_indices_buffer=metadata[3],
                        paged_kv_last_page_len_buffer=metadata[4])
                    self._decode_wrappers[batch] = wrapper, metadata
        finally:
            # A constructor can enqueue work and fail before returning its wrapper.
            complete = self._operations.complete_external_event
            if complete is not None:
                try:
                    complete(None, resources=(self, tensors))
                except BaseException as cause:
                    self._prepare_drain_error = cause
                    raise

    def prepare_decode(self, batch_size: int) -> None:
        """Plan disjoint unused KV pages immediately before model capture at setup."""
        if batch_size not in self._decode_wrappers:
            raise ValueError("Decode shape was not prepared for this FlashInfer backend")
        self._plan("decode", 1, (0,) * batch_size, tuple((row,) for row in range(batch_size)))

    def decode_binding(self, state_key: str, batch_size: int):
        """Return a stable device calculation and its read-only and mutable storage."""
        wrapper, metadata = self._decode_wrappers[batch_size]
        pages = self._pages[state_key]
        return (partial(_attention, self._append, wrapper, metadata, pages),
                metadata, (self._storage.tensors["decode"], *pages))

    def plan_metadata(self, batch: Any) -> None:
        """Prepare the current invocation on its compute lane, before model forward."""
        self._plan(batch.phase, batch.query_length, batch.lengths, batch.pages)
        batch.prepared[id(self)] = self._plan_generation

    def _plan(self, phase, query_length, lengths, pages):
        import torch

        if self._closed:
            raise RuntimeError("FlashInfer backend is closed")
        if self._prepare_drain_error is not None:
            raise RuntimeError("FlashInfer preparation completion was not confirmed") from self._prepare_drain_error
        if self._metadata is None:
            raise RuntimeError("Prepare FlashInfer cache capacity before execution")
        rows_count = len(lengths)
        fixed = self._decode_wrappers.get(rows_count) if phase == "decode" else None
        wrapper = fixed[0] if fixed is not None else self._wrappers[phase]
        signature = (id(wrapper), phase, query_length, lengths, pages)
        if self._plan_signature == signature:
            return
        self._wait_host_metadata()
        self._plan_signature = self._planned_call = None
        self._plan_generation += 1
        _, page_size = self._geometry
        counts = tuple((length + query_length + page_size - 1) // page_size for length in lengths)
        tokens_count, references = rows_count * query_length, sum(counts)
        storage = self._metadata.tensors
        if (rows_count > storage["last"].numel() or references > storage["indices"].numel()
                or tokens_count > storage["rows"].numel()):
            raise ValueError("FlashInfer batch exceeds the prepared cache metadata capacity")
        layout = pages, counts, query_length
        changed_layout = layout != self._layout_signature
        self._layout_signature = None
        host = self._host_metadata.tensors
        host_indptr, host_last = host["indptr"][:rows_count + 1], host["last"][:rows_count]
        if changed_layout:
            page_ids = tuple(page for row, count in zip(pages, counts) for page in row[:count])
            host["indices"][:references].copy_(torch.tensor(page_ids, dtype=torch.int32, device="cpu"))
        # Fill host scheduling metadata with array operations; per-row tensor
        # indexing costs several microseconds per element on the host.
        import numpy as np

        length_array = np.asarray(lengths, dtype=np.int32)
        indptr_host = host_indptr.numpy()
        indptr_host[0] = 0
        np.cumsum(counts, dtype=np.int32, out=indptr_host[1:])
        host_last.numpy()[:] = (length_array + (query_length - 1)) % page_size + 1
        if phase == "prefill":
            host["qo_indptr"].numpy()[:rows_count + 1] = np.arange(0, tokens_count + 1, query_length, dtype=np.int32)
        positions_host = host["positions"].numpy()[:tokens_count]
        if query_length == 1:
            positions_host[:] = length_array
        else:
            offsets = np.arange(query_length, dtype=np.int32)
            np.add(length_array[:, None], offsets, out=positions_host.reshape(rows_count, query_length))
        if changed_layout:
            rows_host = host["rows"].numpy()[:tokens_count].reshape(rows_count, query_length)
            rows_host[:] = np.arange(rows_count, dtype=np.int32)[:, None]
        rows, positions = storage["rows"][:tokens_count], storage["positions"][:tokens_count]
        indptr = storage["indptr"][:rows_count + 1]
        indices = storage["indices"][:references]
        last = storage["last"][:rows_count]
        non_blocking = self._operations.pin_host_memory
        if self._host_event is not None:
            self._host_upload = torch.cuda.current_stream(self.device)
        try:
            if changed_layout:
                indices.copy_(host["indices"][:references], non_blocking=non_blocking)
                rows.copy_(host["rows"][:tokens_count], non_blocking=non_blocking)
            positions.copy_(host["positions"][:tokens_count], non_blocking=non_blocking)
            if fixed is None:
                indptr.copy_(host_indptr, non_blocking=non_blocking)
                last.copy_(host_last, non_blocking=non_blocking)
            # Fixed wrappers upload host scheduling metadata into their prepared device buffers.
            with torch.inference_mode(False), torch.no_grad():
                if phase == "decode":
                    wrapper.plan(host_indptr if fixed is not None else indptr, indices,
                                 host_last if fixed is not None else last, self.num_heads, self.num_heads,
                                 self.head_dim, page_size, q_data_type=self.dtype, kv_data_type=self.dtype,
                                 non_blocking=non_blocking)
                else:
                    qo_indptr = storage["qo_indptr"][:rows_count + 1]
                    qo_indptr.copy_(host["qo_indptr"][:rows_count + 1], non_blocking=non_blocking)
                    wrapper.plan(qo_indptr, indptr, indices, last, self.num_heads, self.num_heads,
                                 self.head_dim, page_size, causal=True,
                                 q_data_type=self.dtype, kv_data_type=self.dtype)
        finally:
            if self._host_upload is not None:
                self._host_event.record(self._host_upload)
                self._host_upload = self._host_event
        self._planned_call = wrapper, (rows, positions, indptr, indices, last)
        self._layout_signature = layout
        self._plan_signature = signature

    def validate_plan(self, batch: Any) -> None:
        if self._prepare_drain_error is not None:
            raise RuntimeError("FlashInfer preparation completion was not confirmed") from self._prepare_drain_error
        if self._planned_call is None or batch.prepared.get(id(self)) != self._plan_generation:
            raise RuntimeError("Prepare current FlashInfer metadata before model forward")

    def run(self, state: Any, query: Any, key: Any, value: Any) -> Any:
        import torch

        if self._closed:
            raise RuntimeError("FlashInfer backend is closed")
        if torch.is_grad_enabled() or torch.is_autocast_enabled("cuda"):
            raise RuntimeError("FlashInfer cache execution requires disabled gradients and explicit precision")
        state.validate()
        batch = state.batch
        shape = (len(batch.lengths), batch.query_length, self.num_heads, self.head_dim)
        if (state.spec.num_heads != self.num_heads or state.spec.head_dim != self.head_dim
                or state.dtype != self.dtype or state.device != self.device
                or any(not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape
                       or tensor.dtype != self.dtype or tensor.device != self.device for tensor in (query, key, value))):
            raise ValueError("FlashInfer input/state geometry, dtype and device differ from the prepared backend")
        pages = (state.key, state.value)
        if self._geometry != (pages[0].shape[0], state.page_size):
            raise ValueError("FlashInfer state differs from the prepared cache capacity")
        self.validate_plan(batch)
        wrapper, metadata = self._planned_call
        return _attention(self._append, wrapper, metadata, pages, query, key, value)

    def close(self) -> None:
        if self._closed:
            return
        if self._prepare_drain_error is not None:
            raise RuntimeError("FlashInfer preparation completion was not confirmed; resources remain retained") from self._prepare_drain_error
        self._wait_host_metadata()
        self._pages.clear()
        self._planned_call = None
        self._decode_wrappers.clear()
        self._wrappers.clear()
        if self._metadata is not None:
            self._metadata.release()
        if self._host_metadata is not None:
            self._host_metadata.release()
        self._host_event = self._host_upload = None
        self._plan_signature = self._layout_signature = None
        self._storage.release()
        self._closed = True


__all__ = ("FlashInferBackend", "describe_memory", "supports_auto", "default_decode_graph_batches")
