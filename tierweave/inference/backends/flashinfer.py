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

from typing import Any, Mapping

from ...core.model_state import KVCacheSpec
from ...runtime.memory import PinnedPool


_DEFAULT_WORKSPACE_BYTES = 32 << 20


def supports_auto(spec: KVCacheSpec, dtype: Any, device_operations: Any, *,
                  num_pages: int | None = None, page_size: int | None = None) -> bool:
    """Setup-only admission without tensors, wrappers or kernel execution.

    Keep automatic selection within the common paged-attention geometry. This
    checks the installed public interface, not availability of every JIT binary;
    failures during native preparation or execution still propagate to callers.
    Explicit selection retains the backend's own, potentially wider admission.
    """
    if any(value is not None and (type(value) is not int or value < 1)
           for value in (num_pages, page_size)):
        raise ValueError("FlashInfer cache capacity must have positive pages and page_size")
    if num_pages is not None and page_size is not None and num_pages * page_size > (1 << 31) - 1:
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


def _graph_batches(values: tuple[int, ...], num_pages: int | None = None) -> tuple[int, ...]:
    if (not isinstance(values, tuple) or any(type(value) is not int or value < 1 for value in values)
            or len(set(values)) != len(values)):
        raise ValueError("decode_graph_batch_sizes must be distinct positive integers in a tuple")
    if num_pages is not None and any(value > num_pages for value in values):
        raise ValueError("Decode graph batch exceeds the cache page capacity")
    return values


def _workspace_counts(workspace_bytes: int) -> dict[str, int]:
    if type(workspace_bytes) is not int or workspace_bytes < 1:
        raise ValueError("workspace_bytes must be a positive integer")
    return {phase: workspace_bytes for phase in ("prefill", "decode")}


def _metadata_counts(num_pages: int, page_size: int) -> dict[str, int]:
    if any(type(value) is not int or value < 1 for value in (num_pages, page_size)):
        raise ValueError("FlashInfer cache capacity must have positive pages and page_size")
    if num_pages * page_size > (1 << 31) - 1:
        raise ValueError("FlashInfer cache addresses must fit int32")
    return {"indptr": num_pages + 1, "indices": num_pages, "last": num_pages,
            "qo_indptr": num_pages + 1, "rows": num_pages * page_size,
            "positions": num_pages * page_size}


def describe_memory(*, num_pages: int, page_size: int,
                    workspace_bytes: int = _DEFAULT_WORKSPACE_BYTES,
                    decode_graph_batch_sizes: tuple[int, ...] = (),
                    spec: KVCacheSpec | None = None, dtype_bytes: int | None = None,
                    state_count: int = 1) -> dict[str, int | None]:
    """The same explicit allocation geometry used by native preparation.

    Native wrapper-private allocations are not specified by the public kernel
    API and remain unknown. This function imports no tensor or kernel library.
    """
    metadata_bytes = 4 * sum(_metadata_counts(num_pages, page_size).values())
    result = {"workspace": sum(_workspace_counts(workspace_bytes).values()),
              "metadata": metadata_bytes, "host.metadata": metadata_bytes,
              "native_workspace": None}
    batches = _graph_batches(decode_graph_batch_sizes, num_pages)
    if batches:
        if spec is None or dtype_bytes is None:
            raise ValueError("Decode graph sizing requires cache geometry and dtype_bytes")
        # Three current q/k/v inputs and one output; KV/metadata stay in place.
        result["decode_graph.payload"] = 4 * sum(batches) * spec.num_heads * spec.head_dim * dtype_bytes * state_count
        result["decode_graph.native_pool"] = None
    return result


def _check_device(torch: Any, device: Any, dtype: Any) -> None:
    if device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_available():
        raise ValueError("FlashInfer requires an available NVIDIA CUDA device")
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("FlashInfer requires explicit float16 or bfloat16 computation")


class FlashInferBackend:
    """Fixed workspaces and wrappers; close only after runtime completion.

    ``nbytes`` counts the workspaces and cache-bounded planning metadata. Native wrappers may
    allocate additional implementation-private planning/scratch buffers; these
    remain external backend overhead, not KV pool payload. Changing geometry or
    device requires rebuilding the backend; changed page/length metadata is
    replanned once per invocation and reused by its compatible layers.
    """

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
        self._graphs = {}
        self._cache_bindings = None
        self._last_graph = None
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
                + (0 if self._host_metadata is None else self._host_metadata.pool.allocated_bytes)
                + sum(graph.nbytes for graph in self._graphs.values()))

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
                      tensors: Mapping[str, tuple[Any, Any]]) -> None:
        """Bind one cache's fixed capacity before execution, without page data.

        First-stage sequences have disjoint pages. Consequently a nonempty
        batch has at most num_pages rows/page references and at most
        num_pages * page_size appended tokens. Shared-prefix allocators need
        their own explicitly larger reference-capacity contract.
        """
        import torch

        if self._closed:
            raise RuntimeError("FlashInfer backend is closed")
        if self._prepare_drain_error is not None:
            raise RuntimeError("FlashInfer preparation completion was not confirmed") from self._prepare_drain_error
        counts = _metadata_counts(num_pages, page_size)
        _graph_batches(self._graph_batches, num_pages)
        geometry = (num_pages, page_size)
        bindings = {key: tuple(value.data_ptr() for value in pages) for key, pages in tensors.items()}
        if self._geometry is not None:
            if geometry != self._geometry:
                raise ValueError("FlashInfer cache geometry changed; rebuild the backend")
            if self._graph_batches and bindings != self._cache_bindings:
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
        self._cache_bindings = bindings
        if not self._graph_batches:
            return
        from ...runtime.backends.device import IncompleteNativeCompletion
        from ...runtime.backends.graphs import prepare_cuda_graph

        storage = self._metadata.tensors
        host = self._host_metadata.tensors
        workspace = self._storage.tensors["decode"]
        # This new cache has no live sequences. Synthetic append preparation
        # touches only its unused pages; normal replay appends current K/V.
        with torch.cuda.device(self.device), torch.inference_mode(False), torch.no_grad():
            try:
                for batch in self._graph_batches:
                    indptr, indices, last = storage["indptr"][:batch + 1], storage["indices"], storage["last"][:batch]
                    wrapper = self._decode_factory(workspace, kv_layout="NHD", use_cuda_graph=True,
                        paged_kv_indptr_buffer=indptr, paged_kv_indices_buffer=indices,
                        paged_kv_last_page_len_buffer=last)
                    self._decode_wrappers[batch] = wrapper
                    rows, positions = storage["rows"][:batch], storage["positions"][:batch]
                    host_indptr, host_last = host["indptr"][:batch + 1], host["last"][:batch]
                    torch.arange(batch + 1, out=host_indptr)
                    torch.arange(num_pages, out=host["indices"])
                    torch.arange(batch, out=host["rows"][:batch])
                    host["positions"][:batch].zero_()
                    host_last.fill_(1)
                    for target, source in ((indices, host["indices"]), (rows, host["rows"][:batch]),
                                           (positions, host["positions"][:batch])):
                        target.copy_(source, non_blocking=self._operations.pin_host_memory)
                    wrapper.plan(host_indptr, indices[:batch], host_last, self.num_heads, self.num_heads,
                                 self.head_dim, page_size, q_data_type=self.dtype, kv_data_type=self.dtype,
                                 non_blocking=self._operations.pin_host_memory)
                    for key, pages in tensors.items():
                        query = torch.zeros((batch, self.num_heads, self.head_dim), dtype=self.dtype, device=self.device)

                        def calculate(query, key, value, rows, positions, indptr, indices, last,
                                      wrapper=wrapper, pages=pages, append=self._append):
                            append(key, value, rows, positions, pages, indices, indptr, last, kv_layout="NHD")
                            return wrapper.run(query, pages)

                        self._graphs[key, batch] = prepare_cuda_graph(calculate,
                            (query, query.clone(), query.clone(), rows, positions, indptr, indices, last),
                            borrowed_inputs=(3, 4, 5, 6, 7), resources=(workspace, *pages))
            except IncompleteNativeCompletion as cause:
                self._prepare_drain_error = cause
                cause.retain((self, tensors))
                raise
            finally:
                # A plan can enqueue native work before the first graph exists.
                # Its source/workspace lifetimes need the same confirmed drain
                # as capture, including failures during wrapper/query setup.
                complete = self._operations.complete_external_event
                if complete is not None:
                    try:
                        complete(None, resources=(self, tensors))
                    except BaseException as cause:
                        self._prepare_drain_error = cause
                        raise
        # Preparation used synthetic metadata, not a live reservation's plan.
        self._plan_generation += 1

    def run(self, state: Any, query: Any, key: Any, value: Any) -> Any:
        import torch

        if self._closed:
            raise RuntimeError("FlashInfer backend is closed")
        if self._prepare_drain_error is not None:
            raise RuntimeError("FlashInfer preparation completion was not confirmed") from self._prepare_drain_error
        if self._metadata is None:
            raise RuntimeError("Prepare FlashInfer cache capacity before execution")
        if torch.is_grad_enabled() or torch.is_autocast_enabled("cuda"):
            raise RuntimeError("FlashInfer cache execution requires disabled gradients and explicit precision")
        state.validate()
        batch = state.batch
        shape = (len(batch.lengths), batch.query_length, self.num_heads, self.head_dim)
        if (state.spec.num_heads != self.num_heads or state.spec.head_dim != self.head_dim
                or state.dtype != self.dtype or state.device != self.device
                or any(not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape
                       or tensor.dtype != self.dtype or tensor.device != self.device
                       for tensor in (query, key, value))):
            raise ValueError("FlashInfer input/state geometry, dtype and device differ from the prepared backend")
        pages = (state.key, state.value)
        if self._geometry != (pages[0].shape[0], state.page_size):
            raise ValueError("FlashInfer state differs from the prepared cache capacity")
        graph = self._graphs.get((state.spec.key, len(batch.lengths))) if batch.phase == "decode" else None
        if graph is not None and tuple(value.data_ptr() for value in pages) != self._cache_bindings[state.spec.key]:
            raise ValueError("Prepared decode graphs belong to one cache allocation")
        wrapper = self._decode_wrappers[len(batch.lengths)] if graph is not None else self._wrappers[batch.phase]
        if self._last_graph is not None:
            # Includes graph -> eager and changes of batch variant. Workspace,
            # page metadata and KV writes must follow the previous native use.
            self._last_graph.wait()
        # The invocation stores only scalar plan dimensions. Native wrappers
        # retain our fixed storage views, never batch.positions or page tables.
        plan_key = (id(self), "flashinfer.plan")
        plan = batch.prepared.get(plan_key)
        dimensions = None if plan is None or plan[0] != self._plan_generation else plan[1:]
        storage = self._metadata.tensors
        if dimensions is None:
            signature = (id(wrapper), batch.phase, batch.query_length, batch.lengths, batch.pages)
            if self._plan_signature is not None and self._plan_signature[0] == signature:
                dimensions = self._plan_signature[1]
            else:
                totals = tuple(length + batch.query_length for length in batch.lengths)
                counts = tuple((length + state.page_size - 1) // state.page_size for length in totals)
                rows_count, tokens_count, references = len(totals), len(totals) * batch.query_length, sum(counts)
                if (rows_count > self._geometry[0] or references > self._geometry[0]
                        or tokens_count > storage["rows"].numel()):
                    raise ValueError("FlashInfer batch exceeds the prepared cache metadata capacity")
                dimensions = rows_count, tokens_count, references
                self._wait_host_metadata()
                # Native scheduling may depend on exact lengths, not just page
                # counts. Keep only one exact plan; failed updates invalidate it.
                self._plan_generation += 1
                self._plan_signature = None
                layout = batch.pages, counts, batch.query_length
                changed_layout = layout != self._layout_signature
                self._layout_signature = None
                host = self._host_metadata.tensors
                host_indptr, host_last = host["indptr"][:rows_count + 1], host["last"][:rows_count]
                if changed_layout:
                    # Materialize only changed page layouts, in one CPU copy;
                    # avoid a Python/Tensor dispatch for every page reference.
                    page_ids = tuple(page for row, count in zip(batch.pages, counts) for page in row[:count])
                    host["indices"][:references].copy_(torch.tensor(page_ids, dtype=torch.int32))
                offset = 0
                host_indptr[0] = 0
                host["qo_indptr"][0] = 0
                for row, (length, total, count) in enumerate(zip(batch.lengths, totals, counts)):
                    start, end = row * batch.query_length, (row + 1) * batch.query_length
                    if changed_layout:
                        host["rows"][start:end].fill_(row)
                    offset += count
                    host_indptr[row + 1] = offset
                    host_last[row] = (total - 1) % state.page_size + 1
                    host["qo_indptr"][row + 1] = end
                    torch.arange(length, total, out=host["positions"][start:end])
                indptr = storage["indptr"][:rows_count + 1]
                indices = storage["indices"][:references]
                last = storage["last"][:rows_count]
                if self._host_event is not None:
                    self._host_upload = torch.cuda.current_stream(self.device)
                try:
                    if changed_layout:
                        indices.copy_(host["indices"][:references], non_blocking=self._operations.pin_host_memory)
                        storage["rows"][:tokens_count].copy_(host["rows"][:tokens_count],
                                                            non_blocking=self._operations.pin_host_memory)
                    storage["positions"][:tokens_count].copy_(host["positions"][:tokens_count],
                                                             non_blocking=self._operations.pin_host_memory)
                    if graph is None:
                        indptr.copy_(host_indptr, non_blocking=self._operations.pin_host_memory)
                        last.copy_(host_last, non_blocking=self._operations.pin_host_memory)
                    # Graph wrappers own fixed device buffers. Host planning
                    # avoids their indptr/length D2H readback; indices already
                    # use our persistent device buffer. Ordinary wrappers keep
                    # device inputs so upstream .to(device) cannot allocate them.
                    with torch.inference_mode(False), torch.no_grad():
                        if batch.phase == "decode":
                            wrapper.plan(host_indptr if graph is not None else indptr, indices,
                                         host_last if graph is not None else last, self.num_heads, self.num_heads,
                                         self.head_dim, state.page_size, q_data_type=self.dtype, kv_data_type=self.dtype,
                                         non_blocking=self._operations.pin_host_memory)
                        else:
                            qo_indptr = storage["qo_indptr"][:rows_count + 1]
                            qo_indptr.copy_(host["qo_indptr"][:rows_count + 1], non_blocking=self._operations.pin_host_memory)
                            wrapper.plan(qo_indptr, indptr, indices, last, self.num_heads, self.num_heads,
                                         self.head_dim, state.page_size, causal=True,
                                         q_data_type=self.dtype, kv_data_type=self.dtype)
                finally:
                    if self._host_upload is not None:
                        self._host_event.record(self._host_upload)
                        self._host_upload = self._host_event
                self._layout_signature = layout
                self._plan_signature = signature, dimensions
            batch.prepared[plan_key] = (self._plan_generation, *dimensions)
        rows_count, tokens_count, references = dimensions
        indptr, indices, last = (storage["indptr"][:rows_count + 1], storage["indices"][:references],
                                storage["last"][:rows_count])
        rows, positions = storage["rows"][:tokens_count], storage["positions"][:tokens_count]
        flattened = tuple(tensor.reshape(-1, self.num_heads, self.head_dim).contiguous()
                          for tensor in (query, key, value))
        with torch.inference_mode(False), torch.no_grad():
            if graph is not None:
                operands = (*flattened, rows, positions, indptr, storage["indices"], last)
                if graph.matches(operands):
                    self._last_graph = graph
                    return graph(*operands).reshape(shape)
            self._append(flattened[1], flattened[2], rows, positions, pages, indices, indptr, last, kv_layout="NHD")
            return wrapper.run(flattened[0], pages).reshape(shape)

    def close(self) -> None:
        if self._closed:
            return
        if self._prepare_drain_error is not None:
            raise RuntimeError("FlashInfer preparation completion was not confirmed; resources remain retained") from self._prepare_drain_error
        self._wait_host_metadata()
        # A failed drain keeps both the graphs and their borrowed storage alive.
        for graph in self._graphs.values():
            graph.close()
        self._graphs.clear()
        self._last_graph = None
        self._cache_bindings = None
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
