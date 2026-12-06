"""Prepared FlashInfer paged attention and its bounded workspace ownership.

The adapter constructs one backend per fixed head/dtype/device geometry. Calls
are serialized by its inference engine. Only workspace and wrapper objects live
here; request views and page tensors stay with the active cache reservation.
Wrappers only retain slices of backend-owned metadata storage, bounded by the
attached cache capacity. No invocation tensor is borrowed into a later call.
"""
from __future__ import annotations

from typing import Any

from ...core.model_state import KVCacheSpec
from ...runtime.memory import PinnedPool


_DEFAULT_WORKSPACE_BYTES = 32 << 20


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
                    workspace_bytes: int = _DEFAULT_WORKSPACE_BYTES) -> dict[str, int | None]:
    """The same explicit allocation geometry used by native preparation.

    Native wrapper-private allocations are not specified by the public kernel
    API and remain unknown. This function imports no tensor or kernel library.
    """
    return {"workspace": sum(_workspace_counts(workspace_bytes).values()),
            "metadata": 4 * sum(_metadata_counts(num_pages, page_size).values()),
            "native_workspace": None}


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
                 workspace_bytes: int = _DEFAULT_WORKSPACE_BYTES) -> None:
        import torch

        if not isinstance(spec, KVCacheSpec) or spec.schema != "attention.kv.nhd.v1":
            raise ValueError("FlashInfer requires the attention.kv.nhd.v1 state schema")
        workspace_counts = _workspace_counts(workspace_bytes)
        self.device, self.dtype = device_operations.device, dtype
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
        self._geometry: tuple[int, int] | None = None
        self._metadata = None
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
            torch.cuda.synchronize(self.device)
            self._wrappers.clear()
            self._storage.release()
            raise

    @property
    def nbytes(self) -> int:
        return self._pool.allocated_bytes + (0 if self._metadata is None else self._metadata.pool.allocated_bytes)

    def prepare_cache(self, num_pages: int, page_size: int) -> None:
        """Bind one cache's fixed capacity before execution, without page data.

        First-stage sequences have disjoint pages. Consequently a nonempty
        batch has at most num_pages rows/page references and at most
        num_pages * page_size appended tokens. Shared-prefix allocators need
        their own explicitly larger reference-capacity contract.
        """
        import torch

        if self._closed:
            raise RuntimeError("FlashInfer backend is closed")
        counts = _metadata_counts(num_pages, page_size)
        geometry = (num_pages, page_size)
        if self._geometry is not None:
            if geometry != self._geometry:
                raise ValueError("FlashInfer cache geometry changed; rebuild the backend")
            return
        templates = {name: torch.empty(count, dtype=torch.int32, device="meta") for name, count in counts.items()}
        pool = PinnedPool(sum(counts.values()) * 4, pin=False, device=self.device)
        with torch.inference_mode(False), torch.no_grad():
            self._metadata = pool.allocate(templates)
        self._geometry = geometry

    def run(self, state: Any, query: Any, key: Any, value: Any) -> Any:
        import torch

        if self._closed:
            raise RuntimeError("FlashInfer backend is closed")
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
        wrapper = self._wrappers[batch.phase]
        # The invocation stores only scalar plan dimensions. Native wrappers
        # retain our fixed storage views, never batch.positions or page tables.
        plan_key = (id(self), "flashinfer.plan")
        plan = batch.prepared.get(plan_key)
        dimensions = None if plan is None or plan[0] != self._plan_generation else plan[1:]
        storage = self._metadata.tensors
        if dimensions is None:
            totals = tuple(length + batch.query_length for length in batch.lengths)
            counts = tuple((length + state.page_size - 1) // state.page_size for length in totals)
            offsets = [0]
            for count in counts:
                offsets.append(offsets[-1] + count)
            rows_count, tokens_count, references = len(totals), len(totals) * batch.query_length, offsets[-1]
            if (rows_count > self._geometry[0] or references > self._geometry[0]
                    or tokens_count > storage["rows"].numel()):
                raise ValueError("FlashInfer batch exceeds the prepared cache metadata capacity")
            dimensions = rows_count, tokens_count, references
            # Even a failed plan can overwrite scratch used by a previous live
            # reservation. Invalidate its record before touching shared storage.
            self._plan_generation += 1
            indptr = storage["indptr"][:rows_count + 1]
            indices = storage["indices"][:references]
            last = storage["last"][:rows_count]
            indptr.copy_(torch.tensor(offsets, dtype=torch.int32))
            last.copy_(torch.tensor([(length - 1) % state.page_size + 1 for length in totals], dtype=torch.int32))
            for row, count in enumerate(counts):
                indices[offsets[row]:offsets[row + 1]].copy_(batch.block_table[row, :count])
                storage["rows"][row * batch.query_length:(row + 1) * batch.query_length].fill_(row)
            storage["positions"][:tokens_count].copy_(batch.positions.reshape(-1))
            # Upstream planning may lazily allocate persistent native buffers.
            # Their lifetime is independent of the caller's autograd context.
            with torch.inference_mode(False), torch.no_grad():
                if batch.phase == "decode":
                    wrapper.plan(indptr, indices, last, self.num_heads, self.num_heads,
                                 self.head_dim, state.page_size,
                                 q_data_type=self.dtype, kv_data_type=self.dtype)
                else:
                    qo_indptr = storage["qo_indptr"][:rows_count + 1]
                    torch.arange(rows_count + 1, out=qo_indptr)
                    qo_indptr.mul_(batch.query_length)
                    wrapper.plan(qo_indptr, indptr, indices, last, self.num_heads, self.num_heads,
                                 self.head_dim, state.page_size, causal=True,
                                 q_data_type=self.dtype, kv_data_type=self.dtype)
            batch.prepared[plan_key] = (self._plan_generation, *dimensions)
        rows_count, tokens_count, references = dimensions
        indptr, indices, last = (storage["indptr"][:rows_count + 1], storage["indices"][:references],
                                storage["last"][:rows_count])
        rows, positions = storage["rows"][:tokens_count], storage["positions"][:tokens_count]
        flattened = tuple(tensor.reshape(-1, self.num_heads, self.head_dim).contiguous()
                          for tensor in (query, key, value))
        with torch.inference_mode(False), torch.no_grad():
            self._append(flattened[1], flattened[2], rows, positions, pages, indices, indptr, last, kv_layout="NHD")
            return wrapper.run(flattened[0], pages).reshape(shape)

    def close(self) -> None:
        if self._closed:
            return
        self._wrappers.clear()
        if self._metadata is not None:
            self._metadata.release()
        self._storage.release()
        self._closed = True


__all__ = ("FlashInferBackend", "describe_memory")
