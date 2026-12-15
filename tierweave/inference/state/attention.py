"""Private paged state for repeated single-layer calls on one consuming stream."""
from __future__ import annotations

from ...core.model_state import AttentionState, KVCacheSpec
from ...runtime.backends.device import prepare_device_operations
from .cache import PagedKVCache, validate_cache_geometry


class _AttentionCache:
    """Commit a prefix once and replay appends against that same prefix."""

    def __init__(self, cache, ids):
        self._cache, self._ids = cache, ids
        self._active = None
        self.metadata = {"cache_bytes": cache.nbytes,
                         "cache_backend_bytes": sum(value.nbytes for value in cache.backends.values())}

    def _finish(self, *, commit=False):
        if self._active is None:
            return
        complete = self._cache.device_operations.complete_external_event
        if complete is not None:
            complete(resources=(self,))
        if commit:
            self._active.commit()
        else:
            self._active.rollback()
        self._active = None

    def reset(self, length: int, phase: str) -> AttentionState:
        """Retire the previous view even when its caller failed after launching work."""
        import torch

        self._finish()
        self._active = self._cache.reserve(self._ids, length)
        spec = self._cache.specs[0]
        view = self._active.views(phase)[spec.key]
        # Reused pages must not hide a missing append after an earlier successful call.
        with torch.no_grad():
            blank = view.key.new_full((len(self._ids), length, spec.num_heads, spec.head_dim), float("nan"))
            view.append(blank, blank)
        return view

    def commit_prefix(self):
        self._finish(commit=True)

    def close(self):
        self._finish()
        self._cache.close()


def prepare_attention_cache(spec: KVCacheSpec, *, backend, batch_size, max_seq_len, page_size, dtype, device):
    """Prepare one layer's bounded cache. The owner must close it on the consuming stream."""
    if any(type(n) is not int or n < 1 for n in (batch_size, max_seq_len, page_size)):
        raise ValueError("Attention cache dimensions must be positive integers")
    num_pages = batch_size * ((max_seq_len + page_size - 1) // page_size)
    validate_cache_geometry((spec,), num_pages, page_size, max_seq_len)
    backends = {}
    if backend == "flashinfer":
        from ..backends.flashinfer import FlashInferBackend

        backends[spec.key] = FlashInferBackend(spec, dtype, prepare_device_operations(device))
    elif backend is not None:
        raise ValueError(f"Unsupported explicit attention cache backend {backend!r}")
    try:
        cache = PagedKVCache((spec,), num_pages=num_pages, page_size=page_size, max_seq_len=max_seq_len,
                             max_batch_size=batch_size, dtype=dtype, device=device, backends=backends)
    except BaseException:
        for prepared in backends.values():
            prepared.close()
        raise
    try:
        ids = tuple(str(row) for row in range(batch_size))
        for key in ids:
            cache.create(key)
        return _AttentionCache(cache, ids)
    except BaseException:
        cache.close()
        raise


__all__ = ("prepare_attention_cache",)
