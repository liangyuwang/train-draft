"""Inference-owned sequence state and transactional cache reservations."""

from .cache import CacheReservation, PagedKVCache


def prepare_attention_cache(spec, *, backend, batch_size, max_seq_len, page_size, dtype, device):
    """Allocate a private single-layer cache on request. The caller owns its lifetime."""
    from .attention import prepare_attention_cache as prepare

    return prepare(spec, backend=backend, batch_size=batch_size, max_seq_len=max_seq_len,
                   page_size=page_size, dtype=dtype, device=device)


__all__ = ("CacheReservation", "PagedKVCache", "prepare_attention_cache")
