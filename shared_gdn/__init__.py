"""Shared-weight full-context GDN: dependency-free correctness laboratory."""
from .core import Config, LayerState, make_parameters
from .official_reference import to_official_state_dict, from_official_state_dict
from .runtime import (
    Cache, new_cache, cache_scalar_count,
    full_prefill, chunked_prefill, decode, decode_step, prefill_stream,
    train_forward, backward_checkpointed, reference_gradients,
    MemoryCheckpointStore, DirectoryCheckpointStore,
)
