"""Token and learned absolute-position embeddings.

Math family: dropout(token_table[token_id] + position_table[position]).
Equivalence requires matching tables, positions and dropout semantics.

Implementation index (slot: embedding):
    learned -> learned_embedding
        PyTorch token + position tables and dropout; CPU/CUDA;
        training/prefill/decode; integer token IDs shaped [batch, sequence];
        caller-owned position offset or explicit absolute position IDs.

Positions default to zero on every call. Sequence partitions may supply their
global position offset without changing the embedding computation or requiring
a process group. Parameter replica reductions belong to the caller. No RoPE.
The factory explicitly declares both tables as direct contiguous parameters.
The factory's register_component record owns detailed capabilities.
"""
from __future__ import annotations

from typing import Any

from ...config import GPTConfig
from .....core.parameter_layout import declare_parameter_layout
from .....core.module_effects import declare_forward_rng
from ..precision_recipes import _embedding_contracts
from ..registry import register_component


LEARNED_EMBEDDING_OPERATION = "learned_embedding.v1"


@register_component(
    "embedding", "learned", modes=("training", "prefill", "decode"), backend="torch",
    operation=LEARNED_EMBEDDING_OPERATION,
    dependencies=("torch",), devices=("cpu", "cuda"), dtypes=("int32", "int64"),
    contracts=_embedding_contracts(),
    parameter_schema="embedding.token_position.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="embedding.token_position.direct.v1",
    constraints=("Positions use a caller-provided nonnegative offset (default zero) or explicit IDs.",
                 "Full embedding tables; no communication or parameter replica-reduction inference."),
)
def learned_embedding(config: GPTConfig, *, position_offset: int = 0) -> Any:
    """Embed tokens at caller-owned absolute positions.

    ``forward(tokens)`` uses ``position_offset + arange(sequence)``. Optional
    keyword ``position_ids`` overrides the offset and accepts integer IDs of
    shape ``[sequence]`` or ``[batch, sequence]`` on the token device. The caller
    owns sequence partitioning and any gradient reduction between table replicas.
    """
    if type(position_offset) is not int or position_offset < 0:
        raise ValueError("position_offset must be a nonnegative integer")
    import torch
    from torch import nn

    class Embedding(nn.Module):
        def __init__(self):
            super().__init__()
            self.token = nn.Embedding(config.vocab_size, config.hidden_size)
            self.position = nn.Embedding(config.max_seq_len, config.hidden_size)
            self.dropout = nn.Dropout(config.dropout)
            self.position_offset = position_offset

        def forward(self, tokens, *, position_ids=None):
            if tokens.ndim != 2 or tokens.shape[0] < 1 or not 1 <= tokens.shape[1] <= config.max_seq_len:
                raise ValueError("tokens must have shape [batch, sequence] with 1 <= sequence <= max_seq_len")
            if tokens.dtype not in (torch.int32, torch.int64):
                raise TypeError("tokens must contain int32 or int64 token IDs")
            if position_ids is None:
                offset = self.position_offset
                if type(offset) is not int or offset < 0:
                    raise ValueError("position_offset must be a nonnegative integer")
                if offset + tokens.shape[1] > config.max_seq_len:
                    raise ValueError("position_offset + sequence must not exceed max_seq_len")
                positions = torch.arange(offset, offset + tokens.shape[1], device=tokens.device)
            else:
                if not isinstance(position_ids, torch.Tensor):
                    raise TypeError("position_ids must be an integer tensor")
                if position_ids.dtype not in (torch.int32, torch.int64):
                    raise TypeError("position_ids must contain int32 or int64 positions")
                if position_ids.shape not in (tokens.shape[1:], tokens.shape):
                    raise ValueError("position_ids must have shape [sequence] or [batch, sequence]")
                if position_ids.device != tokens.device:
                    raise ValueError("position_ids and tokens must be on the same device")
                # Keep the declared index precision without host synchronization.
                # Embedding validates individual position bounds during lookup.
                positions = position_ids.to(dtype=torch.int64)
            return self.dropout(self.token(tokens) + self.position(positions))

    module = declare_parameter_layout(Embedding(), "embedding.token_position.direct.v1")
    return declare_forward_rng(module, config.dropout != 0,
                               guard_attributes=(("dropout", "p"), ("", "position_offset")))


__all__ = ("learned_embedding",)
