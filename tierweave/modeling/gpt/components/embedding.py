"""Token and learned absolute-position embeddings."""
from __future__ import annotations

from typing import Any

from ..config import GPTConfig
from .registry import register_component


@register_component(
    "embedding", "learned", modes=("training", "prefill"), backend="torch",
    dependencies=("torch",), devices=("cpu", "cuda"), dtypes=("int32", "int64"),
    parameter_schema="embedding.token_position.v1",
    constraints=("Full sequences with positions starting at zero; no decode position argument.",),
)
def learned_embedding(config: GPTConfig) -> Any:
    import torch
    from torch import nn

    class Embedding(nn.Module):
        def __init__(self):
            super().__init__()
            self.token = nn.Embedding(config.vocab_size, config.hidden_size)
            self.position = nn.Embedding(config.max_seq_len, config.hidden_size)
            self.dropout = nn.Dropout(config.dropout)

        def forward(self, tokens):
            if tokens.ndim != 2 or tokens.shape[0] < 1 or not 1 <= tokens.shape[1] <= config.max_seq_len:
                raise ValueError("tokens must have shape [batch, sequence] with 1 <= sequence <= max_seq_len")
            if tokens.dtype not in (torch.int32, torch.int64):
                raise TypeError("tokens must contain int32 or int64 token IDs")
            positions = torch.arange(tokens.shape[1], device=tokens.device)
            return self.dropout(self.token(tokens) + self.position(positions))

    return Embedding()


__all__ = ("learned_embedding",)
