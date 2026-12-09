"""Small, runtime-independent GPT architecture and implementation choices."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    max_seq_len: int = 128
    num_layers: int = 2
    hidden_size: int = 128
    num_heads: int = 4
    intermediate_size: int | None = None
    dropout: float = 0.0
    bias: bool = True
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        for name in ("vocab_size", "max_seq_len", "num_layers", "hidden_size", "num_heads"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.hidden_size % self.num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        if self.intermediate_size is None:
            object.__setattr__(self, "intermediate_size", 4 * self.hidden_size)
        elif type(self.intermediate_size) is not int or self.intermediate_size < 1:
            raise ValueError("intermediate_size must be a positive integer")
        for name in ("dropout", "norm_eps"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite numeric data")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.norm_eps <= 0:
            raise ValueError("norm_eps must be positive")
        if type(self.bias) is not bool:
            raise TypeError("bias must be a bool")


ComponentFactory = Callable[[GPTConfig], Any]


@dataclass(frozen=True)
class GPTComponents:
    """Select factories once, before constructing a model or compiling a step.

    A selection is a registered name or a factory, including a partial binding
    explicit process groups or library settings without global registration.
    Each factory accepts GPTConfig and returns a fresh torch.nn.Module. Norm,
    attention and MLP map [batch, sequence, hidden] to the same shape; embedding
    maps token IDs to hidden states, and head maps hidden states to logits.
    Attention owns causal masking. Residual connections belong to the block.
    The default auto Attention retains SDPA training and permits an inference
    adapter to prepare an integrated cache kernel. Explicit sdpa never opts in.
    """

    embedding: str | ComponentFactory = "learned"
    attention: str | ComponentFactory = "auto"
    mlp: str | ComponentFactory = "gelu"
    norm: str | ComponentFactory = "rms_norm"
    head: str | ComponentFactory = "linear"

    def __post_init__(self) -> None:
        for name in ("embedding", "attention", "mlp", "norm", "head"):
            value = getattr(self, name)
            if callable(value):
                continue
            if not isinstance(value, str) or not value or value.strip() != value:
                raise ValueError(f"{name} implementation must be a factory or nonempty registered name")


__all__ = ("GPTConfig", "GPTComponents", "ComponentFactory")
