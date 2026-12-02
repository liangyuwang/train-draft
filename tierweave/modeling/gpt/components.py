"""Construction-time registration and small buffer-free PyTorch components.

Importing this module registers factories; only calling them imports PyTorch.
The registry never rewrites modules or replaces an existing registration.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Callable

from .config import GPTComponents, GPTConfig


ComponentFactory = Callable[[GPTConfig], Any]
_FACTORIES: dict[str, dict[str, ComponentFactory]] = {
    kind: {} for kind in ("embedding", "attention", "mlp", "norm", "head")
}


def register_component(kind: str, name: str) -> Callable[[ComponentFactory], ComponentFactory]:
    """Register a factory using e.g. ``@register_component('mlp', 'my_mlp')``.

    A factory must create a fresh module for each call. The module owns its
    parameter names and initialization. Selecting an implementation does not
    imply checkpoint compatibility with another implementation.
    """
    if kind not in _FACTORIES:
        raise ValueError(f"Unknown GPT component kind: {kind!r}")
    if not isinstance(name, str) or not name or name.strip() != name:
        raise ValueError("Component name must be nonempty text without surrounding whitespace")

    def register(factory: ComponentFactory) -> ComponentFactory:
        if not callable(factory):
            raise TypeError("Component factory must be callable")
        if name in _FACTORIES[kind]:
            raise ValueError(f"Duplicate GPT component: {kind}/{name}")
        _FACTORIES[kind][name] = factory
        return factory

    return register


def resolve_components(components: GPTComponents) -> dict[str, ComponentFactory]:
    factories = {}
    for kind, implementations in _FACTORIES.items():
        name = getattr(components, kind)
        if name not in implementations:
            raise ValueError(f"Unknown GPT {kind} implementation: {name!r}")
        factories[kind] = implementations[name]
    return factories


@register_component("embedding", "learned")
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


def _attention(config: GPTConfig, *, sdpa: bool) -> Any:
    import torch
    from torch import nn
    from torch.nn import functional as F

    class CausalAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.bias)
            self.projection = nn.Linear(config.hidden_size, config.hidden_size, bias=config.bias)

        def forward(self, hidden):
            batch, length, width = hidden.shape
            head_size = width // config.num_heads
            q, k, v = self.qkv(hidden).reshape(
                batch, length, 3, config.num_heads, head_size
            ).permute(2, 0, 3, 1, 4).unbind(0)
            dropout = config.dropout if self.training else 0.0
            if sdpa:
                value = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout)
            else:
                scores = (q.float() @ k.float().transpose(-2, -1)) * (head_size ** -0.5)
                future = torch.ones(length, length, device=hidden.device, dtype=torch.bool).triu(1)
                probabilities = scores.masked_fill(future, float("-inf")).softmax(dim=-1).to(v.dtype)
                value = F.dropout(probabilities, p=dropout, training=self.training) @ v
            return self.projection(value.transpose(1, 2).reshape(batch, length, width))

    return CausalAttention()


@register_component("attention", "sdpa")
def sdpa_attention(config: GPTConfig) -> Any:
    return _attention(config, sdpa=True)


@register_component("attention", "eager")
def eager_attention(config: GPTConfig) -> Any:
    """Explicit causal attention with the same parameter schema as SDPA."""
    return _attention(config, sdpa=False)


@register_component("mlp", "gelu")
def gelu_mlp(config: GPTConfig) -> Any:
    from torch import nn

    return nn.Sequential(OrderedDict((
        ("up", nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)),
        ("activation", nn.GELU()),
        ("down", nn.Linear(config.intermediate_size, config.hidden_size, bias=config.bias)),
    )))


@register_component("mlp", "swiglu")
def swiglu_mlp(config: GPTConfig) -> Any:
    from torch import nn
    from torch.nn import functional as F

    class SwiGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)
            self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)
            self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.bias)

        def forward(self, hidden):
            return self.down(F.silu(self.gate(hidden)) * self.up(hidden))

    return SwiGLU()


@register_component("norm", "layer_norm")
def layer_norm(config: GPTConfig) -> Any:
    from torch import nn

    return nn.LayerNorm(config.hidden_size, eps=config.norm_eps, bias=config.bias)


@register_component("norm", "rms_norm")
def rms_norm(config: GPTConfig) -> Any:
    import torch
    from torch import nn

    class RMSNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(config.hidden_size))

        def forward(self, hidden):
            value = hidden.float()
            value = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + config.norm_eps)
            return value.to(hidden.dtype) * self.weight

    return RMSNorm()


@register_component("head", "linear")
def linear_head(config: GPTConfig) -> Any:
    from torch import nn

    # Untied weights keep the first model usable across pipeline boundaries.
    return nn.Linear(config.hidden_size, config.vocab_size, bias=False)


__all__ = ("ComponentFactory", "register_component")
