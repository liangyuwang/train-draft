"""nanoGPT architecture composed from TierWeave's interchangeable components.

Navigation: NanoGPTConfig describes the model; build_model assembles embedding,
pre-norm residual blocks and a tied vocabulary head, then initializes weights.
The model exposes execution_blocks for explicit per-layer training adapters.

This variant uses RMSNorm in place of nanoGPT's LayerNorm. It retains learned
absolute positions, causal multi-head attention, a 4x GELU MLP, residual dropout,
optional projection biases and shared token/output embeddings. It does not load
upstream nanoGPT checkpoints or introduce a dependency on that repository.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from typing import Any

from tierweave.core.module_effects import declare_composed_forward_rng
from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt


@dataclass(frozen=True)
class NanoGPTConfig:
    vocab_size: int = 50304
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = False
    tie_weights: bool = True
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if type(self.tie_weights) is not bool:
            raise TypeError("tie_weights must be a bool")
        self.to_gpt_config()

    def to_gpt_config(self) -> GPTConfig:
        """Map model vocabulary to shared component dimensions and validation."""
        return GPTConfig(
            vocab_size=self.vocab_size, max_seq_len=self.block_size,
            num_layers=self.n_layer, num_heads=self.n_head, hidden_size=self.n_embd,
            intermediate_size=4 * self.n_embd, dropout=self.dropout, bias=self.bias,
            norm_eps=self.norm_eps,
        )


def build_model(config: NanoGPTConfig, *, attention: str = "sdpa") -> Any:
    """Build on CPU; callers own dtype/device placement and training adapters.

    ``model.config`` is NanoGPTConfig; ``model.gpt_config`` is its shared-component
    counterpart. After moving placeholders to ``meta``, call ``tie_weights()``
    again because PyTorch device conversion may replace tied Parameters.
    Training must map both aliases to the one canonical ``embedding.token.weight``
    storage key; the generic gpt_invocations helper rejects ties across blocks.
    """
    if not isinstance(config, NanoGPTConfig):
        raise TypeError("config must be a NanoGPTConfig")
    import torch
    from torch import nn

    def compose(builder):
        class NanoGPT(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = config
                self.gpt_config = builder.config
                self.embedding = builder.component("embedding")
                self.blocks = nn.ModuleList(builder.block(index) for index in range(config.n_layer))
                self.head = nn.Sequential(OrderedDict((
                    ("norm", builder.component("norm")),
                    ("projection", builder.component("head")),
                )))
                self.tie_weights()
                declare_composed_forward_rng(self.head, (self.head.norm, self.head.projection))

            def tie_weights(self):
                """Restore the configured token/output alias after conversions."""
                if self.config.tie_weights:
                    self.head.projection.weight = self.embedding.token.weight

            def forward(self, tokens):
                hidden = self.embedding(tokens)
                for block in self.blocks:
                    hidden = block(hidden)
                return self.head(hidden)

            def execution_blocks(self):
                """Declare the Tensor chain; the training adapter owns alias keys."""
                return (("embedding", self.embedding),
                        *((f"blocks.{index}", block) for index, block in enumerate(self.blocks)),
                        ("head", self.head))

        model = NanoGPT()
        return declare_composed_forward_rng(model, (model.embedding, *model.blocks, model.head))

    model = build_gpt(config.to_gpt_config(), GPTComponents(attention=attention, norm="rms_norm", mlp="gelu"),
                      model_factory=compose)
    # Initialize the tied table once. RMSNorm's unit scales remain unchanged.
    initialized = set()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                if id(module.weight) not in initialized:
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)
                    initialized.add(id(module.weight))
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for block in model.blocks:
            nn.init.normal_(block.attention.projection.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.down.weight, mean=0.0, std=residual_std)
    return model


__all__ = ("NanoGPTConfig", "build_model")
