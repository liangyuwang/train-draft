"""Default GPT composition and replaceable block/model construction."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Sequence

from .config import GPTComponents, GPTConfig
from .composition import BlockFactory, GPTBuilder, ModelFactory
from ...core.module_effects import declare_composed_forward_rng


def build_transformer_block(builder: GPTBuilder, layer_index: int) -> Any:
    """Default pre-norm residual block; other factories own their connections."""
    from torch import nn

    config = builder.config

    def make(kind):
        return builder.component(kind, layer_index=layer_index)

    class GPTBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention_norm = make("norm")
            self.attention = make("attention")
            self.mlp_norm = make("norm")
            self.mlp = make("mlp")
            self.residual_dropout = nn.Dropout(config.dropout)

        def forward(self, hidden):
            hidden = hidden + self.residual_dropout(self.attention(self.attention_norm(hidden)))
            return hidden + self.residual_dropout(self.mlp(self.mlp_norm(hidden)))

    module = GPTBlock()
    return declare_composed_forward_rng(
        module, (module.attention_norm, module.attention, module.mlp_norm, module.mlp),
        uses_rng=config.dropout != 0, guard_attributes=(("residual_dropout", "p"),),
    )


def build_sequential_gpt(builder: GPTBuilder) -> Any:
    """Default Tensor chain, with its execution partition declared explicitly.

    Custom model factories may implement richer internal state and cross-layer
    reuse. Only declare execution_blocks when sequentially calling those parts
    exactly reproduces forward; otherwise the pure training adapter treats the
    whole model as one unit.
    """
    from torch import nn

    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = builder.config
            self.components = builder.components
            self.layer_components = builder.layer_components
            self.embedding = builder.component("embedding")
            self.blocks = nn.ModuleList(builder.block(index) for index in range(self.config.num_layers))
            self.head = nn.Sequential(OrderedDict((
                ("norm", builder.component("norm")), ("projection", builder.component("head")),
            )))
            declare_composed_forward_rng(self.head, (self.head.norm, self.head.projection))

        def forward(self, tokens):
            hidden = self.embedding(tokens)
            for block in self.blocks:
                hidden = block(hidden)
            return self.head(hidden)

        def execution_blocks(self):
            return (("embedding", self.embedding),
                    *((f"blocks.{index}", block) for index, block in enumerate(self.blocks)),
                    ("head", self.head))

    module = GPT()
    return declare_composed_forward_rng(module, (module.embedding, *module.blocks, module.head))


def build_gpt(
    config: GPTConfig, components: GPTComponents | None = None, *,
    block_factory: BlockFactory | None = None, model_factory: ModelFactory | None = None,
    layer_components: Sequence[GPTComponents] | None = None,
) -> Any:
    """Construct a model, using ordinary callables for block/model composition.

    The default maps token IDs [B,T] to logits [B,T,V] through RMSNorm pre-norm
    blocks and a normalized linear head. A custom block factory takes
    (builder, layer_index); a custom model factory takes (builder). Factories can
    close over external-library settings or explicit parallel group handles.
    No distributed state, training adapter or kernel library is inferred here.
    """
    block_factory = build_transformer_block if block_factory is None else block_factory
    model_factory = build_sequential_gpt if model_factory is None else model_factory
    if not callable(model_factory):
        raise TypeError("model_factory must be callable")
    builder = GPTBuilder(config, GPTComponents() if components is None else components, block_factory,
                         layer_components=layer_components)
    model = model_factory(builder)
    builder._modules(model, "model")
    return model


__all__ = ("build_gpt", "build_transformer_block", "build_sequential_gpt")
