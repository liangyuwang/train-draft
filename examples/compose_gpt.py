"""Small examples of custom block assembly and model-owned cross-layer data flow.

These demonstrate extension interfaces, not another named model architecture.
External library factories can be supplied through the same call signatures.
"""
from __future__ import annotations

from typing import Any

from tierweave.modeling.gpt import GPTBuilder, GPTComponents, GPTConfig, build_gpt


def feed_forward_block(builder: GPTBuilder, layer_index: int) -> Any:
    """A complete block can choose a different composition from the default."""
    from collections import OrderedDict
    from torch import nn

    return nn.Sequential(OrderedDict((
        ("norm", builder.component("norm", layer_index=layer_index)),
        ("mlp", builder.component("mlp", layer_index=layer_index)),
    )))


def shared_input_model(builder: GPTBuilder) -> Any:
    """Keep a differentiable shared value local to this forward invocation."""
    from torch import nn

    class SharedInputModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = builder.component("embedding")
            self.layers = nn.ModuleList(builder.block(i) for i in range(builder.config.num_layers))
            self.output = nn.Sequential(builder.component("norm"), builder.component("head"))

        def forward(self, tokens):
            memory = self.input(tokens)
            hidden = memory
            for layer in self.layers:
                hidden = layer(hidden) + memory
            return self.output(hidden)

        # No execution_blocks(): calling children as a chain would omit the
        # shared-input additions. The adapter preserves the complete forward.

    return SharedInputModel()


def main() -> None:
    import torch
    from tierweave.training.adapters import gpt_invocations

    torch.manual_seed(1234)
    config = GPTConfig(vocab_size=32, hidden_size=16, num_heads=2, num_layers=2, max_seq_len=8)
    model = build_gpt(
        config,
        layer_components=(GPTComponents(), GPTComponents(mlp="swiglu", norm="rms_norm")),
        block_factory=feed_forward_block,
        model_factory=shared_input_model,
    )
    logits = model(torch.randint(config.vocab_size, (2, 8)))
    logits.square().mean().backward()
    calls = gpt_invocations(model)
    print(f"logits={tuple(logits.shape)} invocations={tuple(call.id for call in calls)}")
    print(f"parameters_with_grad={sum(parameter.grad is not None for parameter in model.parameters())}")


if __name__ == "__main__":
    main()
