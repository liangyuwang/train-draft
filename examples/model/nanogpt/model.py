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
import json
import math
from pathlib import Path
from typing import Any

from tierweave.core.module_effects import declare_composed_forward_rng
from tierweave.modeling.gpt import ComponentFactory, GPTComponents, GPTConfig, build_gpt
from tierweave.modeling.gpt.components import gelu_mlp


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
    num_experts: int = 0
    top_k: int = 1

    def __post_init__(self) -> None:
        if type(self.tie_weights) is not bool:
            raise TypeError("tie_weights must be a bool")
        if type(self.num_experts) is not int or self.num_experts < 0:
            raise ValueError("num_experts must be a nonnegative integer")
        if type(self.top_k) is not int or not 1 <= self.top_k <= max(1, self.num_experts):
            raise ValueError("top_k must select existing experts (use 1 for a dense model)")
        self.to_gpt_config()

    @property
    def max_seq_len(self) -> int:
        """Context limit consumed by the shared GPT inference adapter."""
        return self.block_size

    @classmethod
    def from_json(cls, path: str | Path, **overrides: Any) -> NanoGPTConfig:
        """Read model fields and validate after applying explicit overrides."""
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Model configuration must be a JSON object")
        return cls(**{**values, **overrides})

    def to_gpt_config(self) -> GPTConfig:
        """Map model vocabulary to shared component dimensions and validation."""
        return GPTConfig(
            vocab_size=self.vocab_size, max_seq_len=self.block_size,
            num_layers=self.n_layer, num_heads=self.n_head, hidden_size=self.n_embd,
            intermediate_size=4 * self.n_embd, dropout=self.dropout, bias=self.bias,
            norm_eps=self.norm_eps,
        )


def decoder_pipeline_layout(topology, num_layers, virtual_chunks=1):
    """Distribute whole blocks in order, with embeddings first and the head last."""
    from tierweave.core import PipelineLayout

    count = topology.pp_degree * virtual_chunks
    if num_layers < count:
        raise ValueError("Every logical pipeline stage requires at least one transformer block")
    chunks = []
    for stage in range(count):
        names = [f"blocks.{i}" for i in range(stage * num_layers // count, (stage + 1) * num_layers // count)]
        if stage == 0:
            names.insert(0, "embedding")
        if stage == count - 1:
            names.append("head")
        chunks.append(tuple(names))
    rows = tuple(tuple(chunks[topology.stage_of(rank)::topology.pp_degree]) for rank in range(topology.world_size))
    return PipelineLayout(topology, virtual_chunks, rows)


def build_local_moe(config: GPTConfig, *, num_experts: int, top_k: int,
                    expert_factory: ComponentFactory = gelu_mlp) -> Any:
    """Build local selected-softmax routing with a fresh dense module per expert."""
    if not isinstance(config, GPTConfig) or not callable(expert_factory):
        raise TypeError("Expected a GPTConfig and an expert factory")
    if type(num_experts) is not int or num_experts < 1:
        raise ValueError("num_experts must be a positive integer")
    if type(top_k) is not int or not 1 <= top_k <= num_experts:
        raise ValueError("top_k must be between one and num_experts")

    import torch
    from torch import nn

    class LocalExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = nn.Linear(config.hidden_size, num_experts, bias=False)
            self.experts = nn.ModuleDict({str(i): expert_factory(config) for i in range(num_experts)})
            if len({id(expert) for expert in self.experts.values()}) != num_experts:
                raise ValueError("Each expert factory call must return a fresh module")

        def forward(self, hidden):
            rows = hidden.reshape(-1, config.hidden_size)
            scores, indices = self.router(rows).float().topk(top_k, dim=-1)
            gates = scores.softmax(dim=-1).to(hidden.dtype)
            result = torch.zeros_like(rows)
            for index, expert in self.experts.items():
                tokens, slots = torch.where(indices == int(index))
                values = expert(rows.index_select(0, tokens))
                result = result.index_add(0, tokens, values * gates[tokens, slots, None])
            return result.reshape_as(hidden)

    module = LocalExperts()
    return declare_composed_forward_rng(module, module.experts.values())


def build_model(config: NanoGPTConfig, *, attention: str | ComponentFactory = "sdpa",
                mlp: str | ComponentFactory | None = None, embedding: str | ComponentFactory = "learned") -> Any:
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
    from functools import partial

    if mlp is None:
        mlp = (partial(build_local_moe, num_experts=config.num_experts, top_k=config.top_k)
               if config.num_experts else "gelu")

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
                self.cache_specs_static = all(block.cache_specs_static for block in self.blocks)
                self.tie_weights()
                declare_composed_forward_rng(self.head, (self.head.norm, self.head.projection))

            def tie_weights(self):
                """Restore the configured token/output alias after conversions."""
                if self.config.tie_weights:
                    self.head.projection.weight = self.embedding.token.weight

            def cache_specs(self):
                """Expose the composed attention states to an external adapter."""
                return tuple(spec for block in self.blocks for spec in block.cache_specs())

            def forward(self, tokens, *, positions=None, cache=None, output_vocab_size=None):
                if output_vocab_size is not None and (
                        type(output_vocab_size) is not int or not 1 <= output_vocab_size <= config.vocab_size):
                    raise ValueError("output_vocab_size must select a nonempty prefix of the model vocabulary")
                hidden = self.embedding(tokens) if positions is None else self.embedding(tokens, position_ids=positions)
                for block in self.blocks:
                    hidden = block(hidden) if cache is None else block(hidden, positions=positions, cache=cache)
                logits = self.head(hidden)
                return logits if output_vocab_size is None else logits[..., :output_vocab_size]

            def execution_blocks(self):
                """Declare the Tensor chain; the training adapter owns alias keys."""
                return (("embedding", self.embedding),
                        *((f"blocks.{index}", block) for index, block in enumerate(self.blocks)),
                        ("head", self.head))

        model = NanoGPT()
        return declare_composed_forward_rng(model, (model.embedding, *model.blocks, model.head))

    model = build_gpt(config.to_gpt_config(), GPTComponents(embedding=embedding, attention=attention, norm="rms_norm", mlp=mlp),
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
            experts = block.mlp.experts.values() if hasattr(block.mlp, "experts") else (block.mlp,)
            for expert in experts:
                nn.init.normal_(expert.down.weight, mean=0.0, std=residual_std)
    return model


__all__ = ("NanoGPTConfig", "build_local_moe", "build_model", "decoder_pipeline_layout")
