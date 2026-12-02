"""Untied vocabulary projection."""
from __future__ import annotations

from typing import Any

from ..config import GPTConfig
from .registry import register_component


@register_component(
    "head", "linear", modes=("training", "prefill", "decode"), backend="torch",
    dependencies=("torch",), devices=("cpu", "cuda"), parameter_schema="head.linear_weight.v1",
    constraints=("Returns logits; loss and sampling are caller-owned.",),
)
def linear_head(config: GPTConfig) -> Any:
    from torch import nn

    # Untied weights keep the first model usable across pipeline boundaries.
    return nn.Linear(config.hidden_size, config.vocab_size, bias=False)


__all__ = ("linear_head",)
