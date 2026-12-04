"""Untied vocabulary projection.

Math family: logits = hidden @ weight.T, with matching vocabulary/hidden axes
and no bias. Backend choice does not introduce a loss or sampling operation.

Implementation index (slot: head):
    linear -> linear_head
        PyTorch bias-free Linear; CPU/CUDA; training/prefill/decode.

Returns logits with an independent weight; loss and sampling belong to the
caller. Fused Linear+CrossEntropy needs a different training boundary.
The factory explicitly declares the complete weight as direct contiguous storage.
The factory's register_component record owns detailed capabilities.
"""
from __future__ import annotations

from typing import Any

from ...config import GPTConfig
from .....core.parameter_layout import declare_parameter_layout
from .....core.module_effects import declare_forward_rng
from ..precision_recipes import _matching_contracts
from ..registry import register_component


@register_component(
    "head", "linear", modes=("training", "prefill", "decode"), backend="torch",
    dependencies=("torch",), devices=("cpu", "cuda"), parameter_schema="head.linear_weight.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="head.linear.direct.v1",
    contracts=_matching_contracts(
        "tierweave.head.linear", forward_guarantees={"gemm_arithmetic": "backend_defined"},
        backward_guarantees={"gemm_arithmetic": "backend_defined"}),
    constraints=("Returns logits; loss and sampling are caller-owned.",),
)
def linear_head(config: GPTConfig) -> Any:
    from torch import nn

    # Untied weights keep the first model usable across pipeline boundaries.
    module = declare_parameter_layout(nn.Linear(config.hidden_size, config.vocab_size, bias=False),
                                      "head.linear.direct.v1")
    return declare_forward_rng(module, False)


__all__ = ("linear_head",)
