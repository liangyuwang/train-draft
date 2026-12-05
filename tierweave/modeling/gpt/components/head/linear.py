"""Untied vocabulary projection.

Math family: logits = hidden @ weight.T, with matching vocabulary/hidden axes
and no bias. Backend choice does not introduce a loss or sampling operation.

Implementation index (slot: head):
    linear -> linear_head
        PyTorch bias-free Linear; CPU/CUDA; training/prefill/decode.
    flashinfer_fp8 / flashinfer_nvfp4 -> flashinfer_fp8_head / flashinfer_nvfp4_head
        Adapted low-precision projection; FP16/BF16 boundaries; prefill/decode.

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
from ..utils import _prepared_linear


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


@register_component(
    "head", "flashinfer_fp8", modes=("prefill", "decode"), backend="flashinfer",
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_matching_contracts("tierweave.head.flashinfer_fp8", modes=("prefill", "decode"),
                                  dtypes=("float16", "bfloat16"), forward_guarantees={}, backward_guarantees={}),
    parameter_schema="head.linear_weight.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="head.linear.direct.v1",
    constraints=("NVIDIA SM100; prepared projection with FP16/BF16 input, weight and output.",
                 "Projection alignment padding belongs to the backend; vocabulary size is unchanged.",
                 "Returns logits; loss and sampling are caller-owned."),
)
def flashinfer_fp8_head(config: GPTConfig) -> Any:
    return declare_parameter_layout(_prepared_linear(config.hidden_size, config.vocab_size,
                                                     bias=False, backend="flashinfer_fp8"), "head.linear.direct.v1")


@register_component(
    "head", "flashinfer_nvfp4", modes=("prefill", "decode"), backend="flashinfer",
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_matching_contracts("tierweave.head.flashinfer_nvfp4", modes=("prefill", "decode"),
                                  dtypes=("float16", "bfloat16"), forward_guarantees={}, backward_guarantees={}),
    parameter_schema="head.linear_weight.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="head.linear.direct.v1",
    constraints=("NVIDIA SM100; prepared projection with FP16/BF16 input, weight and output.",
                 "Projection alignment padding belongs to the backend; vocabulary size is unchanged.",
                 "Returns logits; loss and sampling are caller-owned."),
)
def flashinfer_nvfp4_head(config: GPTConfig) -> Any:
    return declare_parameter_layout(_prepared_linear(config.hidden_size, config.vocab_size,
                                                     bias=False, backend="flashinfer_nvfp4"), "head.linear.direct.v1")


__all__ = ("linear_head", "flashinfer_fp8_head", "flashinfer_nvfp4_head")
