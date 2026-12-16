"""Untied vocabulary projection.

Math family: logits = hidden @ weight.T, with matching vocabulary/hidden axes
and no bias. Backend choice does not introduce a loss or sampling operation.

Implementation index (slot: head):
    linear -> linear_head
        PyTorch bias-free Linear; CPU/CUDA; training/prefill/decode.
    flashinfer_fp8 / flashinfer_nvfp4 -> flashinfer_fp8_head / flashinfer_nvfp4_head
        Adapted low-precision projection; FP16/BF16 boundaries; prefill/decode.
    flashinfer_fp8_quantized / flashinfer_nvfp4_quantized
        Prequantized payload and scale parameters, floating or encoded input with
        explicit scale arguments, and FP16/BF16 logits cropped to vocabulary width.

Returns logits with an independent weight; loss and sampling belong to the
caller. Fused Linear+CrossEntropy needs a different training boundary.
Factories declare complete weights and quantized scale slots as direct storage;
quantized payload rows include 128-row padding and cannot tie to a floating embedding.
The factory's register_component record owns detailed capabilities.
"""
from __future__ import annotations

from functools import partial
from typing import Any

from ...config import GPTConfig
from .....core.parameter_layout import declare_parameter_layout
from .....core.module_effects import declare_forward_rng
from ..precision_recipes import _matching_contracts
from ..declarations import low_precision_comparison, matmul_metrics
from ..registry import ComponentBenchmark, register_component
from ..utils import _get_component_kernel, _prepared_linear, _quantized_contracts, _quantized_linear


LINEAR_HEAD_OPERATION = "linear_head.v1"


def projection_macs(shape, vocab_size):
    """Count a full vocabulary projection at each logical token."""
    batch, length, width = shape
    return batch * length * width * vocab_size


def _linear_head_inputs(shape, *, vocab_size):
    """Compare the full bias-free vocabulary projection with an independent weight."""
    batch, length, width = shape
    config = GPTConfig(vocab_size=vocab_size, max_seq_len=length, hidden_size=width, num_heads=1, bias=False)

    def functional(torch, hidden, weights):
        return torch.matmul(hidden, weights["weight"].T)

    def formula(hidden, weights):
        from torch.nn.functional import linear

        return linear(hidden, weights["weight"])

    return dict(
        config=config, functional=functional, formula=formula, output_shape=(batch, length, vocab_size),
        parameter_schema="head.linear_weight.v1", parameter_layout_recipe="head.linear.direct.v1",
        state_shapes={"weight": (vocab_size, width)}, weight_scale=width ** -0.5,
        conditions={"vocab_size": vocab_size, "bias": False},
        metrics=partial(matmul_metrics, shape, projection_macs(shape, vocab_size), "vocabulary projection"),
        timing_scope="completed local vocabulary projection",
    )


_LINEAR_HEAD_BENCHMARK = ComponentBenchmark(
    name="lm_head_training", workload="head.linear", reference="functional", reference_kind="functional",
    modes=("training", "prefill", "decode"), inputs=_linear_head_inputs,
    defaults={"batch_size": 2, "sequence_length": 8, "hidden_size": 64, "vocab_size": 128,
              "mode": "training", "dtype": "float32"},
)


@register_component(
    "head", "linear", modes=("training", "prefill", "decode"), backend="torch",
    operation=LINEAR_HEAD_OPERATION, benchmark=_LINEAR_HEAD_BENCHMARK,
    dependencies=("torch",), devices=("cpu", "cuda"), parameter_schema="head.linear_weight.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="head.linear.direct.v1",
    contracts=_matching_contracts(
        "tierweave.head.linear", forward_guarantees={"gemm_arithmetic": "backend_defined"},
        backward_guarantees={"gemm_arithmetic": "backend_defined"}, native_graph_backends=("cuda_graph",)),
    constraints=("Returns logits; loss and sampling are caller-owned.",),
)
def linear_head(config: GPTConfig) -> Any:
    import torch
    from torch import nn
    from torch.nn import functional as F

    class LinearHead(nn.Linear):
        def forward(self, hidden):
            # Ordinary compilation keeps the original mathematical boundary.
            # Prepared inference kernels are bound outside that compilation.
            if (torch.compiler.is_compiling() or self.training or torch.is_grad_enabled()
                    or not torch.is_inference_mode_enabled()):
                return F.linear(hidden, self.weight, self.bias)
            kernel = _get_component_kernel(self, required=False)
            return (F.linear(hidden, self.weight, self.bias) if kernel is None
                    else kernel(hidden, self.weight, self.bias))

    # Untied weights keep the first model usable across pipeline boundaries.
    module = declare_parameter_layout(LinearHead(config.hidden_size, config.vocab_size, bias=False),
                                      "head.linear.direct.v1")
    return declare_forward_rng(module, False)


_LOW_PRECISION = low_precision_comparison(_LINEAR_HEAD_BENCHMARK, "lm_head")


@register_component(
    "head", "flashinfer_fp8", modes=("prefill", "decode"), backend="flashinfer",
    comparisons=(_LOW_PRECISION,),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_matching_contracts("tierweave.head.flashinfer_fp8", modes=("prefill", "decode"),
                                  dtypes=("float16", "bfloat16"), forward_guarantees={}, backward_guarantees={},
                                  native_graph_backends=("cuda_graph",)),
    parameter_schema="head.linear_weight.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="head.linear.direct.v1",
    constraints=("NVIDIA GPU; prepared projection with FP16/BF16 input, weight and output.",
                 "Projection alignment padding belongs to the backend; vocabulary size is unchanged.",
                 "Returns logits; loss and sampling are caller-owned."),
)
def flashinfer_fp8_head(config: GPTConfig) -> Any:
    return declare_parameter_layout(_prepared_linear(config.hidden_size, config.vocab_size,
                                                     bias=False, backend="flashinfer_fp8"), "head.linear.direct.v1")


@register_component(
    "head", "flashinfer_nvfp4", modes=("prefill", "decode"), backend="flashinfer",
    comparisons=(_LOW_PRECISION,),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_matching_contracts("tierweave.head.flashinfer_nvfp4", modes=("prefill", "decode"),
                                  dtypes=("float16", "bfloat16"), forward_guarantees={}, backward_guarantees={},
                                  native_graph_backends=("cuda_graph",)),
    parameter_schema="head.linear_weight.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="head.linear.direct.v1",
    constraints=("NVIDIA GPU; prepared projection with FP16/BF16 input, weight and output.",
                 "Projection alignment padding belongs to the backend; vocabulary size is unchanged.",
                 "Returns logits; loss and sampling are caller-owned."),
)
def flashinfer_nvfp4_head(config: GPTConfig) -> Any:
    return declare_parameter_layout(_prepared_linear(config.hidden_size, config.vocab_size,
                                                     bias=False, backend="flashinfer_nvfp4"), "head.linear.direct.v1")


def _quantized_head(config, backend, output_dtype, input_dtype):
    module = _quantized_linear(config.hidden_size, config.vocab_size, bias=False, backend=backend,
                               output_dtype=output_dtype, input_dtype=input_dtype)
    module.component_input_dtype = module.projection_input_dtype
    module.component_output_dtype = module.projection_output_dtype
    module.component_weight_dtype = "float8_e4m3fn" if backend == "flashinfer_fp8" else "uint8"
    return declare_parameter_layout(module, f"head.{backend}.quantized.direct.v1")


@register_component(
    "head", "flashinfer_fp8_quantized", modes=("prefill", "decode"), backend="flashinfer",
    comparisons=(_LOW_PRECISION,),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",),
    dtypes=("float16", "bfloat16", "float8_e4m3fn"),
    contracts=_quantized_contracts("tierweave.head.flashinfer_fp8_quantized", "flashinfer_fp8", bias=False,
                                   native_graph_backends=("cuda_graph",)),
    parameter_schema="head.fp8_weight_scale.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="head.flashinfer_fp8.quantized.direct.v1",
    constraints=("NVIDIA GPU; prequantized FP8 weight and scalar dequant scale; hidden width aligned to 128.",
                 "Physical vocabulary rows are padded to 128; returned floating logits retain logical vocabulary width."),
)
def flashinfer_fp8_quantized_head(config: GPTConfig, *, output_dtype: str = "bfloat16",
                                  input_dtype: str | None = None) -> Any:
    return _quantized_head(config, "flashinfer_fp8", output_dtype, input_dtype)


@register_component(
    "head", "flashinfer_nvfp4_quantized", modes=("prefill", "decode"), backend="flashinfer",
    comparisons=(_LOW_PRECISION,),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",),
    dtypes=("float16", "bfloat16", "uint8"),
    contracts=_quantized_contracts("tierweave.head.flashinfer_nvfp4_quantized", "flashinfer_nvfp4", bias=False,
                                   native_graph_backends=("cuda_graph",)),
    parameter_schema="head.nvfp4_weight_scales.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="head.flashinfer_nvfp4.quantized.direct.v1",
    constraints=("NVIDIA GPU; packed NVFP4 weight, linear group-16 E4M3 scales and FP32 global dequant scale.",
                 "Hidden width aligned to 128; padded vocabulary rows are cropped in returned floating logits."),
)
def flashinfer_nvfp4_quantized_head(config: GPTConfig, *, output_dtype: str = "bfloat16",
                                    input_dtype: str | None = None) -> Any:
    return _quantized_head(config, "flashinfer_nvfp4", output_dtype, input_dtype)


__all__ = ("linear_head", "flashinfer_fp8_head", "flashinfer_nvfp4_head",
           "flashinfer_fp8_quantized_head", "flashinfer_nvfp4_quantized_head", "projection_macs")
