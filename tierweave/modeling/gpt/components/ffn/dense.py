"""Dense feed-forward components, usable directly or as MoE experts.

Math family: down(activation(up(x))), optionally using a separate gate as
down(activation(gate(x)) * up(x)). Activation, gating, widths and bias are
configuration choices; compare backends only with matching choices and weights.
Existing factories select ungated GELU or gated SiLU (SwiGLU).

Implementation index (slot: mlp):
    gelu -> gelu_mlp
        PyTorch up -> GELU -> down; CPU/CUDA.
    swiglu -> swiglu_mlp
        PyTorch gate/up/down projections with SiLU gating; CPU/CUDA.
    liger_swiglu -> liger_swiglu_mlp
        Liger/Triton SiLU-and-multiply kernel; local CUDA tensors;
        surrounding GEMMs remain separate; first-order, one backward per forward.
    flashinfer_fp8_gelu / flashinfer_fp8_swiglu
    flashinfer_nvfp4_gelu / flashinfer_nvfp4_swiglu
        Prepared low-precision projections; prefill/decode only. External
        activation/weight/output remain FP16 or BF16; adapters bind the kernels.
    flashinfer_fp8_quantized_gelu / flashinfer_fp8_quantized_swiglu
    flashinfer_nvfp4_quantized_gelu / flashinfer_nvfp4_quantized_swiglu
        Physical payload/scale parameters; floating or encoded input with explicit
        input_scale/input_global_scale; activation, gating and output are floating.

These implementations perform no communication. Whole MoE implementations use
the same mlp slot but live in moe.py. Liger input validation is in ../utils.py;
exact dependencies and dtype constraints are in each register_component record.
Factories declare all projection weights, biases and quantized scale slots as
direct contiguous parameters; a containing MoE may replace that arrangement.
"""
from __future__ import annotations

from collections import OrderedDict
from functools import partial
from typing import Any

from ...config import GPTConfig
from .....core.parameter_layout import declare_parameter_layout
from .....core.module_effects import declare_forward_rng
from ..precision_recipes import _matching_contracts
from ..registry import register_component
from ..utils import _parameter_check_values, _prepared_linear, _quantized_contracts, _quantized_linear, _validate_liger_tensors


@register_component("mlp", "gelu", backend="torch", dependencies=("torch",),
                    modes=("training", "prefill", "decode"),
                    contracts=_matching_contracts(
                        "tierweave.ffn.gelu", forward_guarantees={"arithmetic": "backend_defined"},
                        backward_guarantees={"arithmetic": "backend_defined"}),
                    devices=("cpu", "cuda"), parameter_schema="gelu.up_down.v1",
                    parameter_layout_kind="direct", parameter_layout_recipe="ffn.gelu.direct.v1")
def gelu_mlp(config: GPTConfig) -> Any:
    from torch import nn

    module = nn.Sequential(OrderedDict((
        ("up", nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)),
        ("activation", nn.GELU()),
        ("down", nn.Linear(config.intermediate_size, config.hidden_size, bias=config.bias)),
    )))
    return declare_forward_rng(declare_parameter_layout(module, "ffn.gelu.direct.v1"), False)


@register_component("mlp", "swiglu", backend="torch", dependencies=("torch",),
                    modes=("training", "prefill", "decode"),
                    contracts=_matching_contracts(
                        "tierweave.ffn.swiglu", forward_guarantees={"arithmetic": "backend_defined"},
                        backward_guarantees={"arithmetic": "backend_defined"}),
                    devices=("cpu", "cuda"), parameter_schema="swiglu.gate_up_down.v1",
                    parameter_layout_kind="direct", parameter_layout_recipe="ffn.swiglu.direct.v1")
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

    return declare_forward_rng(declare_parameter_layout(SwiGLU(), "ffn.swiglu.direct.v1"), False)


@register_component(
    "mlp", "liger_swiglu", backend="liger", dependencies=("torch", "liger-kernel", "triton"),
    modes=("training", "prefill", "decode"),
    contracts=_matching_contracts(
        "tierweave.ffn.liger_swiglu", dtypes=("float16", "bfloat16", "float32"),
        forward_guarantees={"gemm_arithmetic": "backend_defined", "silu_multiply_arithmetic": "backend_defined"},
        backward_guarantees={"arithmetic": "backend_defined"},
        constraints=("First-order autograd; one backward per forward.",)),
    devices=("cuda",), dtypes=("float16", "bfloat16", "float32"),
    parameter_schema="swiglu.gate_up_down.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="ffn.swiglu.direct.v1",
    constraints=("Nonempty plain local strided tensors on one CUDA device.",
                 "Fuses SiLU and multiplication, not the surrounding GEMMs.",
                 "First-order autograd; backward may overwrite private gate/up intermediates once."),
)
def liger_swiglu_mlp(config: GPTConfig) -> Any:
    """Fuse gate activation and multiplication, preserving gate/up/down parameters."""
    from torch import nn

    try:
        from liger_kernel.ops.swiglu import LigerSiLUMulFunction
    except ImportError as error:
        raise ImportError(
            "mlp/liger_swiglu could not import LigerSiLUMulFunction; install a compatible "
            "liger-kernel with its GPU dependencies."
        ) from error

    class LigerSwiGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)
            self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)
            self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.bias)

        def forward(self, hidden):
            _validate_liger_tensors("mlp/liger_swiglu", hidden, *_parameter_check_values(self))
            return self.down(LigerSiLUMulFunction.apply(self.gate(hidden), self.up(hidden)))

    return declare_parameter_layout(LigerSwiGLU(), "ffn.swiglu.direct.v1")


def _flashinfer_mlp(config: GPTConfig, backend: str, *, gated: bool) -> Any:
    """Keep ordinary parameter slots and module hooks around prepared projections."""
    from torch import nn
    from torch.nn import functional as F

    linear = partial(_prepared_linear, bias=config.bias, backend=backend)

    if gated:
        class SwiGLU(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = linear(config.hidden_size, config.intermediate_size)
                self.up = linear(config.hidden_size, config.intermediate_size)
                self.down = linear(config.intermediate_size, config.hidden_size)

            def forward(self, hidden):
                return self.down(F.silu(self.gate(hidden)) * self.up(hidden))

        module, layout = SwiGLU(), "ffn.swiglu.direct.v1"
    else:
        module = nn.Sequential(OrderedDict((
            ("up", linear(config.hidden_size, config.intermediate_size)),
            ("activation", nn.GELU()),
            ("down", linear(config.intermediate_size, config.hidden_size)),
        )))
        layout = "ffn.gelu.direct.v1"
    return declare_parameter_layout(module, layout)


def _quantized_mlp(config: GPTConfig, backend: str, *, gated: bool,
                   output_dtype: str, input_dtype: str | None) -> Any:
    from torch import nn

    input_dtype = output_dtype if input_dtype is None else input_dtype
    linear = partial(_quantized_linear, bias=config.bias, backend=backend, output_dtype=output_dtype)

    class QuantizedMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.up = linear(config.hidden_size, config.intermediate_size, input_dtype=input_dtype)
            if gated:
                self.gate = linear(config.hidden_size, config.intermediate_size, input_dtype=input_dtype)
            self.activation = nn.SiLU() if gated else nn.GELU()
            self.down = linear(config.intermediate_size, config.hidden_size)

        def forward(self, hidden, *, input_scale=None, input_global_scale=None):
            arguments = {"input_scale": input_scale, "input_global_scale": input_global_scale}
            up = self.up(hidden, **arguments)
            value = self.activation(self.gate(hidden, **arguments)) * up if gated else self.activation(up)
            return self.down(value)

    module = QuantizedMLP()
    module.component_input_dtype, module.component_output_dtype = input_dtype, output_dtype
    module.component_weight_dtype = "float8_e4m3fn" if backend == "flashinfer_fp8" else "uint8"
    layout = f"ffn.{'swiglu' if gated else 'gelu'}.{backend}.quantized.direct.v1"
    return declare_parameter_layout(module, layout)


@register_component(
    "mlp", "flashinfer_fp8_quantized_gelu", backend="flashinfer", modes=("prefill", "decode"),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",),
    dtypes=("float16", "bfloat16", "float8_e4m3fn"),
    contracts=_quantized_contracts("tierweave.ffn.flashinfer_fp8_quantized_gelu", "flashinfer_fp8"),
    parameter_schema="gelu.fp8_weight_scale.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="ffn.gelu.flashinfer_fp8.quantized.direct.v1",
    constraints=("NVIDIA GPU; prequantized FP8 weights and scalar FP32 dequant scales; hidden/intermediate widths aligned to 128.",),
)
def flashinfer_fp8_quantized_gelu_mlp(config: GPTConfig, *, output_dtype: str = "bfloat16",
                                     input_dtype: str | None = None) -> Any:
    return _quantized_mlp(config, "flashinfer_fp8", gated=False, output_dtype=output_dtype, input_dtype=input_dtype)


@register_component(
    "mlp", "flashinfer_fp8_quantized_swiglu", backend="flashinfer", modes=("prefill", "decode"),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",),
    dtypes=("float16", "bfloat16", "float8_e4m3fn"),
    contracts=_quantized_contracts("tierweave.ffn.flashinfer_fp8_quantized_swiglu", "flashinfer_fp8"),
    parameter_schema="swiglu.fp8_weight_scale.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="ffn.swiglu.flashinfer_fp8.quantized.direct.v1",
    constraints=("NVIDIA GPU; prequantized FP8 weights and scalar FP32 dequant scales; hidden/intermediate widths aligned to 128.",),
)
def flashinfer_fp8_quantized_swiglu_mlp(config: GPTConfig, *, output_dtype: str = "bfloat16",
                                       input_dtype: str | None = None) -> Any:
    return _quantized_mlp(config, "flashinfer_fp8", gated=True, output_dtype=output_dtype, input_dtype=input_dtype)


@register_component(
    "mlp", "flashinfer_nvfp4_quantized_gelu", backend="flashinfer", modes=("prefill", "decode"),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",),
    dtypes=("float16", "bfloat16", "uint8"),
    contracts=_quantized_contracts("tierweave.ffn.flashinfer_nvfp4_quantized_gelu", "flashinfer_nvfp4"),
    parameter_schema="gelu.nvfp4_weight_scales.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="ffn.gelu.flashinfer_nvfp4.quantized.direct.v1",
    constraints=("NVIDIA GPU; packed NVFP4 weights, linear group-16 E4M3 scales and FP32 global dequant scales; widths aligned to 128.",),
)
def flashinfer_nvfp4_quantized_gelu_mlp(config: GPTConfig, *, output_dtype: str = "bfloat16",
                                       input_dtype: str | None = None) -> Any:
    return _quantized_mlp(config, "flashinfer_nvfp4", gated=False, output_dtype=output_dtype, input_dtype=input_dtype)


@register_component(
    "mlp", "flashinfer_nvfp4_quantized_swiglu", backend="flashinfer", modes=("prefill", "decode"),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",),
    dtypes=("float16", "bfloat16", "uint8"),
    contracts=_quantized_contracts("tierweave.ffn.flashinfer_nvfp4_quantized_swiglu", "flashinfer_nvfp4"),
    parameter_schema="swiglu.nvfp4_weight_scales.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="ffn.swiglu.flashinfer_nvfp4.quantized.direct.v1",
    constraints=("NVIDIA GPU; packed NVFP4 weights, linear group-16 E4M3 scales and FP32 global dequant scales; widths aligned to 128.",),
)
def flashinfer_nvfp4_quantized_swiglu_mlp(config: GPTConfig, *, output_dtype: str = "bfloat16",
                                         input_dtype: str | None = None) -> Any:
    return _quantized_mlp(config, "flashinfer_nvfp4", gated=True, output_dtype=output_dtype, input_dtype=input_dtype)


@register_component(
    "mlp", "flashinfer_fp8_gelu", backend="flashinfer", dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"),
    modes=("prefill", "decode"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_matching_contracts("tierweave.ffn.flashinfer_fp8_gelu", modes=("prefill", "decode"),
                                  dtypes=("float16", "bfloat16"), forward_guarantees={}, backward_guarantees={}),
    parameter_schema="gelu.up_down.v1", parameter_layout_kind="direct", parameter_layout_recipe="ffn.gelu.direct.v1",
    constraints=("Requires prepared projection kernels; external weights remain FP16/BF16.",
                 "NVIDIA GPU; projection alignment padding belongs to the backend."),
)
def flashinfer_fp8_gelu_mlp(config: GPTConfig) -> Any:
    return _flashinfer_mlp(config, "flashinfer_fp8", gated=False)


@register_component(
    "mlp", "flashinfer_fp8_swiglu", backend="flashinfer", dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"),
    modes=("prefill", "decode"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_matching_contracts("tierweave.ffn.flashinfer_fp8_swiglu", modes=("prefill", "decode"),
                                  dtypes=("float16", "bfloat16"), forward_guarantees={}, backward_guarantees={}),
    parameter_schema="swiglu.gate_up_down.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="ffn.swiglu.direct.v1",
    constraints=("Requires prepared projection kernels; external weights remain FP16/BF16.",
                 "NVIDIA GPU; projection alignment padding belongs to the backend."),
)
def flashinfer_fp8_swiglu_mlp(config: GPTConfig) -> Any:
    return _flashinfer_mlp(config, "flashinfer_fp8", gated=True)


@register_component(
    "mlp", "flashinfer_nvfp4_gelu", backend="flashinfer", dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"),
    modes=("prefill", "decode"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_matching_contracts("tierweave.ffn.flashinfer_nvfp4_gelu", modes=("prefill", "decode"),
                                  dtypes=("float16", "bfloat16"), forward_guarantees={}, backward_guarantees={}),
    parameter_schema="gelu.up_down.v1", parameter_layout_kind="direct", parameter_layout_recipe="ffn.gelu.direct.v1",
    constraints=("Requires prepared projection kernels; external weights remain FP16/BF16.",
                 "NVIDIA GPU; projection alignment padding belongs to the backend."),
)
def flashinfer_nvfp4_gelu_mlp(config: GPTConfig) -> Any:
    return _flashinfer_mlp(config, "flashinfer_nvfp4", gated=False)


@register_component(
    "mlp", "flashinfer_nvfp4_swiglu", backend="flashinfer", dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"),
    modes=("prefill", "decode"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_matching_contracts("tierweave.ffn.flashinfer_nvfp4_swiglu", modes=("prefill", "decode"),
                                  dtypes=("float16", "bfloat16"), forward_guarantees={}, backward_guarantees={}),
    parameter_schema="swiglu.gate_up_down.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="ffn.swiglu.direct.v1",
    constraints=("Requires prepared projection kernels; external weights remain FP16/BF16.",
                 "NVIDIA GPU; projection alignment padding belongs to the backend."),
)
def flashinfer_nvfp4_swiglu_mlp(config: GPTConfig) -> Any:
    return _flashinfer_mlp(config, "flashinfer_nvfp4", gated=True)


__all__ = ("gelu_mlp", "swiglu_mlp", "liger_swiglu_mlp", "flashinfer_fp8_gelu_mlp", "flashinfer_fp8_swiglu_mlp",
           "flashinfer_nvfp4_gelu_mlp", "flashinfer_nvfp4_swiglu_mlp",
           "flashinfer_fp8_quantized_gelu_mlp", "flashinfer_fp8_quantized_swiglu_mlp",
           "flashinfer_nvfp4_quantized_gelu_mlp", "flashinfer_nvfp4_quantized_swiglu_mlp")
