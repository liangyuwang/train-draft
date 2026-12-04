"""Dense feed-forward components, usable directly or as MoE experts.

Math family: down(activation(up(x))), optionally using a separate gate as
down(activation(gate(x)) * up(x)). Activation, gating, widths and bias are
configuration choices; compare backends only with matching choices and weights.
Existing factories select ungated GELU or gated SiLU (SwiGLU).

Implementation index (slot: mlp; all support training/prefill/decode):
    gelu -> gelu_mlp
        PyTorch up -> GELU -> down; CPU/CUDA.
    swiglu -> swiglu_mlp
        PyTorch gate/up/down projections with SiLU gating; CPU/CUDA.
    liger_swiglu -> liger_swiglu_mlp
        Liger/Triton SiLU-and-multiply kernel; local CUDA tensors;
        surrounding GEMMs remain separate; first-order, one backward per forward.

These implementations perform no communication. Whole MoE implementations use
the same mlp slot but live in moe.py. Liger input validation is in ../utils.py;
exact dependencies and dtype constraints are in each register_component record.
Every factory declares all projection weights and biases as direct contiguous
parameters; a containing MoE may explicitly replace that physical arrangement.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any

from ...config import GPTConfig
from .....core.parameter_layout import declare_parameter_layout
from .....core.module_effects import declare_forward_rng
from ..precision_recipes import _matching_contracts
from ..registry import register_component
from ..utils import _parameter_check_values, _validate_liger_tensors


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


__all__ = ("gelu_mlp", "swiglu_mlp", "liger_swiglu_mlp")
