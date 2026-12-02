"""Dense feed-forward components, usable directly or as MoE experts."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any

from ..config import GPTConfig
from .registry import register_component


@register_component("mlp", "gelu", backend="torch", dependencies=("torch",),
                    modes=("training", "prefill", "decode"),
                    devices=("cpu", "cuda"), parameter_schema="gelu.up_down.v1")
def gelu_mlp(config: GPTConfig) -> Any:
    from torch import nn

    return nn.Sequential(OrderedDict((
        ("up", nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)),
        ("activation", nn.GELU()),
        ("down", nn.Linear(config.intermediate_size, config.hidden_size, bias=config.bias)),
    )))


@register_component("mlp", "swiglu", backend="torch", dependencies=("torch",),
                    modes=("training", "prefill", "decode"),
                    devices=("cpu", "cuda"), parameter_schema="swiglu.gate_up_down.v1")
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

    return SwiGLU()


@register_component(
    "mlp", "liger_swiglu", backend="liger", dependencies=("torch", "liger-kernel", "triton"),
    modes=("training", "prefill", "decode"),
    devices=("cuda",), dtypes=("float16", "bfloat16", "float32"),
    parameter_schema="swiglu.gate_up_down.v1",
    constraints=("Nonempty plain local strided tensors on one CUDA device.",
                 "Fuses SiLU and multiplication, not the surrounding GEMMs.",
                 "First-order autograd; backward may overwrite private gate/up intermediates once."),
)
def liger_swiglu_mlp(config: GPTConfig) -> Any:
    """Fuse gate activation and multiplication, preserving gate/up/down parameters."""
    from torch import nn
    from .norm import _validate_liger_tensors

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
            _validate_liger_tensors("mlp/liger_swiglu", hidden, *self.parameters())
            return self.down(LigerSiLUMulFunction.apply(self.gate(hidden), self.up(hidden)))

    return LigerSwiGLU()


__all__ = ("gelu_mlp", "swiglu_mlp", "liger_swiglu_mlp")
