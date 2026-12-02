"""Buffer-free normalization components."""
from __future__ import annotations

from typing import Any

from ..config import GPTConfig
from .registry import register_component


def _require_liger_cuda(component: str, device: Any) -> None:
    if device.type != "cuda":
        raise ValueError(f"{component} requires CUDA tensors, got {device}")


def _validate_liger_tensors(
    component: str, hidden: Any, *parameters: Any, norm_size: int | None = None,
) -> None:
    """Validate local kernel inputs before a library can dispatch communication."""
    import torch

    tensors = (hidden, *(value for value in parameters if value is not None))
    for value in tensors:
        if type(value) not in (torch.Tensor, torch.nn.Parameter):
            raise TypeError(f"{component} requires plain local torch.Tensor inputs and parameters")
        if value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"{component} supports float16, bfloat16 and float32, got {value.dtype}")
        if value.layout != torch.strided:
            raise ValueError(f"{component} requires strided inputs and parameters")
    if hidden.numel() == 0:
        raise ValueError(f"{component} requires nonempty input")
    if norm_size is not None:
        if hidden.ndim == 0 or hidden.shape[-1] != norm_size:
            raise ValueError(f"{component} requires input feature width {norm_size}")
        if any(value.shape != (norm_size,) for value in tensors[1:]):
            raise ValueError(f"{component} requires one-dimensional norm parameters of length {norm_size}")
    if any(value.device != tensors[0].device for value in tensors[1:]):
        raise ValueError(f"{component} requires inputs and parameters on the same device")
    _require_liger_cuda(component, tensors[0].device)


@register_component("norm", "layer_norm", backend="torch", dependencies=("torch",),
                    modes=("training", "prefill", "decode"),
                    devices=("cpu", "cuda"), parameter_schema="layer_norm.weight_optional_bias.v1")
def layer_norm(config: GPTConfig) -> Any:
    from torch import nn

    return nn.LayerNorm(config.hidden_size, eps=config.norm_eps, bias=config.bias)


@register_component("norm", "rms_norm", backend="torch", dependencies=("torch",),
                    modes=("training", "prefill", "decode"),
                    devices=("cpu", "cuda"), parameter_schema="rms_norm.weight.v1")
def rms_norm(config: GPTConfig) -> Any:
    import torch
    from torch import nn

    class RMSNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(config.hidden_size))

        def forward(self, hidden):
            value = hidden.float()
            value = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + config.norm_eps)
            return value.to(hidden.dtype) * self.weight

    return RMSNorm()


@register_component(
    "norm", "torch_rms_norm", backend="torch", dependencies=("torch",),
    modes=("training", "prefill", "decode"),
    devices=("cpu", "cuda"), parameter_schema="rms_norm.weight.v1",
    constraints=("Requires torch.nn.RMSNorm; native reduction and casting may differ from rms_norm.",),
)
def torch_rms_norm(config: GPTConfig) -> Any:
    """Use the installed PyTorch RMSNorm implementation without changing defaults."""
    from torch import nn

    if not hasattr(nn, "RMSNorm"):
        raise ImportError("norm/torch_rms_norm requires a PyTorch version providing torch.nn.RMSNorm")
    return nn.RMSNorm(config.hidden_size, eps=config.norm_eps)


@register_component(
    "norm", "liger_rms_norm", backend="liger", dependencies=("torch", "liger-kernel", "triton"),
    modes=("training", "prefill", "decode"),
    devices=("cuda",), dtypes=("float16", "bfloat16", "float32"),
    parameter_schema="rms_norm.weight.v1",
    constraints=("Plain local strided tensors on one CUDA device; input and weight must have the same dtype.",
                 "Nonempty input with configured feature width and one-dimensional norm parameters.",
                 "Llama casting, zero weight offset; backward does not overwrite its incoming gradient.",
                 "First-order autograd; one backward per forward."),
)
def liger_rms_norm(config: GPTConfig) -> Any:
    """Liger RMSNorm with the reference weight/casting convention and safe backward."""
    try:
        from liger_kernel.transformers.rms_norm import LigerRMSNorm
    except ImportError as error:
        raise ImportError(
            "norm/liger_rms_norm could not import LigerRMSNorm; install a compatible "
            "liger-kernel with its GPU dependencies."
        ) from error

    class LocalRMSNorm(LigerRMSNorm):
        def forward(self, hidden):
            # Liger's DTensor path gathers implicitly; communication must be declared separately.
            _validate_liger_tensors("norm/liger_rms_norm", hidden, self.weight, norm_size=config.hidden_size)
            if hidden.dtype != self.weight.dtype:
                raise ValueError("norm/liger_rms_norm requires matching input and weight dtypes")
            return super().forward(hidden)

    return LocalRMSNorm(config.hidden_size, eps=config.norm_eps, offset=0.0,
                        casting_mode="llama", init_fn="ones", in_place=False)


@register_component(
    "norm", "liger_layer_norm", backend="liger", dependencies=("torch", "liger-kernel", "triton"),
    modes=("training", "prefill", "decode"),
    devices=("cuda",), dtypes=("float16", "bfloat16", "float32"),
    parameter_schema="layer_norm.weight_optional_bias.v1",
    constraints=("Plain local strided tensors on one CUDA device; bias=False uses an ephemeral zero tensor.",
                 "Nonempty input with configured feature width and one-dimensional norm parameters.",
                 "First-order autograd; one backward per forward."),
)
def liger_layer_norm(config: GPTConfig) -> Any:
    """Use Liger's autograd kernel while retaining nn.LayerNorm parameter semantics."""
    import torch
    from torch import nn

    try:
        from liger_kernel.ops.layer_norm import LigerLayerNormFunction
    except ImportError as error:
        raise ImportError(
            "norm/liger_layer_norm could not import LigerLayerNormFunction; install a "
            "compatible liger-kernel with its GPU dependencies."
        ) from error

    class LocalLayerNorm(nn.LayerNorm):
        def forward(self, hidden):
            _validate_liger_tensors("norm/liger_layer_norm", hidden, self.weight, self.bias,
                                   norm_size=config.hidden_size)
            # LigerLayerNorm's public module always owns a trainable bias. The kernel
            # accepts a tensor, so supply a temporary zero for GPT's bias-free case.
            bias = self.bias if self.bias is not None else torch.zeros_like(self.weight)
            return LigerLayerNormFunction.apply(hidden, self.weight, bias, self.eps)

    return LocalLayerNorm(config.hidden_size, eps=config.norm_eps, bias=config.bias)


__all__ = ("layer_norm", "rms_norm", "torch_rms_norm", "liger_rms_norm", "liger_layer_norm")
