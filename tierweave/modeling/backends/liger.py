"""On-demand Liger SwiGLU and RMSNorm bindings for plain local tensors.

The caller owns the projections and the current parameter views. Validate
those views before the first projection or any implicit DTensor operation.
"""
from __future__ import annotations

from typing import Any, Callable


def _validate_tensors(
    torch: Any, component: str, hidden: Any, *parameters: Any, norm_size: int | None = None,
) -> None:
    """Validate local kernel inputs before a library can dispatch communication."""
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
    if tensors[0].device.type != "cuda":
        raise ValueError(f"{component} requires CUDA tensors, got {tensors[0].device}")


def prepare_swiglu_forward(parameter_checks: Callable[[Any], tuple[Any, ...]]) -> Callable[[Any, Any], Any]:
    """Bind a forward method for a module with gate, up and down projections."""
    import torch

    try:
        from liger_kernel.ops.swiglu import LigerSiLUMulFunction
    except ImportError as error:
        raise ImportError(
            "mlp/liger_swiglu could not import LigerSiLUMulFunction; install a compatible "
            "liger-kernel with its GPU dependencies."
        ) from error

    silu_mul = LigerSiLUMulFunction.apply

    def forward(self, hidden):
        _validate_tensors(torch, "mlp/liger_swiglu", hidden, *parameter_checks(self))
        return self.down(silu_mul(self.gate(hidden), self.up(hidden)))

    return forward


def build_rms_norm(hidden_size: int, eps: float) -> Any:
    """Return the native module so its weight and forward settings remain visible."""
    import torch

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
            _validate_tensors(torch, "norm/liger_rms_norm", hidden, self.weight, norm_size=hidden_size)
            if hidden.dtype != self.weight.dtype:
                raise ValueError("norm/liger_rms_norm requires matching input and weight dtypes")
            return super().forward(hidden)

    return LocalRMSNorm(hidden_size, eps=eps, offset=0.0, casting_mode="llama", init_fn="ones", in_place=False)


__all__ = ("build_rms_norm", "prepare_swiglu_forward")
