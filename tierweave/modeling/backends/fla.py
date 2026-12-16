"""FLA chunk recurrence for projected Gated DeltaNet operands.

Reviewed at flash-linear-attention commit 4be5978b2636e0d59d364931fb790b88c71ff3ec,
fla/ops/gated_delta_rule/chunk.py. The B,T,H,D API accepts normalized queries
and keys, log-space decay and post-sigmoid beta without a head_first argument.
"""
from __future__ import annotations

from typing import Any, Callable

from .device import device_capability


def fla_device_issue(torch: Any) -> str | None:
    """Check the current trial device without loading the optional kernel."""
    if torch.version.hip is not None or device_capability(torch)[0] < 8:
        return "fla_gated_delta requires NVIDIA CUDA with compute capability >= 8"
    return None


def check_fla_input(hidden: Any) -> None:
    """Reject unsupported input placement and precision before projections."""
    import torch

    if hidden.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("fla_gated_delta requires NVIDIA CUDA tensors")
    if hidden.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("fla_gated_delta requires FP16/BF16 inputs and parameters")
    if device_capability(torch, hidden.device)[0] < 8:
        raise ValueError("fla_gated_delta requires a supported CUDA-capable NVIDIA GPU")
    if hidden.device.index != torch.cuda.current_device():
        raise ValueError("fla_gated_delta requires the input device to be the current CUDA device")


def prepare_fla_gated_delta() -> Callable[..., Any]:
    """Bind the external zero-state recurrence once, accepting fresh tensors per call."""
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except (ImportError, OSError) as error:
        raise ImportError(
            "fla_gated_delta requires an external compatible flash-linear-attention CUDA installation"
        ) from error
    import torch

    def run(q: Any, k: Any, v: Any, g: Any, beta: Any, scale: float) -> Any:
        result = chunk_gated_delta_rule(
            q=q, k=k, v=v.contiguous(), g=g.contiguous(), beta=beta.contiguous(),
            scale=scale, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False,
        )
        if not isinstance(result, tuple) or len(result) != 2 or result[1] is not None:
            raise RuntimeError("FLA chunk_gated_delta_rule must return (output, None) without final state")
        output = result[0]
        if (type(output) is not torch.Tensor or output.shape != v.shape
                or output.device != v.device or output.dtype != v.dtype):
            raise RuntimeError("FLA gated delta returned incompatible output shape, dtype or device")
        return output

    return run


__all__ = ("fla_device_issue", "check_fla_input", "prepare_fla_gated_delta")
