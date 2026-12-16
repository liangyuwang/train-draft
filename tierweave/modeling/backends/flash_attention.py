"""Local FlashAttention kernels for projected [batch, length, 3, heads, width] QKV."""
from __future__ import annotations

from typing import Any, Callable

from .device import device_capability


_CAPABILITY_MAJORS = {"flash_attn": (8, 9), "flash_attn4": (9, 10)}


def flash_attention_device_issue(name: str, torch: Any) -> str | None:
    """Check the selected trial device without loading either optional kernel."""
    majors = _CAPABILITY_MAJORS[name]
    if torch.version.hip is not None or device_capability(torch)[0] not in majors:
        return f"{name} requires NVIDIA CUDA with compute capability major in {majors}"
    return None


def _check_qkv(torch: Any, qkv: Any, name: str) -> None:
    """Use the actual projection device and dtype, including under autocast."""
    if qkv.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError(f"{name} attention requires NVIDIA CUDA tensors")
    if qkv.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"{name} attention requires FP16/BF16 QKV; use matching weights or autocast")
    if device_capability(torch, qkv.device)[0] not in _CAPABILITY_MAJORS[name]:
        raise ValueError(f"{name} attention currently supports CUDA-capable NVIDIA GPUs")
    if name == "flash_attn4" and qkv.device.index != torch.cuda.current_device():
        raise ValueError("flash_attn4 attention requires the input device to be the current CUDA device")


def prepare_flash_attention() -> Callable[[Any, float], Any]:
    """Bind the FlashAttention-2 packed autograd API without fixing the execution device."""
    try:
        from flash_attn import flash_attn_qkvpacked_func
    except (ImportError, OSError) as error:
        raise ImportError(
            "flash_attn attention requires a compatible optional flash-attn >= 2.5.5 CUDA installation"
        ) from error
    import torch

    def run(qkv: Any, dropout: float) -> Any:
        _check_qkv(torch, qkv, "flash_attn")
        return flash_attn_qkvpacked_func(
            qkv, dropout_p=dropout, causal=True, deterministic=torch.are_deterministic_algorithms_enabled(),
        )

    return run


def prepare_flash_attention4() -> Callable[[Any], Any]:
    """Bind the FlashAttention-4 CuTe autograd API for causal attention without dropout."""
    try:
        from flash_attn.cute import flash_attn_func
    except (ImportError, OSError) as error:
        raise ImportError(
            "flash_attn4 attention requires a compatible optional flash-attn-4 >= 4.0.0b28 installation"
        ) from error
    import torch

    def run(qkv: Any) -> Any:
        _check_qkv(torch, qkv, "flash_attn4")
        q, k, v = qkv.unbind(2)
        result = flash_attn_func(q, k, v, causal=True, deterministic=torch.are_deterministic_algorithms_enabled())
        # Unpacking a single Tensor with batch size two would hide an upstream API change.
        if not isinstance(result, tuple) or len(result) != 2:
            raise RuntimeError("flash_attn4 requires flash_attn.cute.flash_attn_func returning (output, logsumexp)")
        value, _ = result
        if (not isinstance(value, torch.Tensor) or value.shape != q.shape
                or value.dtype != q.dtype or value.device != q.device):
            raise RuntimeError("flash_attn4 returned an incompatible output shape, dtype or device")
        return value

    return run


__all__ = ("flash_attention_device_issue", "prepare_flash_attention", "prepare_flash_attention4")
