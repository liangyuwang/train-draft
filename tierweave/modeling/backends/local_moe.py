"""Local ScatterMoE and SonicMoE kernels using the caller's current expert views."""
from __future__ import annotations

from typing import Any, Callable, Iterable

from .device import device_capability


_SONIC_ARCHITECTURES = ((9, 0), (10, 0))


def sonicmoe_device_supported(torch: Any) -> bool:
    """Check the selected trial device without loading SonicMoE."""
    return torch.version.hip is None and device_capability(torch) in _SONIC_ARCHITECTURES


def _check_input(torch: Any, kernel: str, hidden: Any, width: int) -> None:
    if type(hidden) not in (torch.Tensor, torch.nn.Parameter):
        raise TypeError(f"{kernel} input must be a plain local Tensor or Parameter")
    if hidden.layout != torch.strided:
        raise ValueError(f"{kernel} input must use strided layout")
    if hidden.ndim not in (2, 3) or hidden.shape[-1] != width:
        raise ValueError(f"{kernel} expects [tokens, hidden] or [batch, sequence, hidden]")


def _check_parameters(torch: Any, kernel: str, hidden: Any, parameters: Iterable[tuple[Any, Any]]) -> None:
    """Reject implicit distributed dispatch before any router arithmetic or weight packing."""
    local = (torch.Tensor, torch.nn.Parameter)
    for name, parameter in parameters:
        if type(parameter) not in local:
            raise TypeError(f"{kernel} parameter {name} must be a plain local Tensor or Parameter")
        if parameter.layout != torch.strided:
            raise ValueError(f"{kernel} parameter {name} must use strided layout")
        if parameter.dtype != hidden.dtype:
            raise ValueError(f"{kernel} input and parameter dtypes must match: {name}")
        if parameter.device != hidden.device:
            raise ValueError(f"{kernel} input and parameter devices must match: {name}")


def prepare_scattermoe(width: int, num_experts: int, top_k: int) -> tuple[Callable, Callable, Callable]:
    """Bind the projections separately so standalone execution can pack one at a time."""
    import torch

    try:
        from scattermoe.parallel_experts import flatten_sort_count, parallel_linear
    except ModuleNotFoundError as error:
        if error.name == "scattermoe":
            raise ImportError(
                "The scattermoe component requires optional dependency scattermoe "
                "with its 0.3 functional API; install it before selecting this component"
            ) from error
        raise

    def inputs(hidden, parameters):
        _check_input(torch, "ScatterMoE", hidden, width)
        if not hidden.is_cuda or hidden.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("ScatterMoE requires CUDA float16, bfloat16 or float32 input")
        if torch.is_autocast_enabled("cuda"):
            raise ValueError("ScatterMoE requires explicit matching dtypes, without CUDA autocast")
        _check_parameters(torch, "ScatterMoE", hidden, parameters)
        return hidden.reshape(-1, width)

    def project_up(flat, expert_ids, weight, bias):
        routes = flatten_sort_count(expert_ids, num_experts)
        projected = parallel_linear(flat, weight, top_k, *routes, expert_biases=bias, grouped_out=True)
        return projected, routes

    def project_down(activated, routes, gates, weight, bias):
        return parallel_linear(activated, weight, 1, *routes, expert_biases=bias, grouped_in=True, gates=gates)

    return inputs, project_up, project_down


def prepare_sonicmoe(width: int, top_k: int) -> tuple[Callable, Callable]:
    """Bind validation and the fused selected-top-k SwiGLU autograd API."""
    import torch

    try:
        from sonicmoe.functional import moe_TC_softmax_topk_layer
    except ModuleNotFoundError as error:
        if error.name == "sonicmoe":
            raise ImportError(
                "The sonicmoe component requires optional dependency sonic-moe>=0.1.2,<0.2 "
                "with its public autograd API; install a compatible CUDA build before selecting it"
            ) from error
        raise

    def inputs(hidden, parameters):
        _check_input(torch, "SonicMoE", hidden, width)
        if not hidden.is_cuda or torch.version.hip is not None:
            raise ValueError("SonicMoE requires NVIDIA CUDA tensors")
        if hidden.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("SonicMoE requires float16 or bfloat16 input")
        if device_capability(torch, hidden.device) not in _SONIC_ARCHITECTURES:
            raise ValueError("SonicMoE currently supports compatible NVIDIA GPUs")
        if hidden.device.index != torch.cuda.current_device():
            raise ValueError("SonicMoE input must use the current CUDA device")
        if torch.is_autocast_enabled("cuda"):
            raise ValueError("SonicMoE requires explicit matching dtypes, without CUDA autocast")
        if torch.compiler.is_compiling():
            raise ValueError("SonicMoE adapter does not support torch.compile")
        _check_parameters(torch, "SonicMoE", hidden, parameters)
        flat = hidden.reshape(-1, width).contiguous()
        if flat.shape[0] * top_k >= 2**31:
            raise ValueError("SonicMoE routed token count exceeds int32 metadata capacity")
        return flat

    def run(flat, router, w1, b1, w2, b2):
        # Both the calling stream and grad mode can change during recomputation.
        output, _, _ = moe_TC_softmax_topk_layer(
            flat, router.contiguous(), w1, b1, w2, b2, top_k,
            torch.cuda.current_stream(flat.device).cuda_stream,
            activation_type="swiglu", is_inference_mode_enabled=not torch.is_grad_enabled(),
            is_softmax_over_topk=True, norm_topk_probs=False, concat_layout=True,
        )
        return output

    return inputs, run


__all__ = ("prepare_scattermoe", "prepare_sonicmoe", "sonicmoe_device_supported")
