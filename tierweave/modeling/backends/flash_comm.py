"""FlashComm fused dispatch/FC1 and FC2/combine on a borrowed EP context.

The caller supplies the independent differentiable expert replay. Autograd
retains only operands, never the native context's mutable layout or padding.
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple

from ...communication.backends.torch_distributed import group_device, transport_device
from .device import device_capability


class FlashCommBackend(NamedTuple):
    signature: tuple[Any, ...]
    validate: Callable
    apply: Callable


def prepare_flash_comm(kernels: Any, communication: Any, *, hidden_size: int, top_k: int,
                       num_experts: int, replay: Callable) -> FlashCommBackend:
    """Prepare a live single-node context without taking ownership of its resources."""
    import torch
    from torch import nn
    import torch.distributed as dist
    from torch.nn import functional as F
    from torch.autograd.function import once_differentiable

    process_group = communication.process_group
    size, rank = communication.group_spec.size, communication.local_rank
    if dist.get_backend(process_group) != "nccl":
        raise ValueError("flash_comm requires an explicit NCCL process group")
    try:
        from flash_comm.ep_overlap import EPOverlapKernels
    except ImportError as error:
        raise ImportError("Install the reviewed external FlashComm EPOverlapKernels build; "
                          "see docs/component_backends.md") from error
    if not isinstance(kernels, EPOverlapKernels):
        raise TypeError("kernels must be a caller-owned FlashComm EPOverlapKernels")
    if not torch.cuda.is_available() or device_capability(torch) not in ((9, 0), (10, 0)):
        raise ValueError("flash_comm requires a supported CUDA-capable NVIDIA GPU")
    control_device = group_device("nccl", torch_module=torch)
    device_index = control_device.index
    if getattr(process_group, "bound_device_id", None) is not None:
        transport_device(process_group, "nccl", control_device)

    expected = (hidden_size, top_k, num_experts, size, size, 1, rank,
                torch.bfloat16, torch.float32, torch.int32)

    def context_signature():
        if getattr(kernels, "_finalized", False) or kernels.ep_group is not process_group:
            raise ValueError("FlashComm context must be live and use the supplied process group")
        cfg = kernels.config
        actual = (cfg.hidden, cfg.topk, cfg.num_experts, cfg.world_size, cfg.local_world_size,
                  cfg.nnodes, cfg.rank, cfg.token_dtype, cfg.weight_dtype, cfg.offset_dtype)
        if actual != expected or type(cfg.max_m) is not int or cfg.max_m < 1:
            raise ValueError("FlashComm context must match the single-node BF16 model/group and token capacity")
        tile = EPOverlapKernels.cluster_tile_m
        if kernels.expert_alignment < tile or kernels.expert_alignment % tile:
            raise ValueError("FlashComm expert_alignment must be a multiple of cluster_tile_m")
        if type(kernels.num_worst_tokens) is not int or kernels.num_worst_tokens > 0:
            raise ValueError("FlashComm requires num_worst_tokens<=0 and CPU-polled receive counts")
        return (actual, cfg.max_m, kernels.expert_alignment, kernels.num_worst_tokens,
                kernels.check_num_worst_tokens, kernels.capacity_coeff)

    bound_context = context_signature()

    def validate(hidden, parameters, current):
        if context_signature() != bound_context or current is not kernels:
            raise ValueError("FlashComm context changed after module construction")
        local = (type(hidden) in (torch.Tensor, nn.Parameter) and hidden.layout == torch.strided
                 and hidden.ndim in (2, 3) and hidden.shape[-1] == hidden_size
                 and hidden.is_cuda and hidden.dtype == torch.bfloat16
                 and hidden.device.index == device_index == torch.cuda.current_device()
                 and not torch.is_autocast_enabled("cuda") and not torch.compiler.is_compiling())
        if local:
            local = (0 < hidden.numel() // hidden_size <= bound_context[1]
                     and all(type(value) in (torch.Tensor, nn.Parameter)
                             and value.layout == torch.strided and value.dtype == hidden.dtype
                             and value.device == hidden.device for value in parameters))
        # Never take the control tensor device from the tensors being
        # validated: a malformed injected router can live on CPU or meta.
        validity = torch.tensor([int(local)], device=control_device, dtype=torch.int32)
        checks = [torch.empty_like(validity) for _ in range(size)]
        communication.all_gather(checks, validity)
        if any(not check.item() for check in checks):
            raise ValueError("flash_comm ranks require nonempty plain matching BF16 CUDA tensors within token capacity, "
                             "on the bound current device without autocast or torch.compile")

    class FlashForward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, indices, gates, w1, w2):
            projected, received_gates, layout = kernels.dispatch_group_gemm(
                hidden, indices.to(torch.int32), w1.permute(1, 2, 0), None, topk_weights=gates,
            )
            # Both metadata and padding may be context-owned or uninitialized.
            # Consume them immediately; never use a numeric multiply to mask NaN.
            valid = layout.token_src_rank_topk_and_indices != -1
            gate, up = projected.chunk(2, -1)
            safe_gate = torch.where(valid[:, None], gate, torch.zeros_like(gate))
            safe_up = torch.where(valid[:, None], up, torch.zeros_like(up))
            safe_weights = torch.where(valid, received_gates, torch.zeros_like(received_gates))
            activated = (F.silu(safe_gate).float() * safe_up.float() * safe_weights[:, None])
            output, _ = kernels.group_gemm_combine(
                activated.to(hidden.dtype).contiguous(), w2.permute(1, 2, 0), layout, run_reduce=True,
            )
            ctx.save_for_backward(hidden, indices, gates, w1, w2)
            return output

        @staticmethod
        @once_differentiable
        def backward(ctx, grad_output):
            hidden, indices, gates, w1, w2 = ctx.saved_tensors
            with torch.enable_grad():
                variables = tuple(value.detach().requires_grad_() for value in (hidden, gates, w1, w2))
                output = replay(variables[0], indices, variables[1], variables[2], variables[3])
                dx, dgates, dw1, dw2 = torch.autograd.grad(output, variables, grad_output,
                                                         create_graph=False, retain_graph=False)
            return dx, None, dgates, dw1, dw2

    return FlashCommBackend(bound_context, validate, FlashForward.apply)
