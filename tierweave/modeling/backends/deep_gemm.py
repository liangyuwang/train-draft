"""Prepared DeepGEMM BF16 grouped linear computation and first-order autograd.

The caller owns routing, expert parameters and the per-call row-to-expert layout.
This backend holds no weights, activation tensors, communication state or engine
resources. Optional dependencies load only when the implementation is selected.
"""
from __future__ import annotations

from typing import Any

from .device import device_capability, kernel_device


class DeepGEMMGroupedLinear:
    """Bind a CUDA device and native alignment for grouped BF16 linear calls.

    Forward and input gradients use DeepGEMM. Weight gradients deliberately use
    per-expert FP32 accumulation, including complete zero gradients for unused
    experts. This is the existing first-order recipe, not a fused wgrad claim.
    """

    def __init__(self, *, device: Any) -> None:
        import torch
        from torch.autograd.function import once_differentiable

        try:
            import deep_gemm
        except ImportError as error:
            raise ImportError("Install the reviewed external DeepGEMM BF16 build; "
                              "see docs/component_backends.md") from error
        if not callable(getattr(deep_gemm, "m_grouped_bf16_gemm_nt_contiguous", None)):
            raise ImportError("DeepGEMM must provide m_grouped_bf16_gemm_nt_contiguous")
        device = kernel_device(torch, device)
        if (device.type != "cuda" or not torch.cuda.is_available()
                or device_capability(torch, device)[0] not in (9, 10)):
            raise ValueError("DeepGEMM requires a supported CUDA-capable NVIDIA GPU")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        alignment = deep_gemm.get_mk_alignment_for_contiguous_layout()
        if type(alignment) is not int or alignment < 1:
            raise ValueError("DeepGEMM returned an invalid expert alignment")
        self.device, self.alignment = device, alignment
        self._library = deep_gemm

        class GroupedLinear(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, weight, layout):
                ctx.save_for_backward(x, weight, layout)
                output = x.new_zeros((x.shape[0], weight.shape[1]))
                deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                    x.contiguous(), weight.contiguous(), output, layout, ensure_zero_padding=True,
                )
                return output

            @staticmethod
            @once_differentiable
            def backward(ctx, dy):
                x, weight, layout = ctx.saved_tensors
                dx = x.new_zeros(x.shape)
                deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                    dy.contiguous(), weight.transpose(1, 2).contiguous(), dx, layout,
                    ensure_zero_padding=True,
                )
                dw = torch.stack([
                    (dy[layout == index].float().T @ x[layout == index].float()).to(weight.dtype)
                    for index in range(weight.shape[0])
                ])
                return dx, dw, None

        self._apply = GroupedLinear.apply

    def check_alignment(self) -> None:
        """Check before the caller admits a complete communicating operation."""
        if self._library.get_mk_alignment_for_contiguous_layout() != self.alignment:
            raise RuntimeError("DeepGEMM global alignment changed after backend construction")

    def validate_inputs(self, hidden: Any, parameters: Any, width: int) -> None:
        """Validate the supported tensor recipe before collective admission."""
        import torch
        from torch import nn

        if (type(hidden) is not torch.Tensor or hidden.layout != torch.strided
                or hidden.ndim not in (2, 3) or hidden.shape[-1] != width):
            raise ValueError("DeepGEMM requires plain strided [tokens, hidden] or [B,S,H]")
        if (hidden.device != self.device or hidden.dtype != torch.bfloat16
                or torch.cuda.current_device() != self.device.index or torch.is_autocast_enabled()
                or torch.compiler.is_compiling()):
            raise ValueError("DeepGEMM needs BF16 on its current CUDA device, without autocast/torch.compile")
        if any(type(p) not in (torch.Tensor, nn.Parameter) or p.device != hidden.device
               or p.dtype != hidden.dtype or p.layout != torch.strided for p in parameters):
            raise ValueError("DeepGEMM parameters must be plain matching BF16 CUDA tensors")

    def __call__(self, x: Any, weight: Any, layout: Any) -> Any:
        """Apply expert-major weights to rows; layout -1 identifies padding.

        The caller supplies a contiguous int32 layout and completes input and
        alignment admission before any communicating part of its computation.
        Current operands are retained only by the invocation's autograd state.
        """
        return self._apply(x, weight, layout)
