"""Attention families and their public factories (slot: attention).

Family index:
    softmax.py  Causal softmax attention: eager/SDPA, FA2/FA4, native CP, TP/SP and joint TP × CP,
                official PyTorch TP/SP, TE CP and explicit FlashInfer paged KV.
    gated_delta.py  Gated DeltaNet: PyTorch recurrence reference and FLA chunk kernel.
    benchmark.py  Registry-discovered local causal training comparison.

Read the family's opening contract/index, then locate the selected factory.
Head configuration and parallel layout are choices within a mathematical family.
"""

from .softmax import (
    build_context_parallel_attention, build_transformer_engine_attention, build_tensor_parallel_attention,
    build_tensor_context_parallel_attention, build_torch_tensor_parallel_attention,
    auto_attention, eager_attention, flash_attention, flash_attention4, flashinfer_attention, sdpa_attention,
    flashinfer_fp8_attention, flashinfer_nvfp4_attention,
    flashinfer_fp8_quantized_attention, flashinfer_nvfp4_quantized_attention,
)
from .gated_delta import gated_delta_attention, fla_gated_delta_attention

__all__ = ("auto_attention", "sdpa_attention", "eager_attention", "flash_attention", "flash_attention4", "flashinfer_attention",
           "flashinfer_fp8_attention", "flashinfer_nvfp4_attention",
           "flashinfer_fp8_quantized_attention", "flashinfer_nvfp4_quantized_attention",
           "build_context_parallel_attention", "build_transformer_engine_attention", "build_tensor_parallel_attention",
           "build_tensor_context_parallel_attention", "build_torch_tensor_parallel_attention",
           "gated_delta_attention", "fla_gated_delta_attention")
