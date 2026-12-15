"""Feed-forward families and their public factories (selection slot: mlp).

Family index:
    dense.py  Dense FFN with configurable activation/gating; PyTorch, Liger and
              adapted FlashInfer low-precision projections.
    moe.py    Selected-top-k softmax MoE; local routing, EP, ScatterMoE, SonicMoE,
              DeepEP + DeepGEMM and FlashComm.

Activation and expert choices stay within a family. Backend equivalence requires
matching those choices, routing semantics and parameters; see each file's index.
"""

from .dense import (
    gelu_mlp, liger_swiglu_mlp, swiglu_mlp,
    tensor_parallel_gelu_mlp, tensor_parallel_swiglu_mlp,
    flashinfer_fp8_gelu_mlp, flashinfer_fp8_swiglu_mlp, flashinfer_nvfp4_gelu_mlp, flashinfer_nvfp4_swiglu_mlp,
    flashinfer_fp8_quantized_gelu_mlp, flashinfer_fp8_quantized_swiglu_mlp,
    flashinfer_nvfp4_quantized_gelu_mlp, flashinfer_nvfp4_quantized_swiglu_mlp,
)
from .moe import (
    build_local_moe, build_expert_parallel_moe, build_replicated_expert_parallel_moe, build_scattermoe, build_sonicmoe,
    build_deep_ep_deepgemm_moe, build_flash_comm_moe,
    flashinfer_fp8_moe, flashinfer_nvfp4_moe,
    flashinfer_fp8_quantized_moe, flashinfer_nvfp4_quantized_moe,
)

__all__ = ("gelu_mlp", "swiglu_mlp", "liger_swiglu_mlp",
           "tensor_parallel_gelu_mlp", "tensor_parallel_swiglu_mlp",
           "flashinfer_fp8_gelu_mlp", "flashinfer_fp8_swiglu_mlp", "flashinfer_nvfp4_gelu_mlp", "flashinfer_nvfp4_swiglu_mlp",
           "flashinfer_fp8_quantized_gelu_mlp", "flashinfer_fp8_quantized_swiglu_mlp",
           "flashinfer_nvfp4_quantized_gelu_mlp", "flashinfer_nvfp4_quantized_swiglu_mlp",
           "build_local_moe", "build_expert_parallel_moe", "build_replicated_expert_parallel_moe",
           "build_scattermoe", "build_sonicmoe",
           "build_deep_ep_deepgemm_moe", "build_flash_comm_moe", "flashinfer_fp8_moe", "flashinfer_nvfp4_moe",
           "flashinfer_fp8_quantized_moe", "flashinfer_nvfp4_quantized_moe")
