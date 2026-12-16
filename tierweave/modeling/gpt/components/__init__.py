"""Unified component construction, registration and capability queries.

Source map (functional package -> math family -> implementation):
    embedding/    learned.py: token and position tables; slot: embedding.
    attention/    softmax.py: local, CP and TP/SP causal softmax attention;
                  gated_delta.py: PyTorch/FLA Gated DeltaNet; slot: attention.
    ffn/          dense.py and moe.py: dense/routed feed-forward; slot: mlp.
    norm/         rms.py: reference, PyTorch and Liger RMSNorm; slot: norm.
    head/         linear.py: vocabulary projection; slot: head.
    registry.py   Capability records, registration, queries and use_components.
    contracts.py  Valid mode/precision combinations and logical group requirements.
    precision_recipes.py  Shared declarations used explicitly by family factories.
    declarations.py  Lazy comparison inputs and shared rate calculations.
    parallel_inputs.py  Distributed comparison preparation and rank-local projections.
    utils.py      Shared backend loading and input/group validation helpers.
    parallel_linear.py  Official PyTorch TP projections over local parameter storage.

Locate an indexed symbol with ``rg -n '^def <factory>' <file>``. Each factory's
register_component declaration is the detailed capability source; query it
with ``get_component_info`` or ``list_components``.
Keep each package/family index in sync when adding or changing an implementation.
Family files group a configurable mathematical definition, not a kernel provider.
Equivalence requires matching configuration, parameters and logical input/output
layouts.

Leaf modules register factories without importing optional kernel libraries.
Only constructing a selected implementation loads its dependencies.
"""

from ..config import ComponentFactory
from .registry import (
    ComponentComparison, ComponentTrial, BenchmarkExemption,
    COMPONENT_MODES, ComponentBenchmark, ComponentInfo, get_component_info, list_components,
    register_component, resolve_components, use_components, bind_component_contract, get_component_binding,
)
from .contracts import ComponentContract, ComponentCommunication, BoundComponentContract
from .attention import (
    build_context_parallel_attention, build_transformer_engine_attention, build_tensor_parallel_attention, eager_attention,
    build_tensor_context_parallel_attention, build_torch_tensor_parallel_attention,
    auto_attention, flash_attention, flash_attention4, flashinfer_attention, sdpa_attention,
    flashinfer_fp8_attention, flashinfer_nvfp4_attention,
    flashinfer_fp8_quantized_attention, flashinfer_nvfp4_quantized_attention,
    gated_delta_attention, fla_gated_delta_attention,
)
from .embedding import learned_embedding
from .head import (linear_head, flashinfer_fp8_head, flashinfer_nvfp4_head,
                   flashinfer_fp8_quantized_head, flashinfer_nvfp4_quantized_head)
from .ffn import (
    build_expert_parallel_moe, build_replicated_expert_parallel_moe, build_scattermoe, build_sonicmoe,
    build_deep_ep_deepgemm_moe, build_flash_comm_moe, gelu_mlp, liger_swiglu_mlp, swiglu_mlp,
    tensor_parallel_gelu_mlp, tensor_parallel_swiglu_mlp,
    flashinfer_fp8_moe, flashinfer_nvfp4_moe,
    flashinfer_fp8_quantized_moe, flashinfer_nvfp4_quantized_moe,
    flashinfer_fp8_gelu_mlp, flashinfer_fp8_swiglu_mlp, flashinfer_nvfp4_gelu_mlp, flashinfer_nvfp4_swiglu_mlp,
    flashinfer_fp8_quantized_gelu_mlp, flashinfer_fp8_quantized_swiglu_mlp,
    flashinfer_nvfp4_quantized_gelu_mlp, flashinfer_nvfp4_quantized_swiglu_mlp,
)
from .norm import liger_rms_norm, rms_norm, torch_rms_norm


__all__ = ("ComponentComparison", "ComponentTrial", "BenchmarkExemption",
           "ComponentFactory", "COMPONENT_MODES", "ComponentBenchmark", "ComponentInfo",
           "register_component", "use_components",
           "ComponentContract", "ComponentCommunication", "BoundComponentContract",
           "bind_component_contract", "get_component_binding",
           "get_component_info", "list_components", "resolve_components", "learned_embedding",
           "auto_attention", "sdpa_attention", "eager_attention", "flash_attention", "flash_attention4", "flashinfer_attention", "gelu_mlp", "swiglu_mlp",
           "liger_swiglu_mlp", "rms_norm", "torch_rms_norm",
           "flashinfer_fp8_attention", "flashinfer_nvfp4_attention", "flashinfer_fp8_head", "flashinfer_nvfp4_head",
           "flashinfer_fp8_gelu_mlp", "flashinfer_fp8_swiglu_mlp", "flashinfer_nvfp4_gelu_mlp", "flashinfer_nvfp4_swiglu_mlp",
           "flashinfer_fp8_quantized_attention", "flashinfer_nvfp4_quantized_attention",
           "flashinfer_fp8_quantized_head", "flashinfer_nvfp4_quantized_head",
           "flashinfer_fp8_quantized_gelu_mlp", "flashinfer_fp8_quantized_swiglu_mlp",
           "flashinfer_nvfp4_quantized_gelu_mlp", "flashinfer_nvfp4_quantized_swiglu_mlp",
           "liger_rms_norm", "linear_head", "build_context_parallel_attention", "build_tensor_parallel_attention",
           "build_tensor_context_parallel_attention", "build_torch_tensor_parallel_attention",
           "tensor_parallel_gelu_mlp", "tensor_parallel_swiglu_mlp",
           "build_expert_parallel_moe", "build_replicated_expert_parallel_moe", "build_scattermoe", "build_transformer_engine_attention",
           "build_sonicmoe", "build_deep_ep_deepgemm_moe", "build_flash_comm_moe", "flashinfer_fp8_moe", "flashinfer_nvfp4_moe",
           "flashinfer_fp8_quantized_moe", "flashinfer_nvfp4_quantized_moe",
           "gated_delta_attention", "fla_gated_delta_attention")
