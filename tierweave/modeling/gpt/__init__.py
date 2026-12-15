"""Composable reference GPT; imports are independent of PyTorch and training."""

from .config import GPTComponents, GPTConfig
from .components import (
    ComponentComparison, ComponentTrial, BenchmarkExemption,
    COMPONENT_MODES, ComponentBenchmark, ComponentFactory, ComponentInfo, build_context_parallel_attention,
    build_expert_parallel_moe, build_replicated_expert_parallel_moe, build_transformer_engine_attention, flash_attention4,
    tensor_parallel_gelu_mlp, tensor_parallel_swiglu_mlp,
    build_sonicmoe, build_deep_ep_deepgemm_moe, build_flash_comm_moe,
    gated_delta_attention, fla_gated_delta_attention,
    get_component_info, list_components, register_component, use_components,
    ComponentContract, ComponentCommunication, BoundComponentContract,
    bind_component_contract, get_component_binding,
)
from .composition import BlockFactory, ExecutionPart, GPTBuilder, ModelFactory
from .model import build_gpt, build_sequential_gpt, build_transformer_block, build_pipeline_gpt, component_builder
from .components.attention import build_tensor_context_parallel_attention, build_tensor_parallel_attention, build_torch_tensor_parallel_attention

__all__ = ("ComponentComparison", "ComponentTrial", "BenchmarkExemption",
           "GPTConfig", "GPTComponents", "ComponentFactory", "register_component", "use_components", "build_gpt",
           "build_tensor_parallel_attention", "build_tensor_context_parallel_attention", "build_torch_tensor_parallel_attention",
           "tensor_parallel_gelu_mlp", "tensor_parallel_swiglu_mlp",
           "ComponentContract", "ComponentCommunication", "BoundComponentContract",
           "bind_component_contract", "get_component_binding",
           "GPTBuilder", "component_builder", "BlockFactory", "ModelFactory", "ExecutionPart",
           "build_transformer_block", "build_sequential_gpt", "build_pipeline_gpt",
           "build_context_parallel_attention", "build_expert_parallel_moe", "build_replicated_expert_parallel_moe",
           "build_transformer_engine_attention", "flash_attention4",
           "build_sonicmoe", "build_deep_ep_deepgemm_moe", "build_flash_comm_moe",
           "gated_delta_attention", "fla_gated_delta_attention",
           "COMPONENT_MODES", "ComponentBenchmark", "ComponentInfo", "get_component_info", "list_components")
