"""Composable reference GPT; imports are independent of PyTorch and training."""

from .config import GPTComponents, GPTConfig
from .components import (
    COMPONENT_MODES, ComponentFactory, ComponentInfo, build_context_parallel_attention,
    build_expert_parallel_moe, build_transformer_engine_attention, flash_attention4,
    get_component_info, list_components, register_component, use_components,
)
from .composition import BlockFactory, GPTBuilder, ModelFactory
from .model import build_gpt, build_sequential_gpt, build_transformer_block

__all__ = ("GPTConfig", "GPTComponents", "ComponentFactory", "register_component", "use_components", "build_gpt",
           "GPTBuilder", "BlockFactory", "ModelFactory", "build_transformer_block", "build_sequential_gpt",
           "build_context_parallel_attention", "build_expert_parallel_moe",
           "build_transformer_engine_attention", "flash_attention4",
           "COMPONENT_MODES", "ComponentInfo", "get_component_info", "list_components")
