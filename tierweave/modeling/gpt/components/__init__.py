"""Unified component construction, registration and capability queries.

Leaf modules register factories without importing optional kernel libraries.
Only constructing a selected implementation loads its dependencies.
"""

from ..config import ComponentFactory
from .registry import (
    COMPONENT_MODES, ComponentInfo, get_component_info, list_components, register_component, resolve_components,
    use_components,
)
from .attention import (
    build_context_parallel_attention, build_transformer_engine_attention, eager_attention,
    flash_attention, flash_attention4, sdpa_attention,
)
from .embedding import learned_embedding
from .head import linear_head
from .mlp import gelu_mlp, liger_swiglu_mlp, swiglu_mlp
from .moe import build_expert_parallel_moe, build_scattermoe
from .norm import layer_norm, liger_layer_norm, liger_rms_norm, rms_norm, torch_rms_norm


__all__ = ("ComponentFactory", "COMPONENT_MODES", "ComponentInfo", "register_component", "use_components",
           "get_component_info", "list_components", "resolve_components", "learned_embedding",
           "sdpa_attention", "eager_attention", "flash_attention", "flash_attention4", "gelu_mlp", "swiglu_mlp",
           "liger_swiglu_mlp", "layer_norm", "rms_norm", "torch_rms_norm", "liger_layer_norm",
           "liger_rms_norm", "linear_head", "build_context_parallel_attention",
           "build_expert_parallel_moe", "build_scattermoe", "build_transformer_engine_attention")
