"""Concrete model adapters implementing training contracts."""

from .functional import ForwardRecord, FunctionalBlock
from .gpt import gpt_invocations
from .layouts import collect_parameter_layouts
from .optimizer_sharding import collect_optimizer_parameter_shards
from .parallel import make_parallel_invocation_factory, parallel_fused_implementations
from .transformer_engine import make_transformer_engine_invocation_factory, transformer_engine_fused_implementations
from .deep_ep import make_deep_ep_invocation_factory, deep_ep_fused_implementations
from .flash_comm import make_flash_comm_invocation_factory, flash_comm_fused_implementations

__all__ = ("ForwardRecord", "FunctionalBlock", "gpt_invocations", "collect_parameter_layouts", "collect_optimizer_parameter_shards",
           "make_parallel_invocation_factory", "parallel_fused_implementations",
           "make_transformer_engine_invocation_factory", "transformer_engine_fused_implementations",
           "make_deep_ep_invocation_factory", "deep_ep_fused_implementations",
           "make_flash_comm_invocation_factory", "flash_comm_fused_implementations")
