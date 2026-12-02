"""Concrete model adapters implementing training contracts."""

from .functional import ForwardRecord, FunctionalBlock
from .gpt import gpt_invocations
from .parallel import make_parallel_invocation_factory, parallel_fused_implementations

__all__ = ("ForwardRecord", "FunctionalBlock", "gpt_invocations",
           "make_parallel_invocation_factory", "parallel_fused_implementations")
