"""Concrete model adapters implementing training contracts."""

from .functional import ForwardRecord, FunctionalBlock
from .gpt import gpt_invocations

__all__ = ("ForwardRecord", "FunctionalBlock", "gpt_invocations")
