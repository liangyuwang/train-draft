"""Explicit model adapters; importing them does not load tensor or kernel libraries."""

from .functional import TorchModelAdapter
from .gpt import gpt_adapter

__all__ = ("TorchModelAdapter", "gpt_adapter")
