"""Execution backend adapters. Tensor libraries load only when a backend is created."""

from .torch import (
    TorchBackend,
)

__all__ = [
    "TorchBackend",
]
