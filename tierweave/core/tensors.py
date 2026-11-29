"""Tensor boundary descriptions shared by compilers and model adapters."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .graph import TaskContext


@dataclass(frozen=True)
class TensorSpec:
    """An agreed stage-boundary payload. Dimensions need not match other boundaries."""

    shape: tuple[int, ...]
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if isinstance(self.shape, (str, bytes)):
            raise ValueError("Tensor shape must be a sequence of dimensions")
        shape = tuple(self.shape)
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in shape):
            raise ValueError("Tensor dimensions must be nonnegative integers")
        if self.dtype not in {"float16", "bfloat16", "float32", "float64"}:
            raise ValueError("Pipeline payload dtype must be a floating-point torch dtype name")
        object.__setattr__(self, "shape", shape)

    def allocate(self, context: TaskContext) -> Any:
        torch = context.backend.torch
        return torch.empty(self.shape, dtype=getattr(torch, self.dtype), device=context.backend.device)

    def check(self, tensor: Any) -> None:
        if tuple(tensor.shape) != self.shape or str(tensor.dtype).removeprefix("torch.") != self.dtype:
            raise ValueError(f"Pipeline tensor does not match {self}")
