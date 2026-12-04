"""Immutable checkpoint tensor locations and rectangular source read requests.

These values contain metadata only. Logical parameter/optimizer coordinates
belong to the reshard planner; storage references identify saved local tensors.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


def _sizes(value: tuple[int, ...], name: str) -> tuple[int, ...]:
    if not isinstance(value, (tuple, list)) or any(type(item) is not int or item < 0 for item in value):
        raise ValueError(f"Checkpoint tensor {name} must contain nonnegative integers")
    return tuple(value)


@dataclass(frozen=True)
class TensorReference:
    """One dense local tensor in the existing rank-namespaced DCP format."""

    rank: int
    slot: str
    shape: tuple[int, ...]
    dtype: str

    def __post_init__(self) -> None:
        if type(self.rank) is not int or self.rank < 0:
            raise ValueError("Checkpoint tensor rank must be a nonnegative integer")
        if type(self.slot) is not str or len(self.slot) != 8 or not self.slot.isascii() or not self.slot.isdigit():
            raise ValueError("Checkpoint tensor slot must contain eight ASCII digits")
        if type(self.dtype) is not str or not self.dtype or self.dtype.strip() != self.dtype:
            raise ValueError("Checkpoint tensor dtype must be a nonempty name")
        object.__setattr__(self, "shape", _sizes(self.shape, "shape"))

    @property
    def fqn(self) -> str:
        return f"rank_state.rank_{self.rank:05d}.tensors.{self.slot}"

    @property
    def nbytes(self) -> int:
        """Payload size from dtype metadata, without allocating a tensor."""
        import torch

        dtype = getattr(torch, self.dtype, None)
        if not isinstance(dtype, torch.dtype):
            raise ValueError("Checkpoint tensor reference has an unsupported dtype")
        return math.prod(self.shape) * dtype.itemsize


@dataclass(frozen=True)
class TensorRead:
    """Read a source rectangle into a newly allocated tensor of ``lengths``.

    Source offsets are coordinates in the saved local tensor, not global model
    coordinates. Omitting lengths selects the suffix starting at offsets.
    """

    reference: TensorReference
    offsets: tuple[int, ...] | None = None
    lengths: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.reference, TensorReference):
            raise TypeError("Checkpoint reads require a TensorReference")
        shape = self.reference.shape
        offsets = (0,) * len(shape) if self.offsets is None else _sizes(self.offsets, "offsets")
        if len(offsets) != len(shape) or any(start > size for start, size in zip(offsets, shape)):
            raise ValueError("Checkpoint tensor offsets are outside the saved shape")
        lengths = (tuple(size - start for size, start in zip(shape, offsets)) if self.lengths is None
                   else _sizes(self.lengths, "lengths"))
        if len(lengths) != len(shape) or any(start + size > limit for start, size, limit in zip(offsets, lengths, shape)):
            raise ValueError("Checkpoint tensor read region is outside the saved shape")
        object.__setattr__(self, "offsets", offsets)
        object.__setattr__(self, "lengths", lengths)

    @property
    def nbytes(self) -> int:
        """Destination payload size, excluding filesystem-reader scratch."""
        import torch

        dtype = getattr(torch, self.reference.dtype, None)
        if not isinstance(dtype, torch.dtype):
            raise ValueError("Checkpoint tensor reference has an unsupported dtype")
        return math.prod(self.lengths) * dtype.itemsize


__all__ = ("TensorReference", "TensorRead")
