"""Explicit independent matrix units within a canonical two-dimensional parameter.

OptimizerUnitLayout describes mathematics, not storage or TP rank boundaries.
Equal-width row/column blocks become independent matrices in a leading batch
dimension. The block size remains fixed when the model's TP degree changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ...core.parameter_sharding import ParameterShard


@dataclass(frozen=True)
class OptimizerUnitLayout:
    axis: int
    block_size: int

    def __post_init__(self) -> None:
        if type(self.axis) is not int or self.axis not in (0, 1):
            raise ValueError("Optimizer unit axis must be 0 or 1 for a two-dimensional matrix")
        if type(self.block_size) is not int or self.block_size < 1:
            raise ValueError("Optimizer unit block_size must be a positive integer")

    @property
    def signature(self) -> tuple[int, int]:
        return self.axis, self.block_size

    def batch_shape(self, shape: Sequence[int]) -> tuple[int, int, int]:
        dimensions = tuple(shape)
        if len(dimensions) != 2 or any(type(size) is not int or size < 1 for size in dimensions):
            raise ValueError("Optimizer unit layouts require a positive two-dimensional parameter shape")
        if dimensions[self.axis] % self.block_size:
            raise ValueError("Optimizer unit block_size must divide the selected parameter axis")
        count = dimensions[self.axis] // self.block_size
        return ((count, self.block_size, dimensions[1]) if self.axis == 0
                else (count, dimensions[0], self.block_size))

    def is_local(self, shard: ParameterShard) -> bool:
        """Whether this storage shard contains complete independent units."""
        if not isinstance(shard, ParameterShard):
            raise TypeError("Optimizer unit locality requires a ParameterShard")
        self.batch_shape(shard.global_shape)
        return (not shard.is_sharded or (shard.axis == self.axis and all(
            start % self.block_size == stop % self.block_size == 0 for start, stop in shard.ranges)))


__all__ = ["OptimizerUnitLayout"]
