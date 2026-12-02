"""Named tensor regions and physical arenas, independent of workload state.

An arena describes only storage geometry and visibility. It does not require
gradients, master weights, optimizer state, or any particular collection of
other arenas. Workload-specific plans validate those relationships separately.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any


_DTYPE_BYTES = {
    "bool": 1, "uint8": 1, "int8": 1, "int16": 2, "int32": 4, "int64": 8,
    "float16": 2, "bfloat16": 2, "float32": 4, "float64": 8,
}


def _integer(value: Any, name: str, *, positive: bool = False) -> None:
    if type(value) is not int or value < int(positive):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer")


def _text(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")


def _tuple(value: Any, name: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence")
    return tuple(value)


@dataclass(frozen=True)
class ParameterRegion:
    """A named tensor view within an arena; offsets are measured in elements."""

    key: str
    offset_elements: int
    numel: int
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        _text(self.key, "region parameter key")
        _integer(self.offset_elements, "offset_elements")
        _integer(self.numel, "numel", positive=True)
        shape = _tuple(self.shape, "shape")
        for dimension in shape:
            _integer(dimension, "shape dimension", positive=True)
        if math.prod(shape) != self.numel:
            raise ValueError("Region numel must match its complete parameter shape")
        object.__setattr__(self, "shape", shape)


@dataclass(frozen=True)
class StorageArena:
    """One typed allocation and its rank-local views, without state semantics."""

    id: str
    dtype: str
    numel: int
    ranks: tuple[int, ...]
    regions: tuple[ParameterRegion, ...]
    location: str
    cpu_locations: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _text(self.id, "buffer id")
        if self.dtype not in _DTYPE_BYTES:
            raise ValueError("Unsupported arena dtype")
        _integer(self.numel, "buffer numel", positive=True)
        ranks = _tuple(self.ranks, "buffer ranks")
        for rank in ranks:
            _integer(rank, "buffer rank")
        if not ranks or len(set(ranks)) != len(ranks):
            raise ValueError("Buffer ranks must be nonempty and unique")
        regions = _tuple(self.regions, "buffer regions")
        if not regions or any(not isinstance(region, ParameterRegion) for region in regions):
            raise ValueError("Buffers require ParameterRegion entries")
        if len({region.key for region in regions}) != len(regions):
            raise ValueError("A buffer cannot contain a parameter twice")
        end = 0
        for region in regions:
            if region.offset_elements < end:
                raise ValueError("Buffer regions must be ordered and nonoverlapping")
            end = region.offset_elements + region.numel
        if end > self.numel:
            raise ValueError("Region exceeds buffer capacity")
        if self.location not in {"cpu", "device"}:
            raise ValueError("Buffer location must be 'cpu' or 'device'")
        cpu_locations = _tuple(self.cpu_locations, "CPU allocation locations")
        if self.location == "cpu":
            if cpu_locations and len(cpu_locations) != len(ranks):
                raise ValueError("CPU allocation locations must align with buffer ranks")
            for target in cpu_locations:
                _integer(target, "CPU allocation rank")
                if target not in ranks:
                    raise ValueError("CPU allocation targets must belong to the buffer ranks")
        elif cpu_locations:
            raise ValueError("Device buffers cannot declare CPU allocation locations")
        object.__setattr__(self, "ranks", ranks)
        object.__setattr__(self, "regions", regions)
        object.__setattr__(self, "cpu_locations", cpu_locations)

    @property
    def nbytes(self) -> int:
        return self.numel * _DTYPE_BYTES[self.dtype]

    def cpu_location(self, rank: int) -> int:
        """The declared CPU allocation endpoint for one consumer."""
        _integer(rank, "CPU allocation consumer rank")
        if self.location != "cpu" or rank not in self.ranks:
            raise KeyError(rank)
        return rank if not self.cpu_locations else self.cpu_locations[self.ranks.index(rank)]


__all__ = ["ParameterRegion", "StorageArena"]
