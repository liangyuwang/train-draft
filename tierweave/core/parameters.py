"""Immutable parameter placement metadata, independent of tensor storage."""
from __future__ import annotations

from dataclasses import dataclass

from .precision import DEFAULT_WEIGHT_DTYPE


def _integer(value: int, name: str, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < int(positive):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer")


@dataclass(frozen=True)
class ParameterPlacement:
    """Globally agreed identity, stage, actual replica group and optimizer owner.

    Every rank receives the entire registry, including parameters absent from
    its local store. ``shape`` describes the complete local optimization unit;
    it is never implicitly split by a communication bucket. Distinct tensor or
    expert shards have different keys. All ranks in ``group`` hold copies of
    the SAME unit, including the same logical slice, not merely equal shapes.
    A module's TP/CP/SP communication group is not necessarily this replica group.
    Shared aliases and replicated copies use one key within one stage, with one
    owner for updates and global-gradient-norm accounting. Registering duplicate
    copies as separate keys does not deduplicate their gradients or norm terms.

    Global tensor shape, slice identity and gradient multiplicity are adapter
    obligations; this metadata does not infer or validate them. Optimizers must
    support the chosen unit: local row/column shards do not preserve full-matrix
    Muon semantics merely because their shapes remain two-dimensional.
    """

    key: str
    stage: int
    group: str
    owner_rank: int
    shape: tuple[int, ...]
    dtype: str = DEFAULT_WEIGHT_DTYPE

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("Parameter key must be a nonempty string")
        if not isinstance(self.group, str) or not self.group:
            raise ValueError("Parameter group must be a nonempty string")
        _integer(self.stage, "stage")
        _integer(self.owner_rank, "owner rank")
        if isinstance(self.shape, (str, bytes)):
            raise ValueError("Parameter shape must be a dimension sequence")
        shape = tuple(self.shape)
        for dimension in shape:
            _integer(dimension, "parameter dimension", positive=True)
        if self.dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError("Parameter dtype must match a supported compute-weight dtype")
        object.__setattr__(self, "shape", shape)
