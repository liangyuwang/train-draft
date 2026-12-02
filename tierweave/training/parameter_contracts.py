"""Training parameter replicas and complete-unit optimizer ownership."""
from __future__ import annotations

from dataclasses import dataclass

from ..core.precision import DEFAULT_WEIGHT_DTYPE


def _integer(value: int, name: str, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < int(positive):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer")


@dataclass(frozen=True)
class ParameterPlacement:
    """Globally agreed identity, stage, actual replica group and optimizer owner.

    Every rank receives the entire registry, including parameters absent from
    its local store. ``shape`` describes one complete registered parameter;
    placement, buckets, owner assignment and offload never split it. Different
    experts have different keys. All ranks in ``group`` hold copies of the SAME
    parameter, not merely tensors of equal shape. A module's EP/TP/CP/SP
    participation group is independent of this parameter replica group.
    Shared aliases and replicated copies use one key within one stage, with one
    owner for updates and global-gradient-norm accounting. Registering duplicate
    copies as separate keys does not deduplicate their gradients or norm terms.

    The adapter supplies the complete logical optimization unit and declares
    gradient contributions exactly once. This metadata cannot inspect whether
    an external adapter already sliced a tensor before registration. In
    particular, Muon requires complete matrices (or batches of them); module
    participation and replica-group mapping never change that arithmetic or
    provide a distributed optimizer for externally split matrices.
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


__all__ = ('ParameterPlacement',)
