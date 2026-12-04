"""Training parameter replicas and complete-unit optimizer ownership."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from ...core.communication import GroupSpec
from ...core.precision import DEFAULT_WEIGHT_DTYPE


def _integer(value: int, name: str, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < int(positive):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer")


@dataclass(frozen=True)
class OptimizerOwnership:
    """One complete optimizer-state copy owned inside a sharding subgroup."""

    group: GroupSpec
    owner_rank: int

    def __post_init__(self) -> None:
        if not isinstance(self.group, GroupSpec):
            raise TypeError("Optimizer ownership requires a GroupSpec")
        _integer(self.owner_rank, "optimizer owner rank")
        if self.owner_rank not in self.group.ranks:
            raise ValueError("Optimizer owner must belong to its sharding subgroup")
        if self.group.ranks != tuple(sorted(self.group.ranks)):
            raise ValueError("Optimizer sharding group ranks must be sorted")


def _optimizer_owners(values, canonical: int) -> tuple[OptimizerOwnership, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError("optimizer_owners must contain OptimizerOwnership entries")
    values = tuple(values)
    if any(not isinstance(value, OptimizerOwnership) for value in values):
        raise TypeError("optimizer_owners must contain OptimizerOwnership entries")
    seen, names = set(), set()
    for value in values:
        if seen.intersection(value.group.ranks) or value.group.name in names:
            raise ValueError("Optimizer sharding groups must be disjoint and uniquely named")
        seen.update(value.group.ranks)
        names.add(value.group.name)
    if values and canonical not in {value.owner_rank for value in values}:
        raise ValueError("Canonical norm owner must own an optimizer-state copy")
    return tuple(sorted(values, key=lambda value: value.group.name))


class _OptimizerOwnershipView:
    @cached_property
    def owner_ranks(self) -> tuple[int, ...]:
        return (tuple(sorted(value.owner_rank for value in self.optimizer_owners))
                if self.optimizer_owners else (self.owner_rank,))

    @cached_property
    def _ownership_index(self) -> dict[int, OptimizerOwnership]:
        return {rank: value for value in self.optimizer_owners for rank in value.group.ranks}

    def owner_for(self, rank: int) -> int:
        if not self.optimizer_owners:
            return self.owner_rank
        return self._ownership_index[rank].owner_rank

    def optimizer_group_for(self, rank: int) -> GroupSpec | None:
        if not self.optimizer_owners:
            return None
        return self._ownership_index[rank].group

    @cached_property
    def owner_group(self) -> GroupSpec | None:
        if not self.optimizer_owners:
            return None
        ranks = self.owner_ranks
        return GroupSpec(f"optimizer/owners/{self.group}/" + ",".join(map(str, ranks)),
                         "optimizer_owners", ranks)


@dataclass(frozen=True)
class ParameterPlacement(_OptimizerOwnershipView):
    """Globally agreed identity, stage, actual replica group and optimizer owner.

    Every rank receives the entire registry, including parameters absent from
    its local store. ``shape`` describes one complete registered parameter;
    placement, buckets, owner assignment and offload never split it. Different
    experts have different keys. All ranks in ``group`` hold copies of the SAME
    parameter, not merely tensors of equal shape. A module's EP/TP/CP/SP
    participation group is independent of this parameter replica group.
    Shared aliases and replicated copies use one key within one stage.
    owner_rank is the canonical global-gradient-norm owner. With no explicit
    optimizer_owners it also owns the sole master/state copy. An explicit
    partition assigns one complete master/state copy to one owner per subgroup;
    those owners receive the same full-replica gradient before updating.
    Registering duplicate keys does not deduplicate gradients or norm terms.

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
    optimizer_owners: tuple[OptimizerOwnership, ...] = ()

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
        object.__setattr__(self, "optimizer_owners", _optimizer_owners(self.optimizer_owners, self.owner_rank))


__all__ = ('OptimizerOwnership', 'ParameterPlacement')
