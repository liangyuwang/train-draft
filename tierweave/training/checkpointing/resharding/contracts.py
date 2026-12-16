"""Resharding data contracts, independent of placement selection and I/O.

Symbol index:
    TensorRegion       Global full or concatenated-axis tensor coordinates.
    ReplicaCheck       Saved copies that must agree before restore writes.
    TensorAssembly     DCP source rectangles and target-local offsets.
    StoreReshardPlan   Target snapshot template and staging materialization.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ....core.parameter_sharding import ParameterShard
from ....resharding.layout import Shard
from ..tensor_references import TensorRead, TensorReference


@dataclass(frozen=True, init=False)
class TensorRegion(ParameterShard):
    """Checkpoint coordinates, independent of a particular field or optimizer."""

    def __init__(self, global_shape, axis=None, ranges=()):
        super().__init__("checkpoint.region", global_shape, axis, ranges)

    def as_shard(self, slots):
        return Shard.from_parameter_shard(self, tuple(slots))


@dataclass(frozen=True)
class ReplicaCheck:
    identity: tuple[str, ...]
    region: TensorRegion
    references: tuple[TensorReference, ...]

    def __post_init__(self):
        refs = tuple(sorted(set(self.references), key=lambda ref: (ref.rank, ref.slot)))
        if not refs or any((r.shape, r.dtype) != (refs[0].shape, refs[0].dtype) for r in refs):
            raise ValueError("Checkpoint source replicas disagree on tensor metadata")
        object.__setattr__(self, "references", refs)


@dataclass(frozen=True)
class TensorAssembly:
    """Verified DCP source rectangles that fill one independent CPU target."""

    shape: tuple[int, ...]
    dtype: str
    # A tuple locates a rectangle. An integer locates a contiguous range
    # in the flattened target when source and target tensor ranks differ.
    fragments: tuple[tuple[TensorRead, tuple[int, ...] | int], ...]

    @property
    def nbytes(self) -> int:
        # The shared planner proves disjoint, exact destination coverage.
        return sum(read.nbytes for read, _ in self.fragments)


def _references(value: Any) -> tuple[TensorReference | TensorAssembly, ...]:
    found = {}

    def visit(item: Any) -> None:
        if isinstance(item, (TensorReference, TensorAssembly)):
            found[item] = None
        elif isinstance(item, Mapping):
            for child in item.values():
                visit(child)
        elif isinstance(item, (tuple, list)):
            for child in item:
                visit(child)

    visit(value)
    return tuple(found)


@dataclass(frozen=True)
class StoreReshardPlan:
    template: Mapping[str, Any]
    checks: tuple[ReplicaCheck, ...]

    @property
    def references(self) -> tuple[TensorReference | TensorAssembly, ...]:
        return _references(self.template)

    def materialize(self, loaded: Mapping[TensorReference | TensorAssembly, Any]) -> dict[str, Any]:
        """Build independent restore containers; tensor buffers remain in staging."""
        import torch

        def visit(value: Any) -> Any:
            if isinstance(value, (TensorReference, TensorAssembly)):
                tensor = loaded[value]
                if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                        or tuple(tensor.shape) != value.shape
                        or str(tensor.dtype).removeprefix("torch.") != value.dtype
                        or tensor.layout != torch.strided):
                    raise ValueError("Resharded tensor differs from its saved reference")
                return tensor
            if isinstance(value, Mapping):
                return {key: visit(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                children = [visit(item) for item in value]
                return tuple(children) if isinstance(value, tuple) else children
            return value

        return visit(self.template)


__all__ = ("TensorRegion", "ReplicaCheck", "TensorAssembly", "StoreReshardPlan")
