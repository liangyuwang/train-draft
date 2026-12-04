"""Resharding data contracts, independent of placement selection and I/O.

Symbol index:
    TensorRegion       Global full or concatenated-axis tensor coordinates.
    ReplicaCheck       Saved copies that must agree before restore writes.
    StoreReshardPlan   Target snapshot template and staging materialization.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ....core.parameter_sharding import ParameterShard
from ..tensor_references import TensorReference


@dataclass(frozen=True)
class TensorRegion:
    global_shape: tuple[int, ...]
    axis: int | None = None
    ranges: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        checked = ParameterShard("checkpoint.region", self.global_shape, self.axis, self.ranges)
        object.__setattr__(self, "global_shape", checked.global_shape)
        object.__setattr__(self, "ranges", checked.ranges)

    @property
    def local_shape(self) -> tuple[int, ...]:
        if self.axis is None:
            return self.global_shape
        shape = list(self.global_shape)
        shape[self.axis] = sum(stop - start for start, stop in self.ranges)
        return tuple(shape)


@dataclass(frozen=True)
class ReplicaCheck:
    identity: tuple[str, ...]
    region: TensorRegion
    references: tuple[TensorReference, ...]


def _references(value: Any) -> tuple[TensorReference, ...]:
    found = {}

    def visit(item: Any) -> None:
        if isinstance(item, TensorReference):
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
    def references(self) -> tuple[TensorReference, ...]:
        return _references(self.template)

    def materialize(self, loaded: Mapping[TensorReference, Any]) -> dict[str, Any]:
        """Build independent restore containers; tensor buffers remain in staging."""
        import torch

        def visit(value: Any) -> Any:
            if isinstance(value, TensorReference):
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


__all__ = ("TensorRegion", "ReplicaCheck", "StoreReshardPlan")
