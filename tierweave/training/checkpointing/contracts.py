"""Checkpoint state contracts, independent of persistence and live execution.

StateDescriptor separates logical meaning from the current physical layout.
Providers return owned CPU snapshots and validate without changing live state.
CheckpointInfo describes a completed save or restore, not a running engine.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Protocol


def json_record(value: Any) -> Any:
    """Copy metadata to a strict JSON tree; tuples represent immutable arrays."""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Checkpoint metadata numbers must be finite")
        return value
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise TypeError("Checkpoint metadata keys must be strings")
        return {key: json_record(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_record(item) for item in value]
    raise TypeError("Checkpoint metadata must contain only JSON values")


def metadata_digest(value: Any) -> str:
    encoded = json.dumps(json_record(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class StateDescriptor:
    kind: str
    version: int
    logical: Mapping[str, Any]
    layout: Mapping[str, Any]

    def __post_init__(self) -> None:
        if type(self.kind) is not str or not self.kind or self.kind.strip() != self.kind:
            raise ValueError("Checkpoint state kind must be a nonempty trimmed string")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("Checkpoint state version must be a positive integer")
        for name in ("logical", "layout"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise TypeError(f"Checkpoint {name} descriptor must be a mapping")
            object.__setattr__(self, name, _freeze(json_record(value)))

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "version": self.version,
                "logical": json_record(self.logical), "layout": json_record(self.layout)}


class CheckpointState(Protocol):
    """One state owner. Validation must be nonmutating and noncollective.

    state_dict returns an independent CPU snapshot. Optional hooks are
    validate_checkpoint_step(step, state) and validate_distributed_state_dict(state).
    The manager calls the latter only after every rank's local validation passes.
    estimate_snapshot_bytes() is an optional noncollective preflight hook. It
    bounds exported tensor bytes before snapshot allocation, not Python metadata,
    allocator overhead, or total process memory. Budgeted saves require this hook.
    restore_priority defaults to 0; RNGState uses 100 to restore streams after
    ordinary state owners. Applications must order RNG-consuming restores first.
    load_state_dict applies a validated state; hardware/application failures at
    this stage abort recovery, rather than providing transactional rollback.
    """

    def descriptor(self) -> StateDescriptor: ...
    def state_dict(self) -> Any: ...
    def validate_state_dict(self, state: Any) -> None: ...
    def load_state_dict(self, state: Any) -> None: ...


@dataclass(frozen=True)
class CheckpointInfo:
    step: int
    path: Path
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        if type(self.step) is not int or self.step < 0:
            raise ValueError("Checkpoint step must be a nonnegative integer")
        object.__setattr__(self, "path", Path(self.path))
        if not isinstance(self.metadata, Mapping):
            raise TypeError("Checkpoint metadata must be a mapping")
        object.__setattr__(self, "metadata", _freeze(json_record(self.metadata)))


class CheckpointError(RuntimeError):
    """A coordinated checkpoint operation failed before completing its phase."""


def _state_tree(value: Any, *, clone: bool, active: set[int], measure: bool = False) -> Any:
    if value is None or type(value) in (bool, int, str):
        return 0 if measure else value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Checkpoint scalar state must be finite")
        return 0 if measure else value
    if type(value) in (dict, list, tuple):
        identity = id(value)
        if identity in active:
            raise ValueError("Checkpoint state cannot contain reference cycles")
        active.add(identity)
        try:
            if isinstance(value, dict):
                if any(type(key) is not str for key in value):
                    raise TypeError("Checkpoint state mapping keys must be strings")
                if measure:
                    return sum(_state_tree(item, clone=False, active=active, measure=True)
                               for item in value.values())
                return {key: _state_tree(item, clone=clone, active=active) for key, item in value.items()}
            if measure:
                return sum(_state_tree(item, clone=False, active=active, measure=True) for item in value)
            return type(value)(_state_tree(item, clone=clone, active=active) for item in value)
        finally:
            active.remove(identity)
    import torch

    if isinstance(value, torch.Tensor):
        if measure:
            return value.numel() * value.element_size()
        if clone:
            return value.detach().to(device="cpu", copy=True)
        if value.device.type != "cpu":
            raise ValueError("Checkpoint state providers must return CPU tensor snapshots")
        return value
    raise TypeError("Checkpoint state supports tensors, plain containers and scalar values only")


def validate_state_tree(value: Any) -> None:
    _state_tree(value, clone=False, active=set())


def clone_state(value: Any) -> Any:
    return _state_tree(value, clone=True, active=set())


def state_tensor_bytes(value: Any) -> int:
    """Count tensor payload bytes without copying or reading tensor values.

    Live tensors may be on CPU or device. Each tree occurrence is counted because
    snapshot cloning exports it separately, including repeated aliases/views.
    Python/container metadata and allocation overhead are outside this measure.
    """
    return _state_tree(value, clone=False, active=set(), measure=True)


__all__ = ("StateDescriptor", "CheckpointState", "CheckpointInfo", "CheckpointError",
           "json_record", "metadata_digest", "validate_state_tree", "clone_state", "state_tensor_bytes")
