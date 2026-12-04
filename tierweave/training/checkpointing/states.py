"""Reusable checkpoint participants for application state and random streams.

MappingState owns a named state tree while preserving its caller's dictionary;
StatefulState adapts an object with explicit validation; RNGState captures only
the default CPU stream and the CUDA/generator streams explicitly selected.
Descriptors contain schemas and placement, never the changing state values.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence
import random
from typing import Any

from .contracts import StateDescriptor, clone_state, state_tensor_bytes, validate_state_tree


def _callback(value: Any, name: str) -> None:
    if value is not None and not callable(value):
        raise TypeError(f"{name} must be callable or None")


def _step(step: int) -> None:
    if type(step) is not int or step < 0:
        raise ValueError("Checkpoint step must be a nonnegative integer")


class MappingState:
    """Checkpoint a mutable mapping of tensors and serializable scalar trees.

    Keys are structural; values may change between saves. Restoring replaces
    values with independent CPU trees and preserves the mapping object itself.
    Use StatefulState for objects that require device-specific restoration.
    Validators must inspect their arguments without modifying live state.
    """

    def __init__(self, mapping: MutableMapping[str, Any], *, schema: str = "application",
                 version: int = 1, validator: Callable[[Any], None] | None = None,
                 step_validator: Callable[[int, Any], None] | None = None) -> None:
        if not isinstance(mapping, MutableMapping):
            raise TypeError("MappingState requires a mutable mapping")
        if any(type(key) is not str for key in mapping):
            raise TypeError("Checkpoint mapping keys must be strings")
        if type(schema) is not str or not schema or schema.strip() != schema:
            raise ValueError("MappingState schema must be nonempty trimmed text")
        _callback(validator, "validator")
        _callback(step_validator, "step_validator")
        self.mapping = mapping
        self._keys = frozenset(mapping)
        self._validator, self._step_validator = validator, step_validator
        self._descriptor = StateDescriptor("mapping", version,
                                           {"schema": schema, "keys": sorted(mapping)}, {})

    def descriptor(self) -> StateDescriptor:
        if self.mapping.keys() != self._keys:
            raise ValueError("MappingState keys changed from its declared schema")
        return self._descriptor

    def state_dict(self) -> dict[str, Any]:
        snapshot = clone_state(dict(self.mapping))
        self.validate_state_dict(snapshot)
        return snapshot

    def estimate_snapshot_bytes(self) -> int:
        self.descriptor()
        return state_tensor_bytes(dict(self.mapping))

    def validate_state_dict(self, state: Any) -> None:
        self.descriptor()
        validate_state_tree(state)
        if type(state) is not dict or state.keys() != self._keys:
            raise ValueError("Checkpoint mapping keys differ from its declared schema")
        if self._validator is not None:
            self._validator(state)

    def validate_checkpoint_step(self, step: int, state: Any) -> None:
        _step(step)
        if self._step_validator is not None:
            self._step_validator(step, state)

    def load_state_dict(self, state: Any) -> None:
        self.validate_state_dict(state)
        restored = clone_state(state)
        self.mapping.clear()
        self.mapping.update(restored)


class StatefulState:
    """Adapt explicit state_dict/load_state_dict methods with a pure validator.

    The caller supplies the compatibility description and validation because
    inspecting an arbitrary object's current state cannot establish its schema.
    Budgeted saves additionally require a pure snapshot_bytes callback that
    bounds tensor payload bytes without building the snapshot itself.
    """

    def __init__(self, value: Any, *, kind: str, validator: Callable[[Any], None],
                 version: int = 1, logical: Mapping[str, Any] | None = None,
                 layout: Mapping[str, Any] | None = None,
                 step_validator: Callable[[int, Any], None] | None = None,
                 snapshot_bytes: Callable[[], int] | None = None) -> None:
        if not callable(getattr(value, "state_dict", None)) or not callable(getattr(value, "load_state_dict", None)):
            raise TypeError("StatefulState requires state_dict and load_state_dict methods")
        if not callable(validator):
            raise TypeError("StatefulState requires an explicit callable validator")
        _callback(step_validator, "step_validator")
        _callback(snapshot_bytes, "snapshot_bytes")
        self.value, self._validator, self._step_validator = value, validator, step_validator
        self._snapshot_bytes = snapshot_bytes
        self._descriptor = StateDescriptor(kind, version, {} if logical is None else logical,
                                           {} if layout is None else layout)

    def descriptor(self) -> StateDescriptor:
        return self._descriptor

    def state_dict(self) -> Any:
        snapshot = clone_state(self.value.state_dict())
        self.validate_state_dict(snapshot)
        return snapshot

    def estimate_snapshot_bytes(self) -> int:
        if self._snapshot_bytes is None:
            raise ValueError("Budgeted StatefulState snapshots require a snapshot_bytes callback")
        size = self._snapshot_bytes()
        if type(size) is not int or size < 0:
            raise ValueError("snapshot_bytes must return a nonnegative integer")
        return size

    def validate_state_dict(self, state: Any) -> None:
        validate_state_tree(state)
        self._validator(state)

    def validate_checkpoint_step(self, step: int, state: Any) -> None:
        _step(step)
        if self._step_validator is not None:
            self._step_validator(step, state)

    def load_state_dict(self, state: Any) -> None:
        self.validate_state_dict(state)
        self.value.load_state_dict(clone_state(state))


def _generator_state(state: Any, device: Any, name: str) -> None:
    import torch

    if (not isinstance(state, torch.Tensor) or state.device.type != "cpu"
            or state.dtype != torch.uint8 or state.ndim != 1 or not state.numel()):
        raise ValueError(f"Checkpoint {name} must be a nonempty CPU byte tensor")
    # Use a separate stream to validate the backend-specific byte format.
    torch.Generator(device=device).set_state(state)


class RNGState:
    """Default CPU/Python RNG and explicitly named or device-selected streams.

    CUDA devices default to an empty list. Constructing a CPU-only participant
    does not enumerate or initialize CUDA devices. Validation never advances or
    rewrites the captured global streams or caller-provided generators.
    """

    # Other state owners may consume random numbers while restoring themselves.
    # The manager agrees on this ordering before any provider applies state.
    restore_priority: int = 100

    def __init__(self, generators: Mapping[str, Any] | None = None, *,
                 cuda_devices: Sequence[Any] | None = None, include_python: bool = True) -> None:
        import torch

        if type(include_python) is not bool:
            raise TypeError("include_python must be a bool")
        if generators is not None and not isinstance(generators, Mapping):
            raise TypeError("Named RNG generators must be a mapping")
        streams = {} if generators is None else dict(generators)
        for name, generator in streams.items():
            if type(name) is not str or not name or name.strip() != name:
                raise ValueError("Generator names must be nonempty trimmed text")
            if not isinstance(generator, torch.Generator) or generator.device.type not in {"cpu", "cuda"}:
                raise TypeError("RNGState supports named CPU or CUDA torch.Generator streams")
        identities = [id(torch.default_generator), *(id(generator) for generator in streams.values())]
        if len(set(identities)) != len(identities):
            raise ValueError("Named RNG streams must be distinct from each other and the default CPU stream")
        if isinstance(cuda_devices, (str, bytes)):
            raise TypeError("cuda_devices must be a sequence of CUDA devices")
        devices = []
        for item in (() if cuda_devices is None else cuda_devices):
            if type(item) is bool:
                raise TypeError("A CUDA device index cannot be bool")
            device = torch.device("cuda", item) if type(item) is int else torch.device(item)
            if device.type != "cuda":
                raise ValueError("cuda_devices must contain only CUDA devices")
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            if device in devices:
                raise ValueError("cuda_devices must not repeat a CUDA device")
            devices.append(device)
        self._generators = dict(sorted(streams.items()))
        self._devices = tuple(devices)
        self._include_python = include_python
        self._descriptor = StateDescriptor("rng", 1, {
            "torch_cpu": True, "python": include_python,
            "cuda_streams": [str(index) for index in range(len(devices))],
            "generators": {name: generator.device.type for name, generator in self._generators.items()},
        }, {
            "cuda_devices": [str(device) for device in devices],
            "generator_devices": {name: str(generator.device) for name, generator in self._generators.items()},
        })

    def _validate_default_aliases(self) -> None:
        import torch

        defaults = torch.cuda.default_generators
        selected = {id(defaults[device.index]) for device in self._devices if device.index < len(defaults)}
        if any(id(generator) in selected for generator in self._generators.values()):
            raise ValueError("Named RNG streams must be distinct from selected default CUDA streams")

    def descriptor(self) -> StateDescriptor:
        return self._descriptor

    def state_dict(self) -> dict[str, Any]:
        import torch

        snapshot = clone_state({
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": {str(index): torch.cuda.get_rng_state(device)
                           for index, device in enumerate(self._devices)},
            "generators": {name: generator.get_state() for name, generator in self._generators.items()},
            "python": random.getstate() if self._include_python else None,
        })
        self._validate_default_aliases()
        return snapshot

    def estimate_snapshot_bytes(self) -> int:
        # Backend RNG formats can vary. Their small byte states are safe to
        # inspect without advancing any stream or staging model tensors.
        return state_tensor_bytes(self.state_dict())

    def validate_state_dict(self, state: Any) -> None:
        validate_state_tree(state)
        if type(state) is not dict or set(state) != {"torch_cpu", "torch_cuda", "generators", "python"}:
            raise ValueError("Checkpoint RNG fields differ from the declared streams")
        cuda, named = state["torch_cuda"], state["generators"]
        if type(cuda) is not dict or set(cuda) != {str(index) for index in range(len(self._devices))}:
            raise ValueError("Checkpoint CUDA RNG streams differ")
        if type(named) is not dict or named.keys() != self._generators.keys():
            raise ValueError("Checkpoint named RNG streams differ")
        _generator_state(state["torch_cpu"], "cpu", "torch_cpu")
        for index, device in enumerate(self._devices):
            _generator_state(cuda[str(index)], device, f"torch_cuda.{index}")
        for name, generator in self._generators.items():
            _generator_state(named[name], generator.device, f"generators.{name}")
        self._validate_default_aliases()
        if self._include_python:
            random.Random().setstate(state["python"])
        elif state["python"] is not None:
            raise ValueError("Checkpoint unexpectedly contains Python RNG state")

    def load_state_dict(self, state: Any) -> None:
        import torch

        self.validate_state_dict(state)
        # All stream formats have been checked before the first live write.
        for name, generator in self._generators.items():
            generator.set_state(state["generators"][name])
        torch.set_rng_state(state["torch_cpu"])
        for index, device in enumerate(self._devices):
            torch.cuda.set_rng_state(state["torch_cuda"][str(index)], device)
        if self._include_python:
            random.setstate(state["python"])


__all__ = ("MappingState", "StatefulState", "RNGState")
