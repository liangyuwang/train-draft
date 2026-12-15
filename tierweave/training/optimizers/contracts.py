"""Immutable optimizer computation contracts, independent of tensor runtimes.

An optimizer is a sequence of elementwise, reduction and matrix phases. A
CPU-offload boundary is an explicit state-free continuation, not an inference
from a phase kind, algorithm name or state field. Ownership stays whole-parameter.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Any, Callable, Mapping


DEFAULT_MUON_ORTHOGONAL_DTYPE = "float32"


_DTYPES = frozenset({"float32", "bfloat16"})
_KINDS = frozenset({"elementwise", "reduction", "matrix"})


def _text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be nonempty text without surrounding whitespace")


@dataclass(frozen=True)
class OptimizerBenchmark:
    """Local tensor comparison owned by a numerical operation.

    Only trusted Python code supplies the input factory. The experiment
    document contains the scalar defaults and implementation names.
    """

    name: str
    workload: str
    operation: str
    defaults: Mapping[str, str | int | bool]
    candidates: tuple[str, ...]
    inputs: Callable[..., Mapping[str, Any]]
    reference: str = "functional"

    def __post_init__(self) -> None:
        for name in (self.name, self.workload, self.operation, self.reference):
            _text(name, "Optimizer benchmark identifier")
        if not callable(self.inputs) or not isinstance(self.defaults, Mapping):
            raise TypeError("Expected an input factory and a defaults mapping")
        if not isinstance(self.candidates, tuple) or not self.candidates:
            raise ValueError("Expected a nonempty tuple of candidate names")
        for key in self.candidates:
            _text(key, "Optimizer benchmark candidate")
        if self.reference in self.candidates or len(set(self.candidates)) != len(self.candidates):
            raise ValueError("Candidates must be distinct and exclude the reference")
        for key, value in self.defaults.items():
            _text(key, "Optimizer benchmark parameter")
            if type(value) not in (str, int, bool):
                raise TypeError(f"Expected a string, integer or boolean for {key}")
        object.__setattr__(self, "defaults", MappingProxyType(dict(self.defaults)))

    def __reduce__(self):
        return type(self), (self.name, self.workload, self.operation, dict(self.defaults),
                            self.candidates, self.inputs, self.reference)


@dataclass(frozen=True)
class OptimizerStateSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str = "float32"

    def __post_init__(self) -> None:
        _text(self.name, "Optimizer state name")
        shape = tuple(self.shape)
        if any(type(size) is not int or size < 0 for size in shape):
            raise ValueError("Optimizer state shape must contain nonnegative dimensions")
        if self.dtype != "float32":
            raise ValueError("Optimizer state storage currently requires float32")
        object.__setattr__(self, "shape", shape)


@dataclass(frozen=True)
class OptimizerPhaseSpec:
    name: str
    kind: str
    input_dtype: str = "float32"
    output_dtype: str = "float32"
    supported_devices: tuple[str, ...] = ("cpu", "cuda")
    reads_state: bool = False
    writes_state: bool = False

    def __post_init__(self) -> None:
        _text(self.name, "Optimizer phase name")
        if self.kind not in _KINDS:
            raise ValueError("Optimizer phase kind must be elementwise, reduction or matrix")
        if self.input_dtype not in _DTYPES or self.output_dtype not in _DTYPES:
            raise ValueError("Optimizer phase dtype must be float32 or bfloat16")
        devices = tuple(self.supported_devices)
        if not devices or len(devices) != len(set(devices)):
            raise ValueError("Optimizer phase devices must be nonempty and unique")
        for device in devices:
            _text(device, "Optimizer device type")
        for flag in (self.reads_state, self.writes_state):
            if not isinstance(flag, bool):
                raise TypeError("Optimizer phase state access must use booleans")
        object.__setattr__(self, "supported_devices", devices)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "input_dtype": self.input_dtype,
                "output_dtype": self.output_dtype, "supported_devices": self.supported_devices,
                "reads_state": self.reads_state, "writes_state": self.writes_state}


@dataclass(frozen=True)
class OptimizerPlan:
    algorithm: str
    recipe: str
    states: tuple[OptimizerStateSpec, ...]
    phases: tuple[OptimizerPhaseSpec, ...]
    cpu_offload_boundary: int | None = None
    workspace_bytes: int | None = None
    parameter_shape: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        _text(self.algorithm, "Optimizer algorithm")
        _text(self.recipe, "Optimizer recipe")
        if any(character.isspace() for character in self.recipe) or re.search(r"[.@/:-]v?[0-9][A-Za-z0-9_.+-]*$", self.recipe) is None:
            raise ValueError("Optimizer recipe must be a versioned identifier")
        states, phases = tuple(self.states), tuple(self.phases)
        if any(not isinstance(item, OptimizerStateSpec) for item in states):
            raise TypeError("Optimizer states must contain OptimizerStateSpec values")
        if not phases or any(not isinstance(item, OptimizerPhaseSpec) for item in phases):
            raise ValueError("Optimizer phases must contain nonempty OptimizerPhaseSpec values")
        if len({item.name for item in states}) != len(states) or len({item.name for item in phases}) != len(phases):
            raise ValueError("Optimizer state and phase names must be unique")
        shape = self.parameter_shape
        if shape is not None:
            shape = tuple(shape)
            if any(type(size) is not int or size < 0 for size in shape):
                raise ValueError("Optimizer parameter shape must contain nonnegative dimensions")
        if phases[0].input_dtype != "float32" or phases[-1].output_dtype != "float32":
            raise ValueError("Optimizer plans consume FP32 gradients and return FP32 directions")
        if any(left.output_dtype != right.input_dtype for left, right in zip(phases, phases[1:])):
            raise ValueError("Adjacent optimizer phases must agree on their payload dtype")
        boundary = self.cpu_offload_boundary
        if boundary is not None:
            if type(boundary) is not int or not 0 <= boundary < len(phases):
                raise ValueError("CPU offload boundary must precede a nonempty continuation")
            if any(phase.reads_state or phase.writes_state for phase in phases[boundary:]):
                raise ValueError("CPU offload continuation must be state-free")
        if self.workspace_bytes is not None and (type(self.workspace_bytes) is not int or self.workspace_bytes < 0):
            raise ValueError("Optimizer workspace must be nonnegative bytes or explicitly unknown")
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "phases", phases)
        object.__setattr__(self, "parameter_shape", shape)
        object.__setattr__(self, "_state_names", tuple(state.name for state in states))
        object.__setattr__(self, "state_name_set", frozenset(state.name for state in states))
        object.__setattr__(self, "_state_specs_by_name", {state.name: state for state in states})
        object.__setattr__(self, "_signature", (self.algorithm, self.recipe,
            tuple((state.name, state.shape, state.dtype) for state in states),
            tuple((phase.name, phase.kind, phase.input_dtype, phase.output_dtype,
                   phase.supported_devices, phase.reads_state, phase.writes_state) for phase in phases),
            boundary, self.workspace_bytes, shape))

    @property
    def state_names(self) -> tuple[str, ...]:
        return self._state_names

    def state_spec(self, name: str) -> OptimizerStateSpec:
        """Look up one field's geometry without rebuilding the state schema."""
        return self._state_specs_by_name[name]

    @property
    def has_cpu_transform(self) -> bool:
        return self.cpu_offload_boundary is not None

    @property
    def transform_input_dtype(self) -> str | None:
        return (None if self.cpu_offload_boundary is None
                else self.phases[self.cpu_offload_boundary].input_dtype)

    @property
    def transform_output_dtype(self) -> str | None:
        return self.phases[-1].output_dtype if self.has_cpu_transform else None

    @property
    def signature(self) -> tuple[Any, ...]:
        return self._signature

    def validate_execution(self, device_type: str, *, cpu_offload: bool = False) -> None:
        if not isinstance(cpu_offload, bool):
            raise TypeError("cpu_offload must be a bool")
        for index, phase in enumerate(self.phases):
            device = device_type
            if cpu_offload and (self.cpu_offload_boundary is None or index < self.cpu_offload_boundary):
                device = "cpu"
            if device not in phase.supported_devices:
                raise ValueError(f"Optimizer phase {phase.name!r} does not support {device!r} execution")


__all__ = ('OptimizerBenchmark', 'OptimizerStateSpec', 'OptimizerPhaseSpec', 'OptimizerPlan')
