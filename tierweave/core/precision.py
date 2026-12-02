"""Immutable precision choices and declarations; no tensor or kernel execution.

Framework storage choices are independent of an adapter's internal computation
and communication recipes. Declarations describe guarantees, not measurements
or proof that a native implementation honors them. Dynamic scale values belong
to runtime payloads, never these plan identities.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from ._compat import resolve as _resolve

DEFAULT_WEIGHT_DTYPE = "bfloat16"

_WEIGHT_DTYPES = frozenset({"float16", "bfloat16", "float32"})
_PORT_DTYPES = _WEIGHT_DTYPES | frozenset({
    "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz",
    "int8", "uint8", "int16", "int32", "int64", "bool",
})
_GUARANTEES = _PORT_DTYPES | frozenset({"float4_e2m1", "tf32", "mixed", "unknown", "backend_defined"})


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be nonempty text without surrounding whitespace")
    return value


def _choice(value: Any, choices: frozenset[str], name: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(sorted(choices))}")
    return value


def _versioned(value: Any, name: str) -> str:
    _text(value, name)
    if any(character.isspace() for character in value) or re.search(
            r"[.@/:-]v?[0-9][A-Za-z0-9_.+-]*$", value) is None:
        raise ValueError(f"{name} must be a versioned identifier, for example app.recipe.v1 or app.recipe@1")
    return value


def _dtype_map(value: Any, name: str, choices: frozenset[str]) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    result = {_text(key, f"{name} key"): _choice(dtype, choices, f"{name}[{key!r}]")
              for key, dtype in value.items()}
    return MappingProxyType(dict(sorted(result.items())))


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple((key, _freeze(item)) for key, item in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


class _PrecisionMetadata:
    @property
    def signature(self) -> tuple[Any, ...]:
        """Deterministic immutable values suitable for a plan/cache identity."""
        return _freeze(self.to_dict())


@dataclass(frozen=True)
class AdapterComputePrecision(_PrecisionMetadata):
    """One role's versioned internal recipe and externally visible dtype facts.

    Callers define semantic input/output ports such as ``weight`` or
    ``activation``. Named ports and guarantees are independent of execution
    phases and workload policies. Unknown/backend-defined guarantees
    do not imply FP32. A recipe defines mixed algorithms, rounding locations and
    dynamic scale selection; these maps are summaries, not a per-operation IR.
    """

    recipe: str
    inputs: Mapping[str, str] = field(default_factory=dict)
    outputs: Mapping[str, str] = field(default_factory=dict)
    guarantees: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _versioned(self.recipe, "compute recipe")
        for name in ("inputs", "outputs", "guarantees"):
            choices = _GUARANTEES if name == "guarantees" else _PORT_DTYPES
            object.__setattr__(self, name, _dtype_map(getattr(self, name), name, choices))

    def to_dict(self) -> dict[str, Any]:
        return {"recipe": self.recipe, "inputs": dict(self.inputs), "outputs": dict(self.outputs),
                "guarantees": dict(self.guarantees)}


@dataclass(frozen=True)
class AdapterCommunicationPrecision(_PrecisionMetadata):
    """A semantic payload channel inside a whole-phase communication protocol.

    The codec defines packing/decoding; scale_schema defines scale granularity,
    layout and interpretation, not dynamic scale values. Encoded SUM requires
    an explicit decode_sum or custom protocol. ``backend_defined`` reduction
    arithmetic is a lack of a precision guarantee, never an alias for FP32.
    """

    name: str
    wire_dtype: str
    codec: str = "identity.v1"
    scale_dtype: str | None = None
    scale_schema: str | None = None
    reduction: str = "none"
    reduction_dtype: str = "backend_defined"

    def __post_init__(self) -> None:
        _text(self.name, "communication payload name")
        _choice(self.wire_dtype, _PORT_DTYPES, "wire_dtype")
        _versioned(self.codec, "codec")
        if (self.scale_dtype is None) != (self.scale_schema is None):
            raise ValueError("scale_dtype and scale_schema must both be provided or both be None")
        if self.scale_dtype is not None:
            _choice(self.scale_dtype, _WEIGHT_DTYPES, "scale_dtype")
            _versioned(self.scale_schema, "scale_schema")
        _choice(self.reduction, frozenset({"none", "sum", "max", "decode_sum", "custom"}), "reduction")
        _choice(self.reduction_dtype, _PORT_DTYPES | frozenset({"unknown", "backend_defined"}),
                "reduction_dtype")
        if self.reduction == "sum" and (self.codec != "identity.v1" or self.scale_schema is not None):
            raise ValueError("Encoded/scaled SUM requires an explicit decode_sum or custom protocol")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "wire_dtype": self.wire_dtype, "codec": self.codec,
                "scale_dtype": self.scale_dtype, "scale_schema": self.scale_schema,
                "reduction": self.reduction, "reduction_dtype": self.reduction_dtype}


@dataclass(frozen=True)
class AdapterPhasePrecision(_PrecisionMetadata):
    """Common role descriptions and payload channels for one complete phase."""

    roles: Mapping[str, AdapterComputePrecision]
    communication: tuple[AdapterCommunicationPrecision, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.roles, Mapping) or not self.roles:
            raise ValueError("Phase roles must be a nonempty mapping")
        roles = {}
        for role, compute in self.roles.items():
            _text(role, "role")
            if not isinstance(compute, AdapterComputePrecision):
                raise TypeError("Phase role values must be AdapterComputePrecision")
            roles[role] = compute
        object.__setattr__(self, "roles", MappingProxyType(dict(sorted(roles.items()))))
        if isinstance(self.communication, (str, bytes)) or not isinstance(self.communication, Sequence):
            raise TypeError("Phase communication must be a sequence")
        communication = tuple(self.communication)
        if any(not isinstance(item, AdapterCommunicationPrecision) for item in communication):
            raise TypeError("Phase communication values must be AdapterCommunicationPrecision")
        if len({item.name for item in communication}) != len(communication):
            raise ValueError("Phase communication payload names must be unique")
        object.__setattr__(self, "communication", tuple(sorted(communication, key=lambda item: item.name)))

    def to_dict(self) -> dict[str, Any]:
        return {"roles": {role: compute.to_dict() for role, compute in self.roles.items()},
                "communication": [item.to_dict() for item in self.communication]}


__compat_exports__ = {
    'DEFAULT_GRAD_STORAGE_DTYPE': ('tierweave.training.precision_contracts', 'DEFAULT_GRAD_STORAGE_DTYPE'),
    'DEFAULT_MUON_ORTHOGONAL_DTYPE': ('tierweave.training.precision_contracts', 'DEFAULT_MUON_ORTHOGONAL_DTYPE'),
    'MASTER_WEIGHT_DTYPE': ('tierweave.training.precision_contracts', 'MASTER_WEIGHT_DTYPE'),
    'OPTIMIZER_STATE_DTYPE': ('tierweave.training.precision_contracts', 'OPTIMIZER_STATE_DTYPE'),
    'GRADIENT_ADD_DTYPE': ('tierweave.training.precision_contracts', 'GRADIENT_ADD_DTYPE'),
    'OPTIMIZER_ELEMENTWISE_DTYPE': ('tierweave.training.precision_contracts', 'OPTIMIZER_ELEMENTWISE_DTYPE'),
    'GLOBAL_NORM_DTYPE': ('tierweave.training.precision_contracts', 'GLOBAL_NORM_DTYPE'),
    'PrecisionPolicy': ('tierweave.training.precision_contracts', 'PrecisionPolicy'),
    'ParameterPrecision': ('tierweave.training.precision_contracts', 'ParameterPrecision'),
    'AdapterPrecisionProfile': ('tierweave.training.precision_contracts', 'AdapterPrecisionProfile'),
    'ResolvedBlockPrecision': ('tierweave.training.precision_contracts', 'ResolvedBlockPrecision'),
}

__all__ = (
    'DEFAULT_WEIGHT_DTYPE',
    'AdapterComputePrecision',
    'AdapterCommunicationPrecision',
    'AdapterPhasePrecision',
    'DEFAULT_GRAD_STORAGE_DTYPE',
    'DEFAULT_MUON_ORTHOGONAL_DTYPE',
    'MASTER_WEIGHT_DTYPE',
    'OPTIMIZER_STATE_DTYPE',
    'GRADIENT_ADD_DTYPE',
    'OPTIMIZER_ELEMENTWISE_DTYPE',
    'GLOBAL_NORM_DTYPE',
    'PrecisionPolicy',
    'ParameterPrecision',
    'AdapterPrecisionProfile',
    'ResolvedBlockPrecision',
)


def __getattr__(name: str):
    return _resolve(name, __compat_exports__)
