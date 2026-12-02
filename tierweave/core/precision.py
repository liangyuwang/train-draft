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

from .optimizer import OptimizerPhaseSpec


DEFAULT_WEIGHT_DTYPE = "bfloat16"
DEFAULT_GRAD_STORAGE_DTYPE = "float32"
DEFAULT_MUON_ORTHOGONAL_DTYPE = "float32"
MASTER_WEIGHT_DTYPE = "float32"
OPTIMIZER_STATE_DTYPE = "float32"
GRADIENT_ADD_DTYPE = "float32"
OPTIMIZER_ELEMENTWISE_DTYPE = "float32"
GLOBAL_NORM_DTYPE = "float32"

_WEIGHT_DTYPES = frozenset({"float16", "bfloat16", "float32"})
_ACCUMULATION_DTYPES = frozenset({"bfloat16", "float32"})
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
class PrecisionPolicy(_PrecisionMetadata):
    """Block-level overrides; None inherits the parameter's existing metadata."""

    weight_dtype: str | None = None
    grad_storage_dtype: str | None = None
    muon_orthogonal_dtype: str | None = None

    def __post_init__(self) -> None:
        for name, choices in (("weight_dtype", _WEIGHT_DTYPES),
                              ("grad_storage_dtype", _ACCUMULATION_DTYPES),
                              ("muon_orthogonal_dtype", _ACCUMULATION_DTYPES)):
            value = getattr(self, name)
            if value is not None:
                _choice(value, choices, name)

    def to_dict(self) -> dict[str, Any]:
        return {"weight_dtype": self.weight_dtype, "grad_storage_dtype": self.grad_storage_dtype,
                "muon_orthogonal_dtype": self.muon_orthogonal_dtype}


@dataclass(frozen=True)
class ParameterPrecision(_PrecisionMetadata):
    """Effective precision and placement of one complete local optimization unit.

    Master weights, optimizer states and local gradient adds are FP32.
    The registered algorithm declares phase tensor dtypes independently of
    placement. Global norm precision is a framework-wide constant.
    """

    key: str
    weight_dtype: str
    grad_storage_dtype: str
    weight_residency: str
    gradient_residency: str
    master_weight_residency: str
    optimizer_state_residency: str
    optimizer_kind: str
    muon_orthogonal_dtype: str | None = None
    optimizer_recipe: str | None = None
    optimizer_phases: tuple[OptimizerPhaseSpec, ...] = ()
    optimizer_cpu_offload_boundary: int | None = None

    def __post_init__(self) -> None:
        _text(self.key, "parameter key")
        _choice(self.weight_dtype, _WEIGHT_DTYPES, "weight_dtype")
        _choice(self.grad_storage_dtype, _ACCUMULATION_DTYPES, "grad_storage_dtype")
        _choice(self.weight_residency, frozenset({"resident", "streamed"}), "weight_residency")
        for name in ("gradient_residency", "master_weight_residency", "optimizer_state_residency"):
            _choice(getattr(self, name), frozenset({"cpu", "device"}), name)
        _text(self.optimizer_kind, "optimizer_kind")
        if self.gradient_residency == "cpu" and self.grad_storage_dtype != "float32":
            raise ValueError("CPU gradients require float32 storage")
        if self.master_weight_residency == "device" and self.weight_residency != "resident":
            raise ValueError("Device master weights require resident compute weights")
        phases = tuple(self.optimizer_phases)
        if any(not isinstance(phase, OptimizerPhaseSpec) for phase in phases):
            raise TypeError("optimizer_phases must contain OptimizerPhaseSpec values")
        if phases:
            _versioned(self.optimizer_recipe, "optimizer_recipe")
            if len({phase.name for phase in phases}) != len(phases):
                raise ValueError("Optimizer phase names must be unique")
            boundary = self.optimizer_cpu_offload_boundary
            if boundary is not None and (type(boundary) is not int or not 0 <= boundary < len(phases)):
                raise ValueError("Optimizer offload boundary must identify an existing phase")
            if self.muon_orthogonal_dtype is not None:
                _choice(self.muon_orthogonal_dtype, _ACCUMULATION_DTYPES, "muon_orthogonal_dtype")
        else:
            # Compatibility for hand-authored records predating phase metadata.
            # New/custom algorithms must supply their complete declarations.
            if self.optimizer_recipe is not None or self.optimizer_cpu_offload_boundary is not None:
                raise ValueError("Optimizer recipe and offload boundary require phase declarations")
            if self.optimizer_kind == "muon":
                _choice(self.muon_orthogonal_dtype, _ACCUMULATION_DTYPES, "muon_orthogonal_dtype")
            elif self.optimizer_kind != "adamw" or self.muon_orthogonal_dtype is not None:
                raise ValueError("Custom optimizers require phases; legacy AdamW has no Muon precision")
        object.__setattr__(self, "optimizer_phases", phases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key, "weight_dtype": self.weight_dtype,
            "grad_storage_dtype": self.grad_storage_dtype, "weight_residency": self.weight_residency,
            "gradient_residency": self.gradient_residency,
            "master_weight_residency": self.master_weight_residency,
            "optimizer_state_residency": self.optimizer_state_residency,
            "optimizer_kind": self.optimizer_kind, "muon_orthogonal_dtype": self.muon_orthogonal_dtype,
            "optimizer_recipe": self.optimizer_recipe,
            "optimizer_phases": [{"name": phase.name, "kind": phase.kind,
                "input_dtype": phase.input_dtype, "output_dtype": phase.output_dtype,
                "supported_devices": list(phase.supported_devices),
                "reads_state": phase.reads_state, "writes_state": phase.writes_state}
                for phase in self.optimizer_phases],
            "optimizer_cpu_offload_boundary": self.optimizer_cpu_offload_boundary,
            "master_weight_dtype": MASTER_WEIGHT_DTYPE, "optimizer_state_dtype": OPTIMIZER_STATE_DTYPE,
            "gradient_add_dtype": GRADIENT_ADD_DTYPE,
            "optimizer_elementwise_dtype": OPTIMIZER_ELEMENTWISE_DTYPE,
        }


@dataclass(frozen=True)
class AdapterComputePrecision(_PrecisionMetadata):
    """One role's versioned internal recipe and externally visible dtype facts.

    Reserved semantic ports are input ``weight``, input/output ``activation``,
    and backward outputs ``weight_gradient`` and ``input_gradient``. Additional
    named ports and guarantees are allowed. Unknown/backend-defined guarantees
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


@dataclass(frozen=True)
class AdapterPrecisionProfile(_PrecisionMetadata):
    """One common global profile; each rank selects its declared role locally.

    The whole profile is agreed, not equality of each rank's local compute
    fields. Forward and backward declarations may differ. Recomputed backward
    signatures additionally include forward precision. Runtime scale values are
    excluded; recipe/schema versions and static guarantees enter the identity.
    """

    phases: Mapping[str, AdapterPhasePrecision]
    rank_roles: Mapping[int, str] = field(default_factory=dict)
    schema_version: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.schema_version, bool) or not isinstance(self.schema_version, int) or self.schema_version != 1:
            raise ValueError("Only adapter precision schema_version=1 is supported")
        if not isinstance(self.phases, Mapping) or not self.phases:
            raise ValueError("Adapter phases must be a nonempty mapping")
        phases = {}
        for phase, description in self.phases.items():
            _choice(phase, frozenset({"forward", "backward"}), "adapter phase")
            if not isinstance(description, AdapterPhasePrecision):
                raise TypeError("Adapter phases must contain AdapterPhasePrecision values")
            phases[phase] = description
        object.__setattr__(self, "phases", MappingProxyType(dict(sorted(phases.items()))))
        if not isinstance(self.rank_roles, Mapping):
            raise TypeError("rank_roles must be a mapping")
        roles = {}
        known_roles = {role for phase in phases.values() for role in phase.roles}
        for rank, role in self.rank_roles.items():
            if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
                raise ValueError("rank_roles keys must be nonnegative integer ranks")
            _text(role, "rank role")
            if role not in known_roles:
                raise ValueError(f"Rank {rank} refers to an undeclared role {role!r}")
            roles[rank] = role
        object.__setattr__(self, "rank_roles", MappingProxyType(dict(sorted(roles.items()))))

    def phase_signature(self, phase: str, *, replay: bool = False) -> tuple[Any, ...] | None:
        _choice(phase, frozenset({"forward", "backward"}), "adapter phase")
        if not isinstance(replay, bool) or (replay and phase != "backward"):
            raise ValueError("replay is a bool and applies only to backward")
        description = self.phases.get(phase)
        replay_description = self.phases.get("forward") if replay else None
        if description is None and replay_description is None:
            return None
        return (self.schema_version, phase, tuple(self.rank_roles.items()),
                None if description is None else description.signature,
                None if replay_description is None else replay_description.signature)

    def validate_participants(self, ranks: Sequence[int], *, phase: str, replay: bool = False) -> None:
        """Check role coverage for this phase's actual communication group.

        Extra bindings may describe another phase's participants. A profile
        shared by a communicating group must explicitly bind each participant;
        no rank is silently assigned the first available role.
        """
        self.phase_signature(phase, replay=replay)
        ranks = tuple(ranks)
        if not ranks or any(isinstance(rank, bool) or not isinstance(rank, int) or rank < 0 for rank in ranks):
            raise ValueError("Participants must be nonempty nonnegative integer ranks")
        if len(set(ranks)) != len(ranks):
            raise ValueError("Participants must be unique")
        selected = (phase, "forward") if replay else (phase,)
        for name in selected:
            description = self.phases.get(name)
            if description is None:
                continue
            for rank in ranks:
                role = self.rank_roles.get(rank)
                if role is None or role not in description.roles:
                    raise ValueError(f"Adapter precision {name} has no valid role for participant {rank}")

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version,
                "phases": {phase: description.to_dict() for phase, description in self.phases.items()},
                "rank_roles": {str(rank): role for rank, role in self.rank_roles.items()}}


@dataclass(frozen=True)
class ResolvedBlockPrecision(_PrecisionMetadata):
    """Effective local parameter records and an optional global adapter profile."""

    parameters: tuple[ParameterPrecision, ...]
    adapter: AdapterPrecisionProfile | None = None

    def __post_init__(self) -> None:
        if isinstance(self.parameters, (str, bytes)) or not isinstance(self.parameters, Sequence):
            raise TypeError("Block precision parameters must be a sequence")
        parameters = tuple(self.parameters)
        if any(not isinstance(item, ParameterPrecision) for item in parameters):
            raise TypeError("Block precision parameters must contain ParameterPrecision values")
        if len({item.key for item in parameters}) != len(parameters):
            raise ValueError("Block precision parameter keys must be unique")
        object.__setattr__(self, "parameters", tuple(sorted(parameters, key=lambda item: item.key)))
        if self.adapter is not None and not isinstance(self.adapter, AdapterPrecisionProfile):
            raise TypeError("adapter must be an AdapterPrecisionProfile or None")

    def to_dict(self) -> dict[str, Any]:
        return {"parameters": [item.to_dict() for item in self.parameters],
                "adapter": None if self.adapter is None else self.adapter.to_dict(),
                "global_norm_dtype": GLOBAL_NORM_DTYPE}
