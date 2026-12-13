"""Training precision choices, phase profiles and resolved parameter records."""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from ...core.precision import AdapterPhasePrecision, _PrecisionMetadata, _WEIGHT_DTYPES, _choice, _text, _versioned
from ..optimizers.contracts import DEFAULT_MUON_ORTHOGONAL_DTYPE, OptimizerPhaseSpec


DEFAULT_GRAD_STORAGE_DTYPE = "float32"
MASTER_WEIGHT_DTYPE = "float32"
OPTIMIZER_STATE_DTYPE = "float32"
GRADIENT_ADD_DTYPE = "float32"
OPTIMIZER_ELEMENTWISE_DTYPE = "float32"
GLOBAL_NORM_DTYPE = "float32"
_ACCUMULATION_DTYPES = frozenset({"bfloat16", "float32"})


class _GradientReductionPlacement:
    """The local accumulator and the DP reduction can live on different devices."""

    gradient_residency: str
    gradient_reduction_device: str | None

    @property
    def effective_gradient_reduction_device(self) -> str:
        return self.gradient_reduction_device or self.gradient_residency

    @property
    def host_gradient_reduction(self) -> bool:
        return self.gradient_residency == "device" and self.gradient_reduction_device == "cpu"


def cpu_optimizer_inputs(placement: _GradientReductionPlacement) -> bool:
    """Check where the reduced gradient, master and state enter ordinary optimizer phases."""
    return (getattr(placement, "effective_gradient_reduction_device", placement.gradient_residency) == "cpu"
            and getattr(placement, "master_weight_residency", "cpu") == "cpu"
            and getattr(placement, "optimizer_state_residency", "cpu") == "cpu")


def validate_gradient_reduction_device(
    device: str | None, gradient_residency: str, master_residency: str, state_residency: str,
) -> None:
    if device not in (None, "cpu", "device"):
        raise ValueError("gradient_reduction_device must be None, 'cpu' or 'device'")
    if gradient_residency == "cpu" and device == "device":
        raise ValueError("CPU gradient accumulation requires CPU gradient reduction")
    if gradient_residency == "device" and device == "cpu" and (master_residency, state_residency) != ("cpu", "cpu"):
        raise ValueError("CPU reduction of device gradients requires CPU master weights and optimizer state")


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
class ParameterPrecision(_PrecisionMetadata, _GradientReductionPlacement):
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
    gradient_reduction_device: str | None = None

    def __post_init__(self) -> None:
        _text(self.key, "parameter key")
        _choice(self.weight_dtype, _WEIGHT_DTYPES, "weight_dtype")
        _choice(self.grad_storage_dtype, _ACCUMULATION_DTYPES, "grad_storage_dtype")
        _choice(self.weight_residency, frozenset({"resident", "streamed"}), "weight_residency")
        for name in ("gradient_residency", "master_weight_residency", "optimizer_state_residency"):
            _choice(getattr(self, name), frozenset({"cpu", "device"}), name)
        validate_gradient_reduction_device(self.gradient_reduction_device, self.gradient_residency,
                                           self.master_weight_residency, self.optimizer_state_residency)
        object.__setattr__(self, "gradient_reduction_device", self.effective_gradient_reduction_device)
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
            "gradient_reduction_device": self.effective_gradient_reduction_device,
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


__all__ = ('DEFAULT_GRAD_STORAGE_DTYPE', 'DEFAULT_MUON_ORTHOGONAL_DTYPE', 'MASTER_WEIGHT_DTYPE', 'OPTIMIZER_STATE_DTYPE', 'GRADIENT_ADD_DTYPE', 'OPTIMIZER_ELEMENTWISE_DTYPE', 'GLOBAL_NORM_DTYPE', 'PrecisionPolicy', 'ParameterPrecision', 'AdapterPrecisionProfile', 'ResolvedBlockPrecision')
