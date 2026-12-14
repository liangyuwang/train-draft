"""Resolve block precision once, before layout planning and tensor allocation.

The policy is input; ParameterSpec/ParameterLayoutSpec and immutable invocation
records are its resolved output. There is no mutable runtime precision override.
Adapter declarations must be acknowledged by the actual adapter implementation.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Mapping, Sequence
import warnings

from ...configuration import ConfigRegistry, ConstraintSpec, EffectSpec, OptionSpec, ValidationIssue
from ..adapters.contracts import Invocation
from ..state.layout import ParameterLayoutSpec
from .contracts import AdapterPrecisionProfile, ParameterPrecision, PrecisionPolicy, ResolvedBlockPrecision, DEFAULT_GRAD_STORAGE_DTYPE
from ...runtime.weights import Residency
from .offload import OffloadPolicy
from ..state.store import ParameterSpec
from ..optimizers import get_optimizer


@dataclass(frozen=True, kw_only=True)
class BlockConfig:
    """Initialization choices for one block; omitted fields inherit metadata.

    A component list is a complete offload selection. Precision fields inherit
    the default BlockConfig, then the existing parameter metadata. Adapter
    profiles describe an implementation; they do not select or cast its kernels.
    """

    offload: OffloadPolicy | Sequence[str] | None = None
    precision: PrecisionPolicy = field(default_factory=PrecisionPolicy)
    adapter: AdapterPrecisionProfile | None = None

    def __post_init__(self) -> None:
        if self.offload is not None and not isinstance(self.offload, OffloadPolicy):
            object.__setattr__(self, "offload", OffloadPolicy.from_components(self.offload))
        if not isinstance(self.precision, PrecisionPolicy):
            raise TypeError("precision must be a PrecisionPolicy")
        if self.adapter is not None and not isinstance(self.adapter, AdapterPrecisionProfile):
            raise TypeError("adapter must be an AdapterPrecisionProfile or None")


@dataclass(frozen=True)
class AppliedBlockConfig:
    """One coherent result for the layout planner, numerical store and blocks."""

    parameters: tuple[ParameterLayoutSpec, ...]
    parameter_specs: Mapping[str, ParameterSpec]
    precisions: Mapping[str, ResolvedBlockPrecision]

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters", tuple(self.parameters))
        object.__setattr__(self, "parameter_specs", MappingProxyType(dict(self.parameter_specs)))
        object.__setattr__(self, "precisions", MappingProxyType(dict(self.precisions)))

    def bind_invocations(self, invocations: Sequence[Invocation], *, rank: int = 0) -> tuple[Invocation, ...]:
        """Attach resolved records by invocation id and check adapter agreement."""
        calls = []
        for call in invocations:
            if call.id not in self.precisions:
                raise ValueError(f"Invocation {call.id!r} has no resolved block configuration")
            record = self.precisions[call.id]
            if record.adapter is None:
                record = replace(record, adapter=getattr(call.block, "precision_profile", None))
            if call.precision is not None and call.precision != record:
                raise ValueError(f"Invocation {call.id!r} has conflicting precision metadata")
            calls.append(replace(call, precision=record))
        return resolve_invocation_precision(calls, self.parameter_specs, rank=rank)


def resolve_parameter_precision(spec: ParameterSpec) -> ParameterPrecision:
    """Describe actual store metadata, including fixed framework arithmetic."""
    optimizer = spec.optimizer
    algorithm = get_optimizer(optimizer)
    residency = spec.residency.value if isinstance(spec.residency, Residency) else spec.residency
    return ParameterPrecision(
        key=spec.key, weight_dtype=spec.dtype,
        grad_storage_dtype=getattr(spec, "grad_storage_dtype", DEFAULT_GRAD_STORAGE_DTYPE),
        weight_residency=residency, gradient_residency=spec.gradient_residency,
        gradient_reduction_device=getattr(spec, "gradient_reduction_device", None),
        master_weight_residency=getattr(spec, "master_weight_residency", "cpu"),
        optimizer_state_residency=getattr(spec, "optimizer_state_residency", "cpu"),
        optimizer_kind=optimizer.kind,
        muon_orthogonal_dtype=algorithm.legacy_precision(optimizer),
        optimizer_recipe=algorithm.recipe, optimizer_phases=algorithm.phases(optimizer),
        optimizer_cpu_offload_boundary=algorithm.cpu_offload_boundary(optimizer),
    )


def _validate_ports(profile: AdapterPrecisionProfile, parameters: tuple[ParameterPrecision, ...], rank: int) -> None:
    keys = {parameter.key for parameter in parameters}
    for phase, description in profile.phases.items():
        role = profile.rank_roles.get(rank)
        if role is None and not profile.rank_roles and len(description.roles) == 1:
            role = next(iter(description.roles))
        if role not in description.roles:
            raise ValueError(f"Adapter precision {phase} has no valid role for rank {rank}")
        compute = description.roles[role]
        for ports, prefix in ((compute.inputs, "weight:"), (compute.outputs, "weight_gradient:")):
            if any(name.startswith(prefix) and name[len(prefix):] not in keys for name in ports):
                raise ValueError(f"Adapter precision {phase} refers to an unknown parameter port")
        for parameter in parameters:
            weight = compute.inputs.get(f"weight:{parameter.key}", compute.inputs.get("weight"))
            if weight is not None and weight != parameter.weight_dtype:
                raise ValueError(f"Adapter precision input weight for {parameter.key!r} disagrees with storage")
            gradient = compute.outputs.get(f"weight_gradient:{parameter.key}",
                                           compute.outputs.get("weight_gradient")) if phase == "backward" else None
            supported = ({parameter.weight_dtype, "float32"} if parameter.gradient_residency == "cpu"
                         else {"float16", "bfloat16", "float32"})
            if gradient is not None and gradient not in supported:
                raise ValueError(f"Adapter precision weight_gradient for {parameter.key!r} is unsupported by its sink")


def resolve_invocation_precision(
    invocations: Sequence[Invocation], parameter_specs: Mapping[str, ParameterSpec], *, rank: int = 0,
    optimizer_shards: Mapping[str, object] | None = None,
) -> tuple[Invocation, ...]:
    """Fill legacy records and reject metadata that contradicts actual storage.

    An explicit profile must equal ``block.precision_profile``. This makes an
    adapter opt in to a declared recipe; metadata cannot configure an arbitrary
    module's internals. Absent declarations remain unknown, never inferred FP32.
    """
    resolved = []
    for call in invocations:
        keys = tuple(call.block.parameter_keys)
        if len(set(keys)) != len(keys) or set(keys) - parameter_specs.keys():
            raise ValueError(f"Invalid parameter keys for invocation {call.id!r}")
        parameters = tuple(resolve_parameter_precision(parameter_specs[key]) for key in keys)
        validate_parameters = getattr(call.block, "validate_parameter_precision", None)
        validate_sharded = getattr(call.block, "validate_optimizer_parameter_precision", None)
        if callable(validate_sharded):
            validate_sharded(parameters, optimizer_shards=optimizer_shards)
        elif callable(validate_parameters):
            validate_parameters(parameters)
        expected = ResolvedBlockPrecision(parameters)
        declared = call.precision
        if declared is not None and declared.parameters != expected.parameters:
            raise ValueError(f"Block {call.id!r} precision does not match actual parameter storage")
        acknowledged = getattr(call.block, "precision_profile", None)
        if acknowledged is not None and not isinstance(acknowledged, AdapterPrecisionProfile):
            raise TypeError("block.precision_profile must be an AdapterPrecisionProfile or None")
        adapter = declared.adapter if declared is not None else acknowledged
        if adapter != acknowledged:
            raise ValueError(f"Block {call.id!r} adapter precision must match block.precision_profile")
        if adapter is not None:
            _validate_ports(adapter, expected.parameters, rank)
        resolved.append(replace(call, precision=ResolvedBlockPrecision(parameters, adapter)))
    return tuple(resolved)


def apply_block_config(
    parameters: Sequence[ParameterLayoutSpec], parameter_specs: Mapping[str, ParameterSpec],
    block_parameters: Mapping[str, Sequence[str]], configs: Mapping[str, BlockConfig],
    *, default: BlockConfig = BlockConfig(),
) -> AppliedBlockConfig:
    """Apply placement and precision together, checking every shared use.

    Call before plan_bucket_layout/ParameterStore.from_plan. All layout/store
    keys must be covered. Different adapter recipes may share a parameter, but
    its effective storage, arithmetic and placement must agree at every use.
    """
    if isinstance(parameters, (str, bytes)) or not isinstance(parameters, Sequence):
        raise TypeError("parameters must be an ordered sequence")
    parameters = tuple(parameters)
    if not parameters or any(not isinstance(item, ParameterLayoutSpec) for item in parameters):
        raise ValueError("Provide nonempty ParameterLayoutSpec entries")
    if not all(isinstance(value, Mapping) for value in (parameter_specs, block_parameters, configs)):
        raise TypeError("Parameter specs, block parameters and configs must be mappings")
    if not isinstance(default, BlockConfig) or any(not isinstance(value, BlockConfig) for value in configs.values()):
        raise TypeError("Block configurations must be BlockConfig values")
    layouts = {item.key: item for item in parameters}
    if len(layouts) != len(parameters) or layouts.keys() != parameter_specs.keys():
        raise ValueError("Layout and store specifications must contain the same unique parameter keys")
    if any(not isinstance(spec, ParameterSpec) or spec.key != key for key, spec in parameter_specs.items()):
        raise ValueError("Store specifications must match their parameter keys")
    if set(configs) - block_parameters.keys():
        raise ValueError("Configurations refer to unknown blocks")
    updated_layouts, updated_specs, records, first_use = {}, {}, {}, {}
    for block, keys in block_parameters.items():
        if not isinstance(block, str) or not block:
            raise ValueError("Block ids must be nonempty strings")
        if isinstance(keys, (str, bytes)) or not isinstance(keys, Sequence):
            raise TypeError("Block parameters must be ordered sequences")
        if any(not isinstance(key, str) or not key for key in keys) or len(set(keys)) != len(keys):
            raise ValueError("Block parameters must contain unique nonempty keys")
        if set(keys) - layouts.keys():
            raise ValueError(f"Block {block!r} refers to undeclared parameters")
        config = configs.get(block, default)
        offload = config.offload if config.offload is not None else default.offload
        precision = PrecisionPolicy(**{name: (value if value is not None else getattr(default.precision, name))
                                       for name, value in config.precision.to_dict().items()})
        grad_dtype = precision.grad_storage_dtype
        local = []
        for key in keys:
            layout, spec = layouts[key], parameter_specs[key]
            overrides = {}
            if offload is not None:
                overrides.update(gradient_residency="cpu" if offload.grad else "device",
                                 gradient_reduction_device=offload.gradient_reduction_device,
                                 master_weight_residency="cpu" if offload.master_weight else "device",
                                 optimizer_state_residency="cpu" if offload.optim_state else "device")
            if grad_dtype is not None:
                overrides["grad_storage_dtype"] = grad_dtype
            if precision.weight_dtype is not None:
                overrides["dtype"] = precision.weight_dtype
            residency = (Residency.STREAMED if offload.weight else Residency.RESIDENT) if offload is not None else spec.residency
            optimizer = spec.optimizer
            optimizer = get_optimizer(optimizer).apply_precision_overrides(
                optimizer, muon_orthogonal_dtype=precision.muon_orthogonal_dtype,
            )
            new_spec = replace(spec, residency=residency, optimizer=optimizer, **overrides)
            new_layout = replace(layout, **overrides, **({"residency": residency.value} if offload is not None else {}))
            for name in ("dtype", "gradient_residency", "effective_gradient_reduction_device",
                         "master_weight_residency", "optimizer_state_residency", "grad_storage_dtype"):
                if getattr(new_layout, name) != getattr(new_spec, name):
                    raise ValueError(f"Parameter {key!r} layout/store {name} disagree")
            if new_layout.residency != new_spec.residency.value:
                raise ValueError(f"Parameter {key!r} layout/store residency disagree")
            record = resolve_parameter_precision(new_spec)
            if key in updated_specs and record != resolve_parameter_precision(updated_specs[key]):
                raise ValueError(f"Shared parameter {key!r} has conflicting precision or placement in {first_use[key]!r} and {block!r}")
            updated_layouts[key], updated_specs[key] = new_layout, new_spec
            first_use.setdefault(key, block)
            local.append(record)
        records[block] = ResolvedBlockPrecision(tuple(local), config.adapter or default.adapter)
    if updated_specs.keys() != layouts.keys():
        raise ValueError("Block parameter uses must cover exactly the declared parameters")
    for block, record in records.items():
        if any(item.grad_storage_dtype == "bfloat16" for item in record.parameters):
            warnings.warn(f"Block {block!r} stores gradients in BF16: every FP32 addition rounds back to BF16; "
                          "this is not persistent FP32 accumulation.", RuntimeWarning, stacklevel=2)
    return AppliedBlockConfig(tuple(updated_layouts[item.key] for item in parameters), updated_specs, records)


def _bf16_warning(values):
    if values["precision.grad_storage_dtype"] == "bfloat16":
        return (ValidationIssue("precision.grad_storage_dtype", "bf16_gradient_accumulation",
                "Every FP32 addition rounds back to BF16 storage; discarded bits cannot be recovered.",
                severity="warning", constraint="gradient_storage_rounding"),)
    return ()


def _precision_effects(update: str, numerics: str, memory: EffectSpec, performance: str,
                       conditions: tuple[str, ...]) -> tuple[EffectSpec, ...]:
    applicable = (
        "The resolved dtype changes after inheritance. An override with the same effective dtype preserves precision.",
        *conditions,
    )
    return (
        EffectSpec("update_semantics", "changes", update, applicable),
        EffectSpec("numerics", "changes", numerics, applicable),
        EffectSpec("reproducibility", "unknown",
                   "Bitwise equality and training-quality equivalence across precision choices are not established.", applicable),
        memory,
        EffectSpec("performance", "conditional", performance, (
            *applicable, "Actual throughput depends on supported kernels, hardware, conversions, communication and workload.",
        )),
    )


_PRECISION_REGISTRY = ConfigRegistry((
    OptionSpec(
        "precision.weight_dtype", str, None, nullable=True, choices=(None, "float16", "bfloat16", "float32"),
        scope="block", change_timing="recreate_store_and_rebuild_engine_collectively",
        description="Compute-weight and CPU backing dtype. None inherits the default policy, then parameter metadata.",
        effects=_precision_effects(
            "Changes the represented weights consumed by model computation and can change the resulting gradients and updates.",
            "FP16, BF16 and FP32 differ in representable values and range. Master weights and optimizer state remain FP32.",
            EffectSpec("memory", "conditional",
                       "FP16 and BF16 use two bytes per weight element. FP32 uses four. Backing, resident copies "
                       "and transfer slots follow this dtype. Total memory also includes other state and workspaces.",
                       ("Weight payload bytes change only if the resolved element width changes.",)),
            "Weight traffic, conversion costs and available kernels may change.",
            ("The adapter accepts the resolved weight dtype and declares its arithmetic independently.",),
        ),
    ),
    OptionSpec(
        "precision.grad_storage_dtype", str, None, nullable=True, choices=(None, "float32", "bfloat16"),
        scope="block", change_timing="recreate_store_and_rebuild_engine_collectively",
        description="Device gradient storage dtype. None inherits the default policy, then parameter metadata.",
        effects=_precision_effects(
            "Changes the persistent gradient accumulation used by the optimizer.",
            "Each local addition computes in FP32 and rounds to the persistent storage dtype. Later FP32 conversion "
            "cannot recover discarded bits. DP buffers retain that dtype, including CPU reduction of device gradients. "
            "The backend determines collective arithmetic.",
            EffectSpec("memory", "changes",
                       "BF16 persistent device gradients use half the FP32 payload bytes. Produced gradients, "
                       "FP32 optimizer workspace and transfer buffers still contribute to total memory.",
                       ("The device accumulator changes between FP32 and BF16.",)),
            "Smaller accumulator and collective payloads may reduce traffic at the cost of conversions.",
            ("BF16 requires device accumulation. CPU gradient accumulation requires FP32.",),
        ),
    ),
    OptionSpec(
        "precision.muon_orthogonal_dtype", str, None, nullable=True, choices=(None, "float32", "bfloat16"),
        scope="block", change_timing="recreate_store_and_rebuild_engine_collectively",
        description="Muon orthogonalization tensor dtype. None inherits the default policy, then parameter metadata.",
        effects=_precision_effects(
            "Changes the precision of Newton-Schulz iterations and can change Muon's update direction.",
            "Normalized matrices are cast to the selected dtype before orthogonalization. Matrix accumulation "
            "follows the backend. Normalization, master weights, momentum and elementwise update math remain FP32.",
            EffectSpec("memory", "conditional",
                       "Changes orthogonalization tensor payloads and may change temporary workspace or batching. "
                       "FP32 master weights and persistent momentum are unchanged.",
                       ("The optimizer uses the override and the resolved orthogonalization dtype changes.",)),
            "Matrix shape, device and optimizer implementation affect throughput, conversions and batching.",
            ("The optimizer uses this override. Built-in AdamW ignores it and records no Muon precision.",),
        ),
    ),
), (ConstraintSpec("gradient_storage_rounding", ("precision.grad_storage_dtype",),
                  "BF16 storage rounds each accumulated contribution.", _bf16_warning),),
    name="tierweave.training.precision").freeze()


def get_precision_registry() -> ConfigRegistry:
    """Scalar precision controls; joint placement constraints resolve at init."""
    return _PRECISION_REGISTRY


__all__ = ["BlockConfig", "AppliedBlockConfig", "PrecisionPolicy", "apply_block_config",
           "resolve_parameter_precision", "resolve_invocation_precision", "get_precision_registry"]
