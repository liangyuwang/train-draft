"""Registered controls for the implemented training engine, without engine imports.

EngineConfig uses these defaults and validation rules. Its public registry adds
the weight store's shared pinned-memory limit. A separate per-block offload
registry supplies OffloadPolicy defaults, support constraints and effects.
Model/mesh metadata is supplied separately; neither registry invents it.
"""
from __future__ import annotations

import warnings
from typing import Any, Mapping

from ...configuration import ConfigRegistry, ConstraintSpec, EffectSpec, OptionSpec, ValidationIssue
from ...runtime.weights import DEFAULT_MAX_PINNED_BYTES
from .contracts import validate_gradient_reduction_device


_SCHEDULING_CONDITIONS = (
    "The same model, input data, loss normalization and numerical kernels are used.",
    "Adapters obey declared dependencies, parameter versions and RNG replay contracts.",
)


def _scheduling_effects(memory: str, performance: str) -> tuple[EffectSpec, ...]:
    return (
        EffectSpec("update_semantics", "conditional", "Preserves the defined training update.",
                   _SCHEDULING_CONDITIONS),
        EffectSpec("numerics", "conditional", "No dtype or arithmetic change is requested.",
                   _SCHEDULING_CONDITIONS),
        EffectSpec("reproducibility", "unknown", "Bitwise reproducibility has not been validated across schedules."),
        EffectSpec("memory", "changes", memory),
        EffectSpec("performance", "conditional", performance,
                   ("Benefits depend on bandwidth, contention, kernel occupancy and dependency windows.",)),
    )


_ENGINE_OPTIONS = (
    OptionSpec(
        "engine.coalescing_mode", str, "off", choices=("off", "safe", "ready"),
        description="Compile NCCL collective batches: safe preserves consumer boundaries; ready allows whole-batch completion.",
        scope="global", change_timing="rebuild_engine_collectively",
        effects=_scheduling_effects(
            "Retains every batch tensor until aggregate communication completion.",
            "Can reduce small-collective launch overhead. Ready mode may delay individual consumers. "
            "Unsupported backends keep original tasks.",
        ),
    ),
    OptionSpec(
        "engine.coalescing_max_ops", int, 8, minimum=2,
        description="Maximum number of compatible collectives per planned batch.",
        unit="operations", scope="global", change_timing="rebuild_engine_collectively",
        effects=_scheduling_effects("Bounds the number of tensors retained by a batch.",
                                    "Larger batches trade launch overhead against completion granularity."),
    ),
    OptionSpec(
        "engine.coalescing_max_bytes", int, 1048576, minimum=1,
        description="Maximum total tensor payload bytes per planned collective batch.",
        unit="bytes", scope="global", change_timing="rebuild_engine_collectively",
        effects=_scheduling_effects("Bounds payload held by a collective batch.",
                                    "Limits batching to small compatible communication payloads."),
    ),
    OptionSpec(
        "engine.grad_transfer_window", int, 2,
        description="Maximum backward gradient packets admitted before their D2H and CPU accumulation retire.",
        unit="packets", minimum=1, scope="rank", change_timing="rebuild_engine_collectively",
        effects=_scheduling_effects(
            "Bounds offloaded gradient source lifetimes and pinned receive slots independently of weight prefetch.",
            "Can overlap backward, D2H and CPU accumulation; CPU memory and transfer bandwidth remain shared.",
        ),
    ),
    OptionSpec(
        "engine.prefetch_depth", int, 2,
        description="Maximum number of local block weight operations staged ahead, including active use.",
        unit="operations", minimum=1, scope="rank", change_timing="rebuild_engine_collectively",
        effects=_scheduling_effects(
            "Larger windows increase the bound on pinned weight staging and transient device weights.",
            "Can expose more H2D overlap; larger values do not guarantee higher throughput.",
        ),
    ),
    OptionSpec(
        "engine.optimizer_window", int, 2,
        description="Number of local bucket update/publication slots allowed concurrently.",
        unit="buckets", minimum=1, scope="rank", change_timing="rebuild_engine_collectively",
        effects=_scheduling_effects(
            "Larger windows reserve more optimizer and publication bucket staging.",
            "Can overlap owner state transfers, updates and publication within the fixed communication order.",
        ),
    ),
    OptionSpec(
        "engine.max_retained_bytes", int, None,
        description="Optional limit for saved forward state plus cached streamed weights or retained sharded views.",
        unit="bytes", minimum=0, nullable=True, scope="rank", change_timing="rebuild_engine_collectively",
        effects=(
            EffectSpec("update_semantics", "unchanged", "Rejects over-budget plans before execution."),
            EffectSpec("numerics", "unchanged", "Does not change accepted arithmetic."),
            EffectSpec("reproducibility", "unchanged", "Does not change accepted task ordering."),
            EffectSpec("memory", "conditional", "Requires explicit per-invocation activation byte bounds; excludes persistent weights, gradients and workspace."),
            EffectSpec("performance", "unchanged", "Admission only; does not select a policy or run measurements."),
        ),
    ),
    OptionSpec(
        "engine.max_sharded_weight_bytes", int, None,
        description="Optional per-rank limit for padded full weight views held during FSDP or HSDP execution.",
        unit="bytes", minimum=0, nullable=True, scope="rank", change_timing="rebuild_engine_collectively",
        effects=(
            EffectSpec("update_semantics", "unchanged", "Rejects over-budget plans before execution."),
            EffectSpec("numerics", "unchanged", "Does not change accepted arithmetic."),
            EffectSpec("reproducibility", "unchanged", "Does not change accepted task ordering."),
            EffectSpec("memory", "conditional", "Counts transient and retained weight slots including wire padding. "
                       "Excludes persistent shards, gradients and communication scratch."),
            EffectSpec("performance", "unchanged", "Checks admission without modifying the schedule."),
        ),
    ),
    OptionSpec(
        "engine.check_finite", bool, True,
        description="Require global finite-gradient acceptance before authoritative updates; clipping also requires it.",
        scope="global", change_timing="rebuild_engine_collectively",
        effects=(
            EffectSpec("update_semantics", "changes", "Controls rejection of nonfinite steps before master updates."),
            EffectSpec("numerics", "conditional", "Does not rescale accepted finite gradients.",
                       ("Gradient clipping is independently configured.",)),
            EffectSpec("reproducibility", "unknown", "Failure and floating-point behavior remain backend-dependent."),
            EffectSpec("memory", "changes", "Uses owner norm/finite statistics and small host staging buffers."),
            EffectSpec("performance", "changes", "Adds global statistics and an acceptance dependency when required."),
        ),
    ),
    OptionSpec(
        "engine.max_grad_norm", float, None,
        description="Optional global norm clipping bound, counting each reduced gradient on its canonical owner.",
        unit="gradient_norm", minimum=0, minimum_inclusive=False, nullable=True,
        scope="global", change_timing="rebuild_engine_collectively",
        effects=(
            EffectSpec("update_semantics", "changes", "Clipping changes the gradient used by the optimizer."),
            EffectSpec("numerics", "changes", "Uses FP32 sums of squared owner gradients for global L2 clipping; nonfinite gradients or statistics reject the update. Applies the accepted coefficient in FP32 optimizer math."),
            EffectSpec("reproducibility", "unknown", "Reduction rounding depends on the backend and collective algorithm."),
            EffectSpec("memory", "changes", "Requires global statistics and their host staging buffers."),
            EffectSpec("performance", "changes", "Optimizer computation waits for the global norm."),
        ),
    ),
)


def _clipping_requires_finite(values: Mapping[str, Any]) -> tuple[ValidationIssue, ...]:
    if values["engine.max_grad_norm"] is not None and not values["engine.check_finite"]:
        return (ValidationIssue(
            "engine.check_finite", "finite_check_implied_by_clipping",
            "Clipping requires global norm/finite acceptance even when check_finite is false.",
            severity="warning", constraint="clipping_requires_finite",
        ),)
    return ()


_CLIPPING_CONSTRAINT = ConstraintSpec(
    "clipping_requires_finite", ("engine.check_finite", "engine.max_grad_norm"),
    "Global gradient clipping requires the same finite-gradient acceptance used by finite checking.",
    _clipping_requires_finite,
)

_ENGINE_REGISTRY = ConfigRegistry(
    _ENGINE_OPTIONS, (_CLIPPING_CONSTRAINT,), name="tierweave.training.engine",
).freeze()

_TRAINING_REGISTRY = ConfigRegistry(
    (*_ENGINE_OPTIONS, OptionSpec(
        "runtime.max_pinned_bytes", int, DEFAULT_MAX_PINNED_BYTES,
        description="Per-rank byte limit shared by weight, gradient, optimizer and publication staging leases.",
        unit="bytes", minimum=1, scope="rank", change_timing="recreate_store_and_rebuild_engine_collectively",
        effects=_scheduling_effects(
            "Bounds staging allocation; excludes CPU authoritative state, inputs, activations and kernel workspace.",
            "A limit below the compiler's conservative staging requirement rejects the candidate.",
        ),
    )),
    (_CLIPPING_CONSTRAINT,), name="tierweave.training",
).freeze()


def _offload_effects(
    numerics: EffectSpec, memory: str, performance: str,
) -> tuple[EffectSpec, ...]:
    return (
        EffectSpec("update_semantics", "unchanged", "Supported placements are mathematically equivalent training updates.",
                   ("The placement passes the registered dependency and implementation constraints.",
                    "Model, data, loss normalization, configured dtypes and optimizer formulas remain the same.",
                    "Shared parameters, version dependencies and buffer retirement obey the declared plan.")),
        numerics,
        EffectSpec("reproducibility", "unknown", "Bitwise equivalence and training-quality equivalence have not been validated."),
        EffectSpec("memory", "changes", memory),
        EffectSpec("performance", "conditional", performance,
                   ("Only supported placements can execute; benefit depends on bandwidth, contention and overlap.",)),
    )


_OFFLOAD_OPTIONS = (
    OptionSpec(
        "offload.master_weight", bool, True,
        description="Keep authoritative FP32 master weights on the optimizer owner's CPU, or on its device when false.",
        scope="block", change_timing="recreate_store_and_rebuild_engine_collectively",
        effects=_offload_effects(
            EffectSpec("numerics", "changes", "Master weights remain FP32; the selected CPU/device update backend can change rounding."),
            "Selects owner-only CPU or device authoritative master storage; compute-weight backing is separate.",
            "Device master updates avoid their CPU commit transfer but require device capacity and compatible update staging.",
        ),
    ),
    OptionSpec(
        "offload.weight", bool, False,
        description="Stream compute-precision weights from CPU backing instead of keeping device-resident replicas.",
        scope="block", change_timing="recreate_store_and_rebuild_engine_collectively",
        effects=_offload_effects(
            EffectSpec("numerics", "conditional", "Weight transport requests no dtype or arithmetic change.",
                       ("Identical committed weight values, compute dtype, layouts and numerical kernels are used.",
                        "Every reader observes its declared version and transfer completion.")),
            "Replaces persistent device weights with bounded prefetch slots and any required retained-weight cache.",
            "Adds H2D transfers and staging work that may overlap computation within the admitted windows.",
        ),
    ),
    OptionSpec(
        "offload.grad", bool, False,
        description="Transfer backward contributions to CPU FP32 accumulation; false keeps the accumulator on device.",
        scope="block", change_timing="recreate_store_and_rebuild_engine_collectively",
        effects=_offload_effects(
            EffectSpec("numerics", "changes", "CPU contributions retain their produced dtype and accumulate in FP32; device storage uses precision.grad_storage_dtype."),
            "Bounds transient device gradient lifetime through private pinned D2H slots before CPU accumulation.",
            "Adds D2H and host accumulation while allowing GPU sources to retire after the transfer completes.",
        ),
    ),
    OptionSpec(
        "offload.gradient_reduction_device", str, None, nullable=True, choices=(None, "device", "cpu"),
        description="DP gradient reduction device. The default follows local gradient accumulation.",
        scope="block", change_timing="recreate_store_and_rebuild_engine_collectively",
        effects=_offload_effects(
            EffectSpec("numerics", "changes",
                       "Collective algorithms, reduction order and backend arithmetic can change rounding. "
                       "Local accumulation and collective buffers retain the configured gradient storage dtype, "
                       "including BF16. CPU reduction does not imply FP32 promotion or greater accuracy.",
                       ("The reduction device changes while gradient precision, replica membership and SUM semantics remain fixed.",)),
            "CPU reduction of device gradients adds bounded host staging and one persistent reduced-gradient "
            "buffer per owner copy. The device accumulator remains allocated.",
            "CPU reduction of device gradients transfers each completed local bucket once before its CPU collective. "
            "Costs depend on the transfer window, host communication and contention.",
        ),
    ),
    OptionSpec(
        "offload.optim_state", bool, True,
        description="Keep authoritative optimizer state on its owner's CPU, or on its device when false.",
        scope="block", change_timing="recreate_store_and_rebuild_engine_collectively",
        effects=_offload_effects(
            EffectSpec("numerics", "changes", "Optimizer state remains FP32; CPU/device arithmetic and transfer paths can change rounding."),
            "Selects owner-only CPU or device persistent optimizer state, separately from master weights.",
            "Device state avoids repeated state transfers where the selected update path can consume it directly.",
        ),
    ),
)


def _offload_placement(values: Mapping[str, Any]) -> tuple[ValidationIssue, ...]:
    issues = []
    if values["offload.weight"] and not values["offload.master_weight"]:
        issues.append(ValidationIssue(
            "offload.weight", "offload_dependency",
            "Offloading weight requires offloading master_weight",
        ))
    try:
        validate_gradient_reduction_device(
            values["offload.gradient_reduction_device"], "cpu" if values["offload.grad"] else "device",
            "cpu" if values["offload.master_weight"] else "device", "cpu" if values["offload.optim_state"] else "device")
    except ValueError as error:
        issues.append(ValidationIssue("offload.gradient_reduction_device", "offload_dependency", str(error)))
    if issues:
        return tuple(issues)
    if values["offload.grad"]:
        issues.append(ValidationIssue(
            "offload.grad", "offload_rounding_difference",
            "CPU gradient offload is mathematically equivalent at the same configured dtypes and optimizer formulas; "
            "changed accumulation/reduction order or backend arithmetic may change floating-point rounding. "
            "Bitwise equality is not guaranteed; this does not imply reduced precision or worse accuracy.",
            severity="warning",
        ))
    return tuple(issues)


_OFFLOAD_REGISTRY = ConfigRegistry(
    _OFFLOAD_OPTIONS, (ConstraintSpec(
        "offload_placement", tuple(option.name for option in _OFFLOAD_OPTIONS),
        "Offloaded weight requires CPU master weights; gradient precision is selected separately.",
        _offload_placement,
    ),), name="tierweave.training.offload",
).freeze()


def offload_option_default(name: str) -> Any:
    """Internal constructor bridge to per-block registered defaults."""
    return _OFFLOAD_REGISTRY.get(f"offload.{name}").default


def validate_offload_options(values: Mapping[str, Any]) -> None:
    """Use registered constraints for both typed policies and inspection."""
    result = _OFFLOAD_REGISTRY.validate({f"offload.{key}": value for key, value in values.items()})
    if not result.valid:
        message = "; ".join(issue.message for issue in result.errors)
        if any(issue.code in {"type", "null"} for issue in result.errors):
            raise TypeError(message)
        raise ValueError(message)
    for issue in result.warnings:
        warnings.warn(issue.message, RuntimeWarning, stacklevel=2)


def get_offload_registry() -> ConfigRegistry:
    """Describe and validate one block's init-time placement choices and effects.

    This registry shares ConfigRegistry's inspection/CLI/JSON APIs. Apply the
    resolved policy before layout planning; engine candidates do not implicitly
    change an existing parameter layout or store.
    """
    return _OFFLOAD_REGISTRY


def engine_option_default(name: str) -> Any:
    """Internal constructor bridge to the same registered default values."""
    return _ENGINE_REGISTRY.get(f"engine.{name}").default


def validate_engine_options(values: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate and normalize the existing EngineConfig constructor's fields."""
    result = _ENGINE_REGISTRY.validate({f"engine.{key}": value for key, value in values.items()})
    if not result.valid:
        message = "; ".join(issue.message for issue in result.errors)
        if any(issue.option == "engine.check_finite" for issue in result.errors):
            raise TypeError(message)
        raise ValueError(message)
    return {name.removeprefix("engine."): value for name, value in result.resolved.items()}


def get_training_registry() -> ConfigRegistry:
    """Return the frozen registry for implemented training launch controls."""
    return _TRAINING_REGISTRY
