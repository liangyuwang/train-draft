"""Registered controls for the implemented training engine, without engine imports.

EngineConfig uses these defaults and validation rules. Its public registry adds
the weight store's shared pinned-memory limit. A separate per-block offload
registry supplies OffloadPolicy defaults, support constraints and effects.
Model/mesh metadata is supplied separately; neither registry invents it.
"""
from __future__ import annotations

import warnings
from typing import Any, Mapping

from ..configuration import (
    ConfigRegistry, ConstraintSpec, EffectSpec, OptionSpec, ValidationIssue,
)
from ..runtime.weights import DEFAULT_MAX_PINNED_BYTES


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
        description="Optional admission limit for saved forward state plus the streamed weight cache used by retain blocks.",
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
        "engine.check_finite", bool, True,
        description="Require global finite-gradient acceptance before CPU master updates; clipping also requires it.",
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
        description="Optional global norm clipping bound, counting each reduced gradient on its unique owner.",
        unit="gradient_norm", minimum=0, minimum_inclusive=False, nullable=True,
        scope="global", change_timing="rebuild_engine_collectively",
        effects=(
            EffectSpec("update_semantics", "changes", "Clipping changes the gradient used by the optimizer."),
            EffectSpec("numerics", "changes", "Computes an FP64 global norm and scales reduced FP32 gradients."),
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
        description="Keep authoritative FP32 master weights on the optimizer owner's CPU; currently required.",
        scope="block", change_timing="recreate_store_and_rebuild_engine_collectively",
        effects=_offload_effects(
            EffectSpec("numerics", "unknown", "The device-resident master-weight alternative is not implemented or compared."),
            "Authoritative master storage is owner-only CPU memory; replica compute weights have separate placement.",
            "CPU master commits remain part of the update/publication path; a device-resident alternative is unavailable.",
        ),
    ),
    OptionSpec(
        "offload.master_grad", bool, False,
        description="Accumulate and reduce persistent FP32 master gradients on CPU; currently requires grad offload too.",
        scope="block", change_timing="recreate_store_and_rebuild_engine_collectively",
        effects=_offload_effects(
            EffectSpec("numerics", "changes", "Both paths accumulate in FP32; CPU hierarchy and optimizer preparation change association/backend, without requesting lower precision or implying worse accuracy."),
            "Moves persistent FP32 accumulators to CPU arenas with host-local sharing and bounded receive slots.",
            "Replaces device gradient reduction with CPU hierarchy work and may overlap remaining backward computation.",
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
        description="Transfer each backward gradient contribution to CPU before accumulation into master_grad.",
        scope="block", change_timing="recreate_store_and_rebuild_engine_collectively",
        effects=_offload_effects(
            EffectSpec("numerics", "changes", "Transfer preserves the produced dtype and accumulation remains FP32; changed reduction order/backend can change rounding, without implying worse accuracy."),
            "Bounds transient device gradient lifetime through private pinned D2H slots before CPU accumulation.",
            "Adds D2H and host accumulation while allowing GPU sources to retire after the transfer completes.",
        ),
    ),
    OptionSpec(
        "offload.optim_state", bool, True,
        description="Keep authoritative optimizer state on its owner's CPU; currently required.",
        scope="block", change_timing="recreate_store_and_rebuild_engine_collectively",
        effects=_offload_effects(
            EffectSpec("numerics", "unknown", "The device-resident optimizer-state alternative is not implemented or compared."),
            "Persistent owner state uses CPU memory; supported optimizers may still use bounded device staging and workspace.",
            "State placement alone does not select CPU or GPU computation; that also depends on the supported gradient path.",
        ),
    ),
)


def _offload_placement(values: Mapping[str, Any]) -> tuple[ValidationIssue, ...]:
    issues = []
    for component, master in (("weight", "master_weight"), ("grad", "master_grad")):
        if values[f"offload.{component}"] and not values[f"offload.{master}"]:
            issues.append(ValidationIssue(
                f"offload.{component}", "offload_dependency",
                f"Offloading {component} requires offloading {master}",
            ))
    if issues:
        return tuple(issues)
    for component in ("master_weight", "optim_state"):
        if not values[f"offload.{component}"]:
            issues.append(ValidationIssue(
                f"offload.{component}", "unsupported_placement",
                f"Device-resident {component} is not implemented; include it in the offload list",
            ))
    if values["offload.master_grad"] and not values["offload.grad"]:
        issues.append(ValidationIssue(
            "offload.master_grad", "unsupported_placement",
            "Offloading master_grad while keeping grad on device is valid but not implemented; "
            "the current CPU accumulation path requires offloading both",
        ))
    if not issues and values["offload.master_grad"]:
        issues.append(ValidationIssue(
            "offload.master_grad", "offload_rounding_difference",
            "CPU gradient offload is mathematically equivalent at the same configured dtypes and optimizer formulas; "
            "changed accumulation/reduction order or backend arithmetic may change floating-point rounding. "
            "Bitwise equality is not guaranteed; this does not imply reduced precision or worse accuracy.",
            severity="warning",
        ))
    return tuple(issues)


_OFFLOAD_REGISTRY = ConfigRegistry(
    _OFFLOAD_OPTIONS, (ConstraintSpec(
        "offload_placement", tuple(option.name for option in _OFFLOAD_OPTIONS),
        "Offloaded weight/grad requires its master; current execution additionally needs CPU master weights/state "
        "and paired grad/master_grad offload. These requirements do not imply reverse logical dependencies.",
        _offload_placement,
    ),), name="tierweave.training.offload",
).freeze()


def offload_option_default(name: str) -> bool:
    """Internal constructor bridge to per-block registered defaults."""
    return _OFFLOAD_REGISTRY.get(f"offload.{name}").default


def validate_offload_options(values: Mapping[str, Any]) -> Mapping[str, Any]:
    """Use registered constraints for both typed policies and inspection."""
    result = _OFFLOAD_REGISTRY.validate({f"offload.{key}": value for key, value in values.items()})
    if not result.valid:
        message = "; ".join(issue.message for issue in result.errors)
        if any(issue.code in {"type", "null"} for issue in result.errors):
            raise TypeError(message)
        if any(issue.code != "unsupported_placement" for issue in result.errors):
            raise ValueError(message)
        raise NotImplementedError(message)
    for issue in result.warnings:
        warnings.warn(issue.message, RuntimeWarning, stacklevel=2)
    return {name.removeprefix("offload."): value for name, value in result.resolved.items()}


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
