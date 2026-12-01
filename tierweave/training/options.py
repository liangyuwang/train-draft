"""Registered controls for the implemented training engine, without engine imports.

EngineConfig uses these defaults and validation rules. The public registry adds
the weight store's shared pinned-memory limit. Model/mesh metadata is supplied
separately; the registry does not invent architecture or hardware settings.
"""
from __future__ import annotations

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
