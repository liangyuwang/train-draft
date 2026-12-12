"""AdamW's elementwise moments and bias-corrected update direction."""
from __future__ import annotations

from typing import Any, Mapping

from .contracts import OptimizerPhaseSpec, OptimizerStateSpec
from .base import Optimizer
from .config import OptimizerConfig


def adamw_moments(
    gradient: Any, first_moment: Any, second_moment: Any, beta1: Any, beta2: Any,
) -> tuple[Any, Any]:
    """Compute candidate first and second moments from an FP32 gradient."""
    scalar = gradient.ndim == 0
    if scalar:
        # Length-one operands keep scalar tensor controls under the same
        # promotion rules as Python scalars, including in compiled execution.
        gradient = gradient.view(1)
        first_moment = first_moment.view(1)
        second_moment = second_moment.view(1)
    first = first_moment * beta1 + gradient * (1 - beta1)
    second = second_moment * beta2 + gradient.square() * (1 - beta2)
    if scalar:
        return first.view(()), second.view(())
    return first, second


def adamw_direction(
    first_moment: Any, second_moment: Any, beta1: Any, beta2: Any, eps: Any, step: Any,
) -> Any:
    """Compute the bias-corrected update direction from the candidate moments."""
    scalar = first_moment.ndim == 0
    if scalar:
        first_moment = first_moment.view(1)
        second_moment = second_moment.view(1)
    numerator = first_moment / (1 - beta1 ** step)
    denominator = (second_moment / (1 - beta2 ** step)).sqrt().add_(eps)
    direction = numerator / denominator
    return direction.view(()) if scalar else direction


def has_fused_cpu_adamw() -> bool:
    """Query CPU dispatch without allocating tensors or executing an optimizer."""
    import torch

    if not callable(getattr(torch, "_fused_adamw_", None)):
        return False
    probe = getattr(getattr(torch, "_C", None), "_dispatch_has_kernel_for_dispatch_key", None)
    if probe is None:
        return False
    try:
        return probe("aten::_fused_adamw_", "CPU")
    except RuntimeError:
        # Stripped builds can expose the Python symbol without the ATen schema.
        return False


def apply_cpu_adamw_(requests: list[tuple], coefficient: float, *,
                     algorithm: Optimizer, builtin: bool, prepare: bool) -> None:
    """Apply accepted AdamW updates with each parameter's logical shape and FP32 math."""
    import torch

    # The CPU kernel walks contiguous pointers and reads its one-based step as
    # FP32. Select a fallback before any authoritative tensor is modified.
    fused = builtin and has_fused_cpu_adamw()
    storage_ends = {}
    for master, gradient, state, config, step in requests:
        if type(step) is not int or step < 1:
            raise ValueError("Optimizer step numbering starts at one")
        fused = fused and step <= 2**24
        if (config.kind != "adamw" or state.keys() != {"first_moment", "second_moment"}
                or gradient.shape != master.shape or gradient.device.type != "cpu"
                or gradient.dtype not in (torch.float32, torch.bfloat16)):
            raise ValueError("CPU AdamW input differs from the planned geometry or dtype")
        first, second = state["first_moment"], state["second_moment"]
        for value in (master, first, second):
            if value.shape != master.shape or value.device.type != "cpu" or value.dtype != torch.float32:
                raise ValueError("CPU AdamW requires same-shape FP32 master and moments")
        if fused:
            # Normal bucket views advance monotonically in a few independent
            # arenas. A high-water mark per storage also handles replacement
            # views, including gradients that overlap a writable moment.
            for value in (master, first, second, gradient):
                if type(value) is not torch.Tensor or not value.is_contiguous() or value.is_neg():
                    fused = False
                    break
                storage = value.untyped_storage().data_ptr()
                offset = value.storage_offset() * value.element_size()
                if offset < storage_ends.get(storage, 0):
                    fused = False
                    break
                storage_ends[storage] = offset + value.numel() * value.element_size()

    if fused:
        groups = {}
        counters = {step: torch.tensor(step, dtype=torch.float32, device="cpu")
                    for step in {request[-1] for request in requests}}
        for master, gradient, state, config, step in requests:
            controls = (config.lr, config.beta1, config.beta2, config.weight_decay, config.eps)
            grad = algorithm.scale_gradient(gradient, coefficient)
            groups.setdefault(controls, []).append((
                master, grad, state["first_moment"], state["second_moment"], counters[step]))
        for (lr, beta1, beta2, decay, eps), tensors in groups.items():
            masters, grads, firsts, seconds, state_steps = zip(*tensors)
            torch._fused_adamw_(masters, grads, firsts, seconds, [], state_steps,
                                lr=lr, beta1=beta1, beta2=beta2, weight_decay=decay, eps=eps,
                                amsgrad=False, maximize=False)
        return

    candidates = []
    for master, gradient, state, config, step in requests:
        if prepare and algorithm.plan(gradient.shape, config).has_cpu_transform:
            raise RuntimeError("CPU AdamW phase boundary changed; rebuild the optimizer plan")
        calculate = algorithm.prepare if prepare else algorithm.update_direction
        direction, new_state = calculate(algorithm.scale_gradient(gradient, coefficient), state, config, step)
        candidates.append((master, direction, state, new_state, config))
    for master, direction, state, new_state, config in candidates:
        algorithm.apply_master_(master, direction, config)
        for name, value in new_state.items():
            state[name].copy_(value)


class AdamWOptimizer(Optimizer):
    runtime_fields = frozenset({"lr", "weight_decay", "beta1", "beta2", "eps"})
    kind = "adamw"
    recipe = "tierweave.adamw.v1"
    supports_independent_matrix_batches = True

    def compile_dynamic_fields(self, config: OptimizerConfig) -> tuple[str, ...] | None:
        return (("lr", "weight_decay", "beta1", "beta2", "eps", "momentum")
                if type(self) is AdamWOptimizer else None)

    def plan_cache_key(self, config: OptimizerConfig) -> Any:
        # Subclasses must explicitly declare their own mutable/config inputs.
        return () if type(self) is AdamWOptimizer else None

    def state_specs(self, shape: tuple[int, ...], config: OptimizerConfig) -> tuple[OptimizerStateSpec, ...]:
        return tuple(OptimizerStateSpec(name, shape) for name in ("first_moment", "second_moment"))

    def phases(self, config: OptimizerConfig) -> tuple[OptimizerPhaseSpec, ...]:
        return (OptimizerPhaseSpec("moments", "elementwise", reads_state=True, writes_state=True),
                OptimizerPhaseSpec("direction", "elementwise", reads_state=True))

    def execute_phase(
        self, name: str, value: Any, state: Mapping[str, Any], config: OptimizerConfig, step: int,
    ) -> tuple[Any, Mapping[str, Any]]:
        if name == "moments":
            first, second = adamw_moments(value, state["first_moment"], state["second_moment"],
                                          config.beta1, config.beta2)
            return value, {"first_moment": first, "second_moment": second}
        if name == "direction":
            return adamw_direction(state["first_moment"], state["second_moment"],
                                   config.beta1, config.beta2, config.eps, step), {}
        raise ValueError(f"Unknown AdamW phase {name!r}")
