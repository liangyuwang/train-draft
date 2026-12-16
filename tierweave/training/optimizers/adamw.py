"""AdamW's elementwise moments and bias-corrected update direction."""
from __future__ import annotations

import math
from typing import Any, Mapping

from ...core.comparison import logical_bandwidth, parameter_rate
from .contracts import OptimizerBenchmark, OptimizerPhaseSpec, OptimizerStateSpec
from .base import Optimizer
from .config import OptimizerConfig


def _benchmark_reference(
    gradient: Any, state: Mapping[str, Any], config: OptimizerConfig, step: int,
) -> tuple[Any, dict[str, Any]]:
    """Evaluate AdamW in the supplied precision before weight decay and the master write."""
    first = state["first_moment"].mul(config.beta1).add(gradient, alpha=1 - config.beta1)
    second = state["second_moment"].mul(config.beta2).addcmul(gradient, gradient, value=1 - config.beta2)
    mean = first / (1 - config.beta1 ** step)
    rms = second.sqrt() / math.sqrt(1 - config.beta2 ** step)
    return mean / (rms + config.eps), {"first_moment": first, "second_moment": second}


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
                     algorithm: Optimizer, builtin: bool, prepare: bool) -> bool:
    """Apply FP32 updates and return whether the fused kernel ran."""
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
        return True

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
    return False


def _initial_moments(prior, config, step):
    # A constant prior gradient gives consistent moments without replaying all previous updates.
    return {"first_moment": prior * (1 - config.beta1 ** (step - 1)),
            "second_moment": prior.square() * (1 - config.beta2 ** (step - 1))}


def _direction_formula(gradient, state, config, step):
    first = config.beta1 * state["first_moment"] + (1 - config.beta1) * gradient
    second = config.beta2 * state["second_moment"] + (1 - config.beta2) * gradient.square()
    corrected = first / (1 - config.beta1 ** step)
    scale = (second / (1 - config.beta2 ** step)).sqrt() + config.eps
    return corrected / scale, {"first_moment": first, "second_moment": second}


def _direction_inputs(execution, *, matrices, rows, columns, dtype, step, compile_backend, unit_shape=None,
                      coefficient=1.0, beta1=0.9, beta2=0.999, eps=1e-8):
    if any(type(v) not in (int, float) for v in (beta1, beta2, eps)):
        raise ValueError("Expected numeric AdamW controls")
    config = OptimizerConfig(kind=execution.algorithm.kind, beta1=beta1, beta2=beta2, eps=eps)
    setup = execution.direction(
        config=config, calculate=_benchmark_reference, equation=_direction_formula, initial=_initial_moments,
        matrices=matrices, rows=rows, columns=columns, dtype=dtype, step=step, compile_backend=compile_backend,
        unit_shape=unit_shape, coefficient=coefficient,
        rtol=1e-6, atol={"direction": 1e-7, "first_moment": 2e-8, "second_moment": 1e-12},
    )
    setup["conditions"].update(beta1=beta1, beta2=beta2, eps=eps)
    return setup


def _apply_inputs(execution, *, matrices, rows, columns, dtype, step, unit_shape=None, coefficient=0.625,
                  lr=0.001, weight_decay=0.02, beta1=0.9, beta2=0.999, eps=1e-8):
    """Apply a local CPU update to private master and moment buffers."""
    shape = execution.geometry(matrices, rows, columns, dtype, step, unit_shape, coefficient)
    if any(type(v) not in (int, float) for v in (lr, weight_decay, beta1, beta2, eps)):
        raise ValueError("Expected numeric AdamW controls")
    config = OptimizerConfig(kind="adamw", lr=lr, weight_decay=weight_decay, beta1=beta1, beta2=beta2, eps=eps)
    execution.algorithm.validate_config(config)
    execution.algorithm.validate_shape(shape[1:], config)
    fields = ("master", "first_moment", "second_moment")

    def operands(torch, generator):
        def draw():
            return torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-1, 1, generator=generator)

        prior = draw()
        return {"master": draw(), "gradient": draw().to(getattr(torch, dtype)),
                **_initial_moments(prior, config, step)}

    def reference(values, dtype):
        gradient = values["gradient"].to(dtype) * coefficient
        state = {key: values[key].to(dtype) for key in fields[1:]}
        direction, moments = _benchmark_reference(gradient, state, config, step)
        decayed = values["master"].to(dtype) * (1 - config.lr * config.weight_decay)
        return {"master": decayed.add(direction, alpha=-config.lr), **moments}

    def formula(values, dtype):
        gradient = coefficient * values["gradient"].to(dtype)
        state = {key: values[key].to(dtype) for key in fields[1:]}
        direction, moments = _direction_formula(gradient, state, config, step)
        master = values["master"].to(dtype)
        updated = master - config.lr * (direction + config.weight_decay * master)
        return {"master": updated, **moments}

    def prepare(name, values):
        import torch

        if name not in ("unfused", "fused"):
            raise ValueError(f"Unknown AdamW application {name!r}")
        algorithm = execution.algorithm
        fused = name == "fused"
        gradient = values["gradient"]
        if fused:
            if not execution.independent_commit():
                return "Fused CPU AdamW requires the original registered calculation"
            if step > 2**24:
                return "Fused CPU AdamW requires a step no greater than 2**24"
            if not has_fused_cpu_adamw():
                return "The fused AdamW CPU kernel is unavailable"
            if type(gradient) is not torch.Tensor or not gradient.is_contiguous() or gradient.is_neg():
                return "Fused CPU AdamW requires a plain contiguous gradient"

        # Separate contiguous allocations and increasing offsets satisfy the fused kernel's
        # non-overlap requirement. Never let an update write back into the canonical inputs.
        outputs = {key: values[key].new_empty(shape) for key in fields}
        requests = [(outputs["master"][i], gradient[i], {key: outputs[key][i] for key in fields[1:]}, config, step)
                    for i in range(matrices)]

        def reset():
            for key, target in outputs.items():
                target.copy_(values[key])

        def run():
            used_fused = apply_cpu_adamw_(requests, coefficient, algorithm=algorithm, builtin=fused, prepare=True)
            # Only private outputs were touched. Never report a fallback as a fused sample.
            if fused and not used_fused:
                raise RuntimeError("Fused CPU AdamW is no longer eligible")
            return outputs

        return run, reset

    count = math.prod(shape)
    nbytes = count * ((4 if dtype == "float32" else 2) + 8 * len(fields))
    return dict(
        operands=operands, reference=reference, formula=formula, prepare=prepare, devices=("cpu",),
        input_shapes={"gradient": (shape, dtype), **{key: (shape, "float32") for key in fields}},
        outputs={key: shape for key in fields},
        metrics=(parameter_rate(count), logical_bandwidth(
            nbytes, "Input gradient once, FP32 master and two moments read and written once")),
        conditions={"unit_shape": list(shape[1:]), "gradient_dtype": dtype, "recipe": execution.algorithm.recipe,
                    "step": step, "coefficient": coefficient, "lr": config.lr, "weight_decay": config.weight_decay,
                    "beta1": config.beta1, "beta2": config.beta2, "eps": config.eps},
        timing_scope="local CPU AdamW update through master and moment writes, excluding restore and publication",
        rtol=1e-6, atol={"master": 1e-7, "first_moment": 2e-8, "second_moment": 1e-12},
    )


ADAMW_APPLY_BENCHMARK = OptimizerBenchmark(
    name="adamw_apply", workload="optimizer.adamw.apply", operation="adamw_apply.v1",
    defaults={"matrices": 4, "rows": 32, "columns": 64, "dtype": "float32", "step": 2},
    candidates=("unfused", "fused"), inputs=_apply_inputs,
)


class AdamWOptimizer(Optimizer):
    benchmarks = (
        OptimizerBenchmark(
            name="adamw_direction", workload="optimizer.adamw.direction", operation="adamw_direction.v1",
            defaults={"matrices": 4, "rows": 32, "columns": 64, "dtype": "float32", "step": 2,
                      "compile_backend": "off"},
            candidates=("eager", "compiled"), inputs=_direction_inputs,
        ),
        ADAMW_APPLY_BENCHMARK,
    )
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
