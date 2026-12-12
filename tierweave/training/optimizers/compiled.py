"""Prepared pure optimizer phases over one already-admitted execution group.

State chooses the group and owns candidate/commit lifetimes. This module keeps
only algorithms and tensor-free phase/configuration schemas. Current gradients,
states, controls and update counts are explicit inputs, never captured values.
"""
from __future__ import annotations

from dataclasses import fields
from functools import lru_cache, partial
import math
from typing import Any, Mapping, Sequence

from ...runtime.backends.compilation import compile_callable, prepare_compile_options
from .base import Optimizer, candidate_intervals, disjoint_candidates
from .contracts import OptimizerPlan
from .matrix_batch import matrix_batch_chunks
from .registry import builtin_calculation


_MODES = frozenset({"update", "prepare", "finish"})


@lru_cache(maxsize=32)
def _config_schema(config_type: type, dynamic: tuple[str, ...]) -> tuple[Any, ...]:
    names = tuple(field.name for field in fields(config_type))
    if len(set(dynamic)) != len(dynamic) or any(name not in names for name in dynamic):
        raise ValueError("Compiled optimizer scalar fields differ from its configuration schema")
    return names, tuple(name for name in names if name not in dynamic)


def _implementation(method: Any) -> Any:
    return getattr(method, "__func__", method)


def _static_metadata(value: Any) -> bool:
    return type(value) in (str, bool, int, float) or (
        type(value) is tuple and all(_static_metadata(item) for item in value))


def optimizer_math_signature(specifications: Sequence[tuple[Any, OptimizerPlan, Any]], *, mode: str) -> tuple[Any, ...]:
    """Small metadata key; excludes floating runtime values and update counts."""
    if mode not in _MODES:
        raise ValueError("Optimizer compilation mode must be update, prepare or finish")
    result, kernel_bindings = [], {}
    for algorithm, plan, config in specifications:
        dynamic = algorithm.compile_dynamic_fields(config)
        if dynamic is None:
            raise ValueError(f"Optimizer {algorithm.kind!r} has not opted into phase compilation")
        if not isinstance(dynamic, tuple) or any(not isinstance(name, str) for name in dynamic):
            raise TypeError("compile_dynamic_fields must return a tuple of field names or None")
        # These methods define the lifecycle around the phases. Compiling only
        # execute_phase must never silently bypass a custom mathematical wrapper.
        for name in ("prepare", "finish", "update_direction", "_run"):
            if _implementation(getattr(algorithm, name)) is not getattr(Optimizer, name):
                raise ValueError(f"Compiled optimizer phases do not replace custom {name}()")
        _, static = _config_schema(type(config), dynamic)
        values = tuple(getattr(config, name) for name in static)
        if any(not _static_metadata(value) for value in values):
            raise TypeError("Compiled optimizer static settings must be immutable metadata")
        if any(type(getattr(config, name)) not in (int, float) for name in dynamic):
            raise TypeError("Compiled optimizer dynamic settings must be numeric scalars")
        if mode == "finish" and not plan.has_cpu_transform:
            raise ValueError("Optimizer has no declared CPU-offload continuation")
        if plan.algorithm != algorithm.kind or plan.recipe != algorithm.recipe:
            raise ValueError("Compiled optimizer plan belongs to another algorithm")
        if algorithm.kind not in kernel_bindings:
            builtin = builtin_calculation(algorithm.kind)
            kernel_bindings[algorithm.kind] = builtin.kernel_bindings() if builtin is not None else None
        result.append((id(algorithm), algorithm.kind, algorithm.recipe, algorithm.plan_generation,
                       (_implementation(algorithm.execute_phase), _implementation(algorithm._check_payload),
                        _implementation(algorithm._device_key), kernel_bindings[algorithm.kind]),
                       _implementation(algorithm.scale_gradient),
                       _implementation(algorithm.compile_dynamic_fields), plan.signature,
                       type(config), dynamic, values))
    if not result:
        raise ValueError("Compiled optimizer groups must not be empty")
    return mode, tuple(result)


class _MathConfig:
    """Attribute access over a portable dictionary of current scalar inputs."""

    def __init__(self, values: Mapping[str, Any]) -> None:
        self._values = values

    def __getattr__(self, name: str) -> Any:
        return self._values[name]


def _calculate(algorithms, plans, phases, mode, gradients, states, configs, steps, coefficient, destinations):
    """Serializable pure math; captured arguments contain no invocation tensors."""
    results = []
    for index, algorithm in enumerate(algorithms):
        value = gradients[index]
        if mode != "finish":
            value = algorithm.scale_gradient(value, coefficient)
        current = dict(states[index])
        shape, plan, config = tuple(value.shape), plans[index], _MathConfig(configs[index])
        for phase in phases[index]:
            algorithm._check_payload(value, shape, phase.input_dtype, phase.name)
            device = algorithm._device_key(value)
            if device[0] not in phase.supported_devices:
                raise ValueError("Optimizer phase does not support its calculation device")
            inputs = current if phase.reads_state else {}
            if any(algorithm._device_key(tensor) != device for tensor in inputs.values()):
                raise ValueError("Optimizer phase state is on another device")
            value, changes = algorithm.execute_phase(phase.name, value, inputs, config, steps[index])
            algorithm._check_payload(value, shape, phase.output_dtype, phase.name)
            if algorithm._device_key(value) != device:
                raise ValueError("Optimizer phase changed its payload device")
            if changes and not phase.writes_state:
                raise ValueError("Optimizer phase changed undeclared state")
            if any(name not in plan.state_name_set for name in changes):
                raise ValueError("Optimizer phase returned undeclared state")
            for name, tensor in changes.items():
                spec = plan.state_spec(name)
                algorithm._check_payload(tensor, spec.shape, spec.dtype, f"state {name}")
                if algorithm._device_key(tensor) != device:
                    raise ValueError("Optimizer phase changed its state device")
            current.update(changes)
        replacements = tuple(current[name] for name in plan.state_names) if mode != "finish" else ()
        if destinations is not None:
            output, state_outputs = destinations[index]
            output.copy_(value)
            for target, replacement in zip(state_outputs, replacements):
                target.copy_(replacement)
            value, replacements = output, state_outputs
        # Tensor tuples avoid reconstructing a returned dictionary as an alias
        # of its input after successive phase replacements.
        results.append((value, replacements))
    return tuple(results)


def _calculate_matrix_batch(calculate, gradients, states, configs, steps, coefficient, destinations):
    """Stack and scatter inside the native graph; each destination has its own owner."""
    import torch

    packed = {name: torch.stack([state[name] for state in states]) for name in states[0]}
    (direction, changes), = calculate((torch.stack(gradients),), (packed,), (configs[0],),
                                      (steps[0],), coefficient, None)
    for index, (target, state_targets) in enumerate(destinations):
        target.copy_(direction[index])
        for output, change in zip(state_targets, changes):
            output.copy_(change[index])
    return destinations


def _segments(count, chunks):
    """Place each admitted chunk at its first member; preserve intervening scalar order."""
    members = {index for chunk in chunks for index in chunk}
    leaders = {chunk[0]: chunk for chunk in chunks}
    ordinary = []
    for index in range(count):
        if index in leaders:
            if ordinary:
                yield tuple(ordinary), False
                ordinary.clear()
            yield leaders[index], True
        elif index not in members:
            ordinary.append(index)
    if ordinary:
        yield tuple(ordinary), False


class CompiledOptimizerMath:
    """One prepared calculation, without store, master or publication ownership.

    The caller bounds/caches instances by ``optimizer_math_signature`` and its
    execution boundary and admitted matrix chunks. Native calls write private
    candidate buffers and preserve each member's mathematical shape.
    """

    def __init__(self, specifications: Sequence[tuple[Any, OptimizerPlan, Any]], *,
                 mode: str, compile_options: Mapping[str, Any], shared_artifact: bool = False,
                 matrix_batches: tuple[tuple[int, ...], ...] = ()) -> None:
        if type(shared_artifact) is not bool:
            raise TypeError("shared_artifact must be a bool")
        specifications = tuple(specifications)
        self.signature = optimizer_math_signature(specifications, mode=mode)
        self.mode = mode
        self.algorithms = tuple(item[0] for item in specifications)
        self.plans = tuple(item[1] for item in specifications)
        self._config_types = tuple(type(item[2]) for item in specifications)
        self._dynamic = tuple(item[9] for item in self.signature[1])
        self._schemas = tuple(_config_schema(kind, dynamic)
                              for kind, dynamic in zip(self._config_types, self._dynamic))
        self._static = tuple(dict(zip(schema[1], item[10]))
                             for schema, item in zip(self._schemas, self.signature[1]))
        self.artifact_signature = (mode, tuple(
            ((type(algorithm).__module__, type(algorithm).__qualname__), algorithm.kind, algorithm.recipe,
             algorithm.plan_generation, plan.signature, (type(config).__module__, type(config).__qualname__),
             dynamic, tuple(static.items()))
            for (algorithm, plan, config), dynamic, static in zip(specifications, self._dynamic, self._static)))
        self._phases = tuple(
            plan.phases[plan.cpu_offload_boundary:] if mode == "finish" else
            plan.phases[:plan.cpu_offload_boundary] if mode == "prepare" and plan.has_cpu_transform else plan.phases
            for plan in self.plans
        )
        self._intervals: tuple[Any, ...] | None = None
        self.shared_artifact = shared_artifact
        self._compile_options = prepare_compile_options(compile_options)
        self._calculation = partial(_calculate, self.algorithms, self.plans, self._phases, mode)
        self.matrix_batches = matrix_batches
        self._segments = ()
        self._matrix_batch_bytes = 0
        self._leaders = {}
        self._call = None
        if matrix_batches:
            if shared_artifact or mode not in ("update", "finish"):
                raise ValueError("Matrix batching requires independent update or finish calculations")
            self._prepare_segments(specifications)
        elif not shared_artifact:
            self._call = compile_callable(self._calculation, self._compile_options)

    def _prepare_segments(self, specifications):
        count = len(specifications)
        seen = set()
        for chunk in self.matrix_batches:
            if (len(chunk) < 2 or any(type(i) is not int or not 0 <= i < count for i in chunk)
                    or tuple(sorted(set(chunk))) != chunk or seen.intersection(chunk)):
                raise ValueError("Invalid compiled optimizer matrix batch members")
            seen.update(chunk)
            first = chunk[0]
            self._leaders.update(dict.fromkeys(chunk[1:], first))
            algorithm, plan, config = specifications[first]
            builtin = builtin_calculation(config.kind)
            if (builtin is None or algorithm is not builtin.algorithm or not builtin.matches()
                    or not algorithm.eager_matrix_batch_bytes_per_element(config)
                    or any(self.algorithms[i] is not algorithm or self.plans[i].signature != plan.signature
                           for i in chunk)):
                raise ValueError("Matrix batches require matching built-in independent matrix calculations")
            # A minimal budget reproduces the admitted partition. It also
            # guards a prepared calculation used directly with changed inputs.
            size = len(chunk) * math.prod(plan.parameter_shape) * algorithm.eager_matrix_batch_bytes_per_element(config)
            self._matrix_batch_bytes = max(self._matrix_batch_bytes, size)

        segments, kernels = [], {}
        for indices, batched in _segments(count, self.matrix_batches):
            if batched:
                first = indices[0]
                key = self.signature[1][first], len(indices)
                if key not in kernels:
                    algorithm, plan, config = specifications[first]
                    packed = algorithm.plan((len(indices), *plan.parameter_shape), config)
                    phases = partial(_calculate, (algorithm,), (packed,), (self._phases[first],), self.mode)
                    kernels[key] = compile_callable(partial(_calculate_matrix_batch, phases), self._compile_options)
                kernel = kernels[key]
            else:
                phases = partial(_calculate, tuple(self.algorithms[i] for i in indices),
                                 tuple(self.plans[i] for i in indices), tuple(self._phases[i] for i in indices), self.mode)
                kernel = compile_callable(phases, self._compile_options)
            segments.append((indices, kernel))
        self._segments = tuple(segments)

    def export_artifact(self, gradients: Sequence[Any], states: Sequence[Mapping[str, Any]],
                        configs: Sequence[Any], steps: Sequence[int], coefficient: Any = 1.0,
                        destinations: Sequence[tuple[Any, Mapping[str, Any]]] | None = None) -> bytes:
        """Compile one declared input variant without retaining or writing inputs.

        The native backend traces fake inputs preserving the sample's alias and
        layout metadata. Actual warmup/validation uses caller-owned setup scratch,
        after loading, outside the ordinary optimizer update path.
        """
        import torch
        from ...runtime.backends.compilation import compile_artifact

        if not self.shared_artifact:
            raise RuntimeError("Artifact export requires a shared optimizer calculation")
        arguments = self._arguments(gradients, states, configs, steps, coefficient, destinations)
        with torch.no_grad():
            return compile_artifact(self._calculation, arguments, self._compile_options)

    def load_artifact(self, artifact: bytes) -> None:
        """Install the owner's executable; a native guard miss must not recompile."""
        from ...runtime.backends.compilation import load_compile_artifact

        if not self.shared_artifact:
            raise RuntimeError("Artifact loading requires a shared optimizer calculation")
        self._call = load_compile_artifact(artifact)

    def __call__(self, gradients: Sequence[Any], states: Sequence[Mapping[str, Any]],
                 configs: Sequence[Any], steps: Sequence[int], coefficient: Any = 1.0,
                 destinations: Sequence[tuple[Any, Mapping[str, Any]]] | None = None) -> tuple[Any, ...]:
        if self.matrix_batches:
            requests = tuple(zip(gradients, states, configs, steps, strict=True))
            chunks = matrix_batch_chunks(requests, self.mode, coefficient, destinations, self._matrix_batch_bytes)
            if chunks != self.matrix_batches:
                raise RuntimeError("Optimizer matrix batch operands changed; rebuild its calculation group")
        return self.run_admitted(gradients, states, configs, steps, coefficient, destinations)

    def run_admitted(self, gradients, states, configs, steps, coefficient=1.0, destinations=None):
        """Execute after this invocation's matrix partition has been checked.

        The store uses this entry after selecting its cached specialization
        from the same live operands. All tensor/schema/alias checks still run.
        """
        import torch

        if not self.matrix_batches and self._call is None:
            raise RuntimeError("Shared optimizer calculation has no loaded owner artifact")
        private = (self.matrix_batches and type(destinations) is list and len(destinations) == len(gradients)
                   and all(target is None for target in destinations))
        arguments = self._arguments(gradients, states, configs, steps, coefficient, None if private else destinations)
        with torch.no_grad():
            if self.matrix_batches:
                calculated = self._run_segments(arguments, destinations)
            else:
                calculated = self._call(*arguments)
        if not isinstance(calculated, tuple) or len(calculated) != len(self.algorithms):
            raise ValueError("Compiled optimizer returned an invalid group result")
        result = tuple((direction, dict(zip(plan.state_names, values)))
                       for plan, (direction, values) in zip(self.plans, calculated))
        device = gradients[0].device
        for algorithm, plan, phases, (direction, replacements) in zip(self.algorithms, self.plans, self._phases, result):
            output_dtype = phases[-1].output_dtype if phases else "float32"
            algorithm._check_payload(direction, plan.parameter_shape, output_dtype, "direction")
            if direction.device != device or any(value.device != device for value in replacements.values()):
                raise ValueError("Compiled optimizer output changed its calculation device")
            if self.mode == "finish":
                if replacements:
                    raise ValueError("Optimizer continuation returned state")
            else:
                algorithm._validate_state(replacements, plan)
        return result if destinations is None else tuple(destinations)

    def _run_segments(self, arguments, destinations):
        import torch

        gradients, states, configs, steps, coefficient, outputs = arguments
        results = [None] * len(gradients)
        for indices, kernel in self._segments:
            if outputs is None:
                # TP scatter/retirement owns separate buffers. Publish their
                # references before submitting copies, including on failure.
                targets = []
                for i in indices:
                    dtype = getattr(torch, self._phases[i][-1].output_dtype)
                    direction = torch.empty_like(gradients[i], dtype=dtype)
                    state = {name: torch.empty_like(value) for name, value in states[i].items()}
                    if destinations is not None:
                        destinations[i] = direction, state
                    targets.append((direction, tuple(state[name] for name in self.plans[i].state_names)
                                    if self.mode != "finish" else ()))
            else:
                targets = [outputs[i] for i in indices]
            # Separate native calls bound the lifetime of stacks and BMM
            # temporaries even when the backend schedules operations freely.
            args = tuple(tuple(values[i] for i in indices) for values in (gradients, states, configs, steps))
            for i, result in zip(indices, kernel(*args, coefficient, tuple(targets)), strict=True):
                results[i] = result
        return tuple(results)

    def _arguments(self, gradients: Sequence[Any], states: Sequence[Mapping[str, Any]],
                   configs: Sequence[Any], steps: Sequence[int], coefficient: Any,
                   destinations: Sequence[tuple[Any, Mapping[str, Any]]] | None) -> tuple[Any, ...]:
        import torch

        count = len(self.algorithms)
        if any(len(values) != count for values in (gradients, states, configs, steps)):
            raise ValueError("Compiled optimizer inputs differ from the prepared group")
        specs = tuple(zip(self.algorithms, self.plans, configs))
        if optimizer_math_signature(specs, mode=self.mode) != self.signature:
            raise RuntimeError("Compiled optimizer structure changed; rebuild its calculation group")
        if any(type(step) is not int or step < 1 for step in steps):
            raise ValueError("Optimizer step numbering starts at one")
        coefficient_input = coefficient if isinstance(coefficient, torch.Tensor) else None
        if not isinstance(coefficient, torch.Tensor):
            if (type(coefficient) not in (int, float) or not math.isfinite(coefficient) or coefficient < 0):
                raise ValueError("Gradient coefficient must be finite and nonnegative")
            coefficient = torch.tensor(coefficient, dtype=torch.float64, device="cpu")
        elif coefficient.ndim != 0 or not coefficient.is_floating_point():
            raise ValueError("Gradient coefficient must be a floating scalar tensor")
        if any(not isinstance(value, torch.Tensor) for value in gradients):
            raise TypeError("Compiled optimizer gradients must be tensors")
        device = gradients[0].device
        if coefficient.device.type != "cpu" and coefficient.device != device:
            raise ValueError("Gradient coefficient is on another device")
        for algorithm, plan, phases, value, state in zip(self.algorithms, self.plans, self._phases, gradients, states):
            if not isinstance(value, torch.Tensor) or value.layout != torch.strided or value.device != device:
                raise ValueError("Compiled optimizer group requires dense gradients on one device")
            if tuple(value.shape) != plan.parameter_shape or not value.is_floating_point():
                raise ValueError("Compiled optimizer gradient differs from its planned matrix shape")
            if self.mode == "finish":
                algorithm._check_payload(value, plan.parameter_shape, phases[0].input_dtype, "continuation")
                if state:
                    raise ValueError("Optimizer continuation must be state-free")
            else:
                algorithm._validate_state(state, plan)
            if any(tensor.device != device for tensor in state.values()):
                raise ValueError("Compiled optimizer states must share their gradient device")
        outputs = None
        if destinations is not None:
            if len(destinations) != count:
                raise ValueError("Compiled optimizer destinations differ from the prepared group")
            outputs = []
            for algorithm, plan, phases, (target, state) in zip(self.algorithms, self.plans, self._phases, destinations):
                algorithm._check_payload(target, plan.parameter_shape,
                                         phases[-1].output_dtype if phases else "float32", "destination")
                if self.mode == "finish":
                    if state:
                        raise ValueError("Optimizer continuation destinations must be state-free")
                else:
                    algorithm._validate_state(state, plan)
                tensors = (target, *state.values())
                if any(value.device != device or not value.is_contiguous() for value in tensors):
                    raise ValueError("Optimizer destinations must be contiguous on the calculation device")
                outputs.append((target, tuple(state[name] for name in plan.state_names)
                                if self.mode != "finish" else ()))
            self._check_destinations(gradients, states, destinations, coefficient_input)
            outputs = tuple(outputs)
        math_configs, math_steps = [], []
        for i, (config, dynamic, static, step) in enumerate(zip(configs, self._dynamic, self._static, steps)):
            if i in self._leaders:
                # Admission established equal effective settings and update
                # counts. Only one set of current scalar inputs enters the BMM.
                leader = self._leaders[i]
                math_configs.append(math_configs[leader])
                math_steps.append(math_steps[leader])
            else:
                values = {name: torch.tensor(getattr(config, name), dtype=torch.float64, device="cpu")
                          for name in dynamic}
                math_configs.append(dict(static, **values))
                math_steps.append(torch.tensor(step, dtype=torch.int64, device="cpu"))
        return (tuple(gradients), tuple(dict(state) for state in states), tuple(math_configs),
                tuple(math_steps), coefficient, outputs)

    def _check_destinations(self, gradients: Sequence[Any], states: Sequence[Mapping[str, Any]],
                            destinations: Sequence[tuple[Any, Mapping[str, Any]]], coefficient: Any) -> None:
        # Cache only the most recent address geometry, never tensors or storage.
        # Reused slots avoid sorting, while every call checks current addresses.
        current = candidate_intervals(gradients, states, destinations, coefficient)
        if current == self._intervals:
            return
        if not disjoint_candidates(current):
            raise ValueError("Optimizer candidate destinations must not overlap inputs or one another")
        self._intervals = current


__all__ = ("CompiledOptimizerMath", "optimizer_math_signature")
