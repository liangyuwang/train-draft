"""Prepared pure optimizer phases over one already-admitted execution group.

State chooses the group and owns candidate/commit lifetimes. This module keeps
only algorithms and tensor-free phase/configuration schemas. Current gradients,
states, controls and update counts are explicit inputs, never captured values.
"""
from __future__ import annotations

from collections import namedtuple
from dataclasses import fields
from functools import lru_cache
import math
from typing import Any, Mapping, Sequence

from ...runtime.backends.module import compile_callable
from .base import Optimizer
from .contracts import OptimizerPlan


_MODES = frozenset({"update", "prepare", "finish"})


@lru_cache(maxsize=32)
def _config_schema(config_type: type, dynamic: tuple[str, ...]) -> tuple[Any, ...]:
    names = tuple(field.name for field in fields(config_type))
    if len(set(dynamic)) != len(dynamic) or any(name not in names for name in dynamic):
        raise ValueError("Compiled optimizer scalar fields differ from its configuration schema")
    return names, tuple(name for name in names if name not in dynamic), namedtuple("OptimizerMathConfig", names)


def _implementation(method: Any) -> Any:
    return getattr(method, "__func__", method)


def _static_metadata(value: Any) -> bool:
    return type(value) in (str, bool, int, float) or (
        type(value) is tuple and all(_static_metadata(item) for item in value))


def optimizer_math_signature(specifications: Sequence[tuple[Any, OptimizerPlan, Any]], *, mode: str) -> tuple[Any, ...]:
    """Small metadata key; excludes floating runtime values and update counts."""
    if mode not in _MODES:
        raise ValueError("Optimizer compilation mode must be update, prepare or finish")
    result = []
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
        _, static, _ = _config_schema(type(config), dynamic)
        values = tuple(getattr(config, name) for name in static)
        if any(not _static_metadata(value) for value in values):
            raise TypeError("Compiled optimizer static settings must be immutable metadata")
        if any(type(getattr(config, name)) not in (int, float) for name in dynamic):
            raise TypeError("Compiled optimizer dynamic settings must be numeric scalars")
        if mode == "finish" and not plan.has_cpu_transform:
            raise ValueError("Optimizer has no declared CPU-offload continuation")
        if plan.algorithm != algorithm.kind or plan.recipe != algorithm.recipe:
            raise ValueError("Compiled optimizer plan belongs to another algorithm")
        result.append((id(algorithm), algorithm.kind, algorithm.recipe, algorithm.plan_generation,
                       (_implementation(algorithm.execute_phase), _implementation(algorithm._check_payload),
                        _implementation(algorithm._device_key)), _implementation(algorithm.scale_gradient),
                       _implementation(algorithm.compile_dynamic_fields), plan.signature,
                       type(config), dynamic, values))
    if not result:
        raise ValueError("Compiled optimizer groups must not be empty")
    return mode, tuple(result)


class CompiledOptimizerMath:
    """One prepared calculation, without store, master or publication ownership.

    The caller bounds/caches instances by ``optimizer_math_signature`` and its
    execution boundary. Group members retain their own phase and matrix shapes;
    no parameter concatenation or scheduling boundary merge is performed.
    """

    def __init__(self, specifications: Sequence[tuple[Any, OptimizerPlan, Any]], *,
                 mode: str, compile_options: Mapping[str, Any]) -> None:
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
        self._phases = tuple(
            plan.phases[plan.cpu_offload_boundary:] if mode == "finish" else
            plan.phases[:plan.cpu_offload_boundary] if mode == "prepare" and plan.has_cpu_transform else plan.phases
            for plan in self.plans
        )
        algorithms, plans, phases = self.algorithms, self.plans, self._phases
        self._intervals: tuple[Any, ...] | None = None

        def calculate(gradients, states, configs, steps, coefficient, destinations):
            results = []
            for index, algorithm in enumerate(algorithms):
                value = gradients[index]
                if mode != "finish":
                    value = algorithm.scale_gradient(value, coefficient)
                current = dict(states[index])
                shape, plan = tuple(value.shape), plans[index]
                for phase in phases[index]:
                    algorithm._check_payload(value, shape, phase.input_dtype, phase.name)
                    device = algorithm._device_key(value)
                    if device[0] not in phase.supported_devices:
                        raise ValueError("Optimizer phase does not support its calculation device")
                    inputs = current if phase.reads_state else {}
                    if any(algorithm._device_key(tensor) != device for tensor in inputs.values()):
                        raise ValueError("Optimizer phase state is on another device")
                    value, changes = algorithm.execute_phase(phase.name, value, inputs, configs[index], steps[index])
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
                # Tensor tuples avoid Dynamo reconstructing a returned dictionary
                # as an alias of its input after successive phase replacements.
                results.append((value, replacements))
            return tuple(results)

        self._call = compile_callable(calculate, compile_options)

    def __call__(self, gradients: Sequence[Any], states: Sequence[Mapping[str, Any]],
                 configs: Sequence[Any], steps: Sequence[int], coefficient: Any = 1.0,
                 destinations: Sequence[tuple[Any, Mapping[str, Any]]] | None = None) -> tuple[Any, ...]:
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
        math_configs = []
        for config, schema, dynamic, static in zip(configs, self._schemas, self._dynamic, self._static):
            values = {name: torch.tensor(getattr(config, name), dtype=torch.float64, device="cpu") for name in dynamic}
            math_configs.append(schema[2](**static, **values))
        with torch.no_grad():
            calculated = self._call(tuple(gradients), tuple(dict(state) for state in states), tuple(math_configs),
                                    tuple(torch.tensor(step, dtype=torch.int64, device="cpu") for step in steps), coefficient, outputs)
        if not isinstance(calculated, tuple) or len(calculated) != count:
            raise ValueError("Compiled optimizer returned an invalid group result")
        result = tuple((direction, dict(zip(plan.state_names, values)))
                       for plan, (direction, values) in zip(self.plans, calculated))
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

    def _check_destinations(self, gradients: Sequence[Any], states: Sequence[Mapping[str, Any]],
                            destinations: Sequence[tuple[Any, Mapping[str, Any]]], coefficient: Any) -> None:
        # Cache only the most recent address geometry, never tensors or storage.
        # Reused slots avoid sorting, while every call checks current addresses.
        intervals = []
        inputs = (*gradients, *(value for state in states for value in state.values()),
                  *((coefficient,) if coefficient is not None and coefficient.device == gradients[0].device else ()))
        outputs = tuple(value for target, state in destinations for value in (target, *state.values()))
        for writing, tensors in ((False, inputs), (True, outputs)):
            for value in tensors:
                if value.numel():
                    start = value.data_ptr()
                    span = 1 + sum((size - 1) * stride for size, stride in zip(value.shape, value.stride()))
                    intervals.append((start, start + span * value.element_size(), writing))
        current = tuple(intervals)
        if current == self._intervals:
            return
        read_end = write_end = 0
        for start, end, writing in sorted(intervals):
            if start < write_end or (writing and start < read_end):
                raise ValueError("Optimizer candidate destinations must not overlap inputs or one another")
            if writing:
                write_end = max(write_end, end)
            else:
                read_end = max(read_end, end)
        self._intervals = current


__all__ = ("CompiledOptimizerMath", "optimizer_math_signature")
