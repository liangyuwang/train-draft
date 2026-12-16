"""Bind comparisons to registered algorithms using their state and phase plans.

Algorithms supply equations, initial state and implementation constraints.
Extend this shared executor only for protocols common to complete updates.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import math

from ...core.comparison import logical_bandwidth, parameter_rate
from .base import Optimizer
from .catalog import registered_algorithms
from .contracts import OptimizerBenchmark
from .norms import STATISTICS_BENCHMARK
from .registry import _declarations, independent_optimizer_commit


def list_tensor_benchmarks() -> tuple[OptimizerBenchmark, ...]:
    """Bind declarations to the exact registered algorithms without loading PyTorch."""
    items = []
    for algorithm in registered_algorithms():
        execution = _Execution(algorithm)
        for item in _declarations(algorithm):
            items.append(replace(item, inputs=partial(item.inputs, execution)))
    return (*items, STATISTICS_BENCHMARK)


@dataclass(frozen=True)
class _Execution:
    algorithm: Optimizer

    def independent_commit(self):
        return independent_optimizer_commit(self.algorithm.kind)

    def geometry(self, matrices, rows, columns, dtype, step, unit_shape, coefficient):
        if any(type(n) is not int or n < 1 for n in (matrices, rows, columns, step)):
            raise ValueError("matrices, rows, columns and step must be positive integers")
        if dtype not in ("float32", "bfloat16"):
            raise ValueError("Optimizer gradients require float32 or bfloat16")
        if type(coefficient) not in (int, float) or not math.isfinite(coefficient) or not 0 <= coefficient <= 1:
            raise ValueError("Expected a clipping coefficient between zero and one")
        if unit_shape is None:
            unit_shape = (rows, columns)
        if not isinstance(unit_shape, tuple) or any(type(n) is not int or n < 1 for n in unit_shape):
            raise ValueError("unit_shape must be a tuple of positive dimensions")
        return (matrices, *unit_shape)

    def direction(self, *, config, calculate, equation, initial, matrices, rows, columns, dtype, step,
                  compile_backend, rtol, atol, unit_shape=None, coefficient=1.0, matrix_batch_bytes=0,
                  reference_exclusion=None):
        """Compare complete optimizer units from one immutable, already resolved configuration."""
        shape = self.geometry(matrices, rows, columns, dtype, step, unit_shape, coefficient)
        unit_shape = shape[1:]
        if compile_backend not in ("off", "eager", "inductor"):
            raise ValueError("compile_backend must be off, eager or inductor")
        if type(matrix_batch_bytes) is not int or matrix_batch_bytes < 0:
            raise ValueError("Expected a nonnegative matrix_batch_bytes budget")
        algorithm = self.algorithm
        plan = algorithm.plan(unit_shape, config)
        states = {spec.name: (matrices, *spec.shape) for spec in plan.states}
        if {"direction", "gradient"}.intersection(states):
            raise ValueError("Optimizer state names conflict with gradient or direction")

        def operands(torch, generator):
            def draw():
                return torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-1, 1, generator=generator)

            return {"gradient": draw().to(getattr(torch, dtype)), **initial(draw(), config, step)}

        def evaluate(function, values, precision):
            gradient = values["gradient"].to(precision) * coefficient
            state = {k: values[k].to(precision) for k in states}
            direction, updated = function(gradient, state, config, step)
            return {"direction": direction, **updated}

        def prepare(name, values):
            from .eager import eager_optimizer_math

            try:
                plan.validate_execution(values["gradient"].device.type)
            except ValueError as error:
                return str(error)
            gradients = values["gradient"].unbind()
            inputs = tuple({key: values[key][i] for key in states} for i in range(matrices))
            requests = tuple((g, state, config, step) for g, state in zip(gradients, inputs, strict=True))
            if name == "eager":
                return lambda: tuple(eager_optimizer_math(requests, "update", coefficient, None, 0))
            if name == "split":
                if not plan.has_cpu_transform:
                    return "This optimizer has no separate continuation"

                def split():
                    results = []
                    for gradient, state, _, _ in requests:
                        scaled = algorithm.scale_gradient(gradient, coefficient)
                        payload, updated = algorithm.prepare(scaled, state, config, step)
                        results.append((algorithm.finish(payload, config, step), updated))
                    return tuple(results)

                return split
            if name in ("compiled", "compiled_matrix_batch"):
                import torch

                if compile_backend == "off":
                    return "Set compile_backend to opt into local phase compilation"
                if step >= 2**63:
                    return "Compiled optimizer steps must fit in a signed int64 tensor"
                if algorithm.compile_dynamic_fields(config) is None:
                    return "This optimizer has not opted into phase compilation"
                if not callable(getattr(torch, "compile", None)):
                    return "Compiled optimizer phases require torch.compile"

            def compiled(chunks=(), destinations=None):
                from .compiled import CompiledOptimizerMath

                calculation = CompiledOptimizerMath(
                    ((algorithm, plan, config),) * matrices, mode="update", matrix_batches=chunks,
                    compile_options={"backend": compile_backend, "fullgraph": True, "dynamic": False},
                )
                run = partial(calculation, gradients, inputs, (config,) * matrices, (step,) * matrices,
                              coefficient, destinations)
                # torch.compile specializes on the first invocation, even with zero requested warmups.
                run()
                return run

            if name == "compiled":
                return compiled()
            if name in ("matrix_batch", "compiled_matrix_batch"):
                return _matrix_batch(requests, coefficient, matrix_batch_bytes,
                                     compiled if name == "compiled_matrix_batch" else None)
            raise ValueError(f"Unknown update implementation {name!r}")

        def observe(result, device):
            import torch

            if len(result) != matrices or any(state.keys() != states.keys() for _, state in result):
                raise ValueError("Optimizer result count or state fields differ from the declared group")
            # Stacking promotes mixed dtypes, so check each unit before grouping its observables.
            for direction, state in result:
                for key, value in (("direction", direction), *state.items()):
                    expected = unit_shape if key == "direction" else states[key][1:]
                    if (type(value) is not torch.Tensor or value.layout != torch.strided
                            or value.dtype != torch.float32 or value.shape != expected or value.device != device):
                        raise ValueError(f"Invalid optimizer tensor for {key}, expected FP32 {expected} on {device}")
            return {"direction": torch.stack([d for d, _ in result]),
                    **{k: torch.stack([state[k] for _, state in result]) for k in states}}

        count = math.prod(shape)
        gradient_size = 4 if dtype == "float32" else 2
        nbytes = count * (gradient_size + 4) + 8 * sum(math.prod(size) for size in states.values())
        return dict(
            operands=operands, input_shapes={"gradient": (shape, dtype),
                                             **{k: (size, "float32") for k, size in states.items()}},
            outputs={"direction": shape, **states}, reference=partial(evaluate, calculate),
            formula=partial(evaluate, equation), prepare=prepare, observe=observe, rtol=rtol, atol=atol,
            reference_exclusion=reference_exclusion,
            metrics=(parameter_rate(count), logical_bandwidth(
                nbytes, "Input gradients and FP32 directions once, optimizer state read and written once")),
            conditions={"recipe": algorithm.recipe, "unit_shape": list(unit_shape), "coefficient": coefficient,
                        "gradient_dtype": dtype, "state_dtype": "float32", "step": step},
            timing_scope="local gradient scaling, update directions and candidate states for complete units, "
                         "excluding setup, master writes, communication and publication",
        )


def _matrix_batch(requests, coefficient, budget, compiled):
    import torch
    from .eager import eager_optimizer_math
    from .matrix_batch import matrix_batch_chunks

    destinations = tuple((torch.empty_like(g, dtype=torch.float32),
                          {k: torch.empty_like(v) for k, v in state.items()}) for g, state, _, _ in requests)
    chunks = matrix_batch_chunks(requests, "update", coefficient, destinations, budget)
    if not chunks:
        return "No independent matrices admitted under the current precision, dispatch and byte budget"

    def reset():
        for direction, state in destinations:
            direction.fill_(torch.nan)
            for value in state.values():
                value.fill_(torch.nan)

    def run():
        results = tuple(eager_optimizer_math(requests, "update", coefficient, destinations, budget))
        # Eager fallback returns fresh results. Only admitted chunks write the prepared destinations.
        for chunk in chunks:
            if results[chunk[0]] is not destinations[chunk[0]]:
                raise RuntimeError("Optimizer matrix batch is no longer eligible")
        return results

    return (run if compiled is None else compiled(chunks, destinations)), reset
