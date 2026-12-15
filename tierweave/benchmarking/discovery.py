"""Bind declared module comparisons to the runner without importing a model or backend."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol

from .modules import ModuleSource, activation_shape, local_module_case
from .registry import BenchmarkPoint, BenchmarkRegistry
from .runner import BenchmarkCase
from .schema import Scalar, _identifier


class _Declaration(Protocol):
    """Configuration supplied by the operation owner. Only inputs contains code."""

    name: str
    workload: str
    reference: str
    reference_kind: str
    local_candidates: tuple[str, ...]
    modes: tuple[str, ...]
    reference_modes: tuple[str, ...]
    shape_fields: tuple[str, ...]
    defaults: Mapping[str, Scalar]
    inputs: Callable[..., Mapping[str, Any]]


@dataclass(frozen=True)
class ModuleBenchmark:
    """One comparison and its local and registered modules, including any registered reference."""

    source: ModuleSource
    kind: str
    operation: str
    declaration: _Declaration
    candidates: tuple[str, ...]

    @property
    def workload(self) -> str:
        return self.declaration.workload

    @property
    def reference(self) -> str:
        return self.declaration.reference

    def default_experiment(self) -> dict[str, Any]:
        """Return a fresh manifest entry containing only scalar settings and identifiers."""
        return {"name": self.declaration.name, "workload": self.workload, "baseline": self.reference,
                "parameters": dict(self.declaration.defaults), "candidates": "registered"}

    def case(self, *, shape: tuple[int, int, int] | None = None, dtype: str | None = None,
             mode: str | None = None, seed: int = 2026, device: str = "cpu",
             rtol: float | None = None, atol: float | None = None, reference_dtype: str | None = None,
             performance_baseline: str | None = None, **options) -> BenchmarkCase:
        """Configure operands from the owner's defaults, without allocating tensors."""
        if performance_baseline is not None and performance_baseline not in (self.reference, *self.candidates):
            raise ValueError(f"Unknown performance baseline {performance_baseline!r}")
        return self._configure(shape, dtype, mode, options, seed=seed, device=device, rtol=rtol, atol=atol,
                               reference_dtype=reference_dtype, performance_baseline=performance_baseline)

    def reference_outputs(self, inputs, weights: Mapping[str, Any], *, output_gradient=None,
                          dtype: str = "float32", mode: str | None = None, **options) -> dict[str, Any]:
        """Evaluate complete logical operands on CPU, independently of a candidate's physical layout.

        Pass the full history for causal decode. Only the final token is returned.
        For training pass the full output gradient before any rank-local slicing.
        """
        import torch

        if dtype not in ("float32", "float64"):
            raise ValueError("Logical reference dtype must be float32 or float64")
        if type(inputs) not in (torch.Tensor, torch.nn.Parameter) or inputs.ndim not in (2, 3):
            raise ValueError("Expected complete [B, T, H] activations or [B, T] token indices")
        if mode is None:
            mode = "training" if output_gradient is not None else "prefill"
        if mode not in self.declaration.reference_modes:
            raise ValueError(f"{self.workload} reference requires one of {self.declaration.reference_modes}")
        shape = tuple(inputs.shape)
        if inputs.ndim == 2:
            shape = (*shape, options.pop("hidden_size", self.declaration.defaults["hidden_size"]))
            if inputs.dtype in (torch.int32, torch.int64):
                options.setdefault("index_dtype", "int32" if inputs.dtype == torch.int32 else "int64")
        # A full-prefix forward supplies the last causal output without mutating a cache.
        execution = "prefill" if mode == "decode" and shape[1] > 1 else mode
        case = self._configure(shape, dtype, execution, options, seed=0, device="cpu", rtol=None, atol=None,
                               logical_operands=(inputs, weights, output_gradient))
        with case.prepare(self.reference) as prepared:
            values = prepared.run()
            prepared.validate_sample(values)
            snapshot = prepared.snapshot(values)
            checks = case.compare_reference(snapshot, snapshot)
            for check in checks:
                if not check.passed:
                    raise ValueError(f"Logical reference failed independent check {check.name!r}")
        result = {check.name: value for check, value in zip(checks, snapshot, strict=True)}
        if mode == "decode":
            result["output"] = result["output"][:, -1:].clone()
        return result

    def _configure(self, shape, dtype, mode, options, *, logical_operands=None, reference_dtype=None, **settings):
        declaration = self.declaration
        defaults = dict(declaration.defaults)
        dimensions = tuple(defaults.pop(key) for key in declaration.shape_fields)
        shape = activation_shape(dimensions if shape is None else shape)
        default_dtype = defaults.pop("dtype")
        dtype = default_dtype if dtype is None else dtype
        if reference_dtype is None and dtype in ("float16", "bfloat16"):
            reference_dtype = "float32"
        default_mode = defaults.pop("mode", declaration.modes[0])
        mode = default_mode if mode is None else mode
        modes = declaration.modes if logical_operands is None else declaration.reference_modes
        if mode not in modes:
            raise ValueError(f"{self.workload} requires one of {modes}")
        defaults.update(options)
        operands = dict(declaration.inputs(shape, **defaults))
        functional = operands.get("functional")
        if declaration.reference_kind == "functional":
            if not callable(functional):
                raise ValueError(f"{self.workload} requires a functional reference")
        elif functional is not None:
            raise ValueError(f"{self.workload} cannot replace its registered reference")
        local = operands.get("local_modules", {})
        if (not isinstance(local, Mapping) or set(local) != set(declaration.local_candidates)
                or not all(callable(factory) for factory in local.values())):
            raise ValueError(f"{self.workload} requires the declared local candidate factories")
        scope = operands.pop("timing_scope") + (" forward and backward" if mode == "training" else " forward")
        scope += operands.pop("timing_suffix", "")
        return local_module_case(self.source, kind=self.kind, operation=self.operation, reference=self.reference,
                                 shape=shape, dtype=dtype, reference_dtype=reference_dtype, mode=mode,
                                 logical_operands=logical_operands, timing_scope=scope, **settings, **operands)

    def _build(self, point: BenchmarkPoint, *, seed: int, device: str) -> BenchmarkCase:
        parameters = dict(point.definition.parameters)
        performance_baseline = parameters.pop("performance_baseline", None)
        reference_dtype = parameters.pop("reference_dtype", None)
        if performance_baseline is not None and performance_baseline not in (
                self.reference, *point.definition.candidates):
            raise ValueError("performance_baseline must be one of the selected implementations")
        defaults = self.declaration.defaults
        if parameters.keys() != defaults.keys() or any(
                type(value) is not type(defaults[key]) for key, value in parameters.items()):
            raise ValueError(f"Expected parameters matching {dict(defaults)}")
        shape = tuple(parameters.pop(key) for key in self.declaration.shape_fields)
        return self.case(shape=shape, **parameters, seed=seed, device=device,
                         performance_baseline=performance_baseline, reference_dtype=reference_dtype)

    def _validate(self, point: BenchmarkPoint) -> None:
        if point.definition.variable is not None or point.definition.baseline != self.reference:
            raise ValueError(f"{self.workload} requires baseline {self.reference!r}")
        self._build(point, seed=0, device="cpu")


def list_benchmarks(source: ModuleSource) -> tuple[ModuleBenchmark, ...]:
    """Discover comparisons from an explicit registry. No input or module factories run here."""
    families = {}
    for info in source.list_components():
        if info.benchmark is not None:
            families.setdefault((info.kind, info.operation), {})[info.name] = info

    benchmarks = {}
    names = set()
    for (kind, operation), members in families.items():
        declaration = next(iter(members.values())).benchmark
        reference = _identifier(declaration.reference)
        candidates = tuple(_identifier(name) for name in (*declaration.local_candidates, *members))
        if len(set(candidates)) != len(candidates) or reference in declaration.local_candidates:
            raise ValueError(f"Conflicting local candidate for {declaration.workload}")
        if declaration.reference_kind == "registered":
            if reference not in members or not set(declaration.reference_modes).issubset(members[reference].modes):
                raise ValueError(f"Incompatible reference {reference!r} for {declaration.workload}")
            if len(candidates) == 1:
                continue
        elif declaration.reference_kind != "functional" or reference in members:
            raise ValueError(f"Invalid functional reference {reference!r} for {declaration.workload}")
        workload = _identifier(declaration.workload)
        if workload in benchmarks:
            raise ValueError(f"Duplicate module workload {workload!r}")
        if _identifier(declaration.name) in names:
            raise ValueError(f"Duplicate module experiment {declaration.name!r}")
        names.add(declaration.name)
        if not {"dtype", *declaration.shape_fields}.issubset(declaration.defaults):
            raise ValueError(f"{workload} requires shape and dtype defaults")
        if {"shape", "device", "seed", "rtol", "atol", "reference", "reference_dtype",
                "performance_baseline", "logical_operands"}.intersection(declaration.defaults):
            raise ValueError(f"{workload} declares a reserved comparison setting")
        benchmarks[workload] = ModuleBenchmark(source, kind, operation, declaration, candidates)
    return tuple(benchmarks.values())


def get_benchmark(source: ModuleSource, workload: str) -> ModuleBenchmark:
    """Look up a declared comparison in the current registry."""
    for benchmark in list_benchmarks(source):
        if benchmark.workload == workload:
            return benchmark
    raise ValueError(f"Unknown module benchmark {workload!r}")


def register_benchmarks(registry: BenchmarkRegistry, source: ModuleSource) -> tuple[ModuleBenchmark, ...]:
    """Bind the current comparisons to a caller-owned registry and return the same snapshot."""
    benchmarks = list_benchmarks(source)
    for benchmark in benchmarks:
        registry.register(benchmark.workload, benchmark._build, validate=benchmark._validate,
                          candidates=benchmark.candidates,
                          optional_parameters={"reference_dtype": str, "performance_baseline": str})
    return benchmarks
