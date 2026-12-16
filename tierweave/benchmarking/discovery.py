"""Bind owner-declared comparisons to the runner without importing a model or backend."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Callable, Mapping, Protocol

from .groups import group_case, logical_group_outputs
from .modules import ModuleSource, activation_shape, local_module_case
from .projection import project_parameters, project_reference
from .registry import BenchmarkPoint, BenchmarkRegistry
from .runner import BenchmarkCase
from .schema import Scalar, _identifier
from .tensors import tensor_case
from .backends.torch import validate_device


class _Declaration(Protocol):
    """Configuration supplied by the operation owner. Only inputs contains code."""

    name: str
    workload: str
    reference: str
    defaults: Mapping[str, Scalar]
    inputs: Callable[..., Mapping[str, Any]]


class _ModuleDeclaration(_Declaration, Protocol):
    reference_kind: str
    local_candidates: tuple[str, ...]
    modes: tuple[str, ...]
    reference_modes: tuple[str, ...]
    shape_fields: tuple[str, ...]


class _TensorDeclaration(_Declaration, Protocol):
    operation: str
    candidates: tuple[str, ...]


class _TensorSource(Protocol):
    def list_tensor_benchmarks(self) -> tuple[_TensorDeclaration, ...]: ...


class _GroupSource(Protocol):
    def list_group_benchmarks(self) -> tuple[_TensorDeclaration, ...]: ...


class _Comparison:
    declaration: _Declaration
    distributed = False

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
        return self._from_parameters(parameters, seed=seed, device=device,
                                     performance_baseline=performance_baseline, reference_dtype=reference_dtype)

    def _validate(self, point: BenchmarkPoint) -> None:
        if point.definition.variable is not None or point.definition.baseline != self.reference:
            raise ValueError(f"{self.workload} requires baseline {self.reference!r}")
        self._build(point, seed=0, device="cpu")


@dataclass(frozen=True)
class ModuleBenchmark(_Comparison):
    """One comparison and its local and registered modules, including any registered reference."""

    project_parameters = staticmethod(project_parameters)
    project_reference = staticmethod(project_reference)

    source: ModuleSource
    kind: str
    operation: str
    declaration: _ModuleDeclaration
    candidates: tuple[str, ...]

    def _from_parameters(self, parameters, **settings):
        shape = tuple(parameters.pop(key) for key in self.declaration.shape_fields)
        return self.case(shape=shape, **parameters, **settings)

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


@dataclass(frozen=True)
class _NamedComparison(_Comparison):

    declaration: _TensorDeclaration

    @property
    def operation(self) -> str:
        return self.declaration.operation

    @property
    def candidates(self) -> tuple[str, ...]:
        return self.declaration.candidates

    def _from_parameters(self, parameters, **settings):
        return self.case(**parameters, **settings)


@dataclass(frozen=True)
class TensorBenchmark(_NamedComparison):
    """A named tensor calculation with independently checked logical results."""

    def case(self, *, seed: int = 2026, device: str = "cpu", reference_dtype: str | None = None,
             performance_baseline: str | None = None, **options) -> BenchmarkCase:
        """Configure a local comparison without loading a tensor backend."""
        return self._configure(options, seed, device, reference_dtype, performance_baseline)

    def _configure(self, options, seed, device, reference_dtype, performance_baseline, logical_operands=None):
        if performance_baseline is not None and performance_baseline not in (self.reference, *self.candidates):
            raise ValueError(f"Unknown performance baseline {performance_baseline!r}")
        parameters = {**self.declaration.defaults, **options}
        setup = dict(self.declaration.inputs(**parameters))
        setup["conditions"] = {**parameters, **setup["conditions"]}
        precision = "float64" if reference_dtype is None else reference_dtype
        return tensor_case(operation=self.operation, baseline=self.reference, candidates=self.candidates,
                           seed=seed, device=device, reference_dtype=precision,
                           performance_baseline=performance_baseline, logical_operands=logical_operands, **setup)

    def reference_outputs(self, values: Mapping[str, Any], *, reference_dtype: str = "float64", **options):
        """Check complete caller-owned tensors on CPU, returning detached named results."""
        if not isinstance(values, Mapping):
            raise TypeError("Expected a mapping of logical operands")
        case = self._configure(options, 0, "cpu", reference_dtype, None, values)
        with case.prepare_reference() as prepared:
            prepared.before_each()
            sample = prepared.run()
            prepared.validate_sample(sample)
            snapshot = prepared.snapshot(sample)
            for check in case.compare_reference(snapshot, snapshot):
                if not check.passed:
                    raise ValueError(f"Logical reference failed independent check {check.name!r}")
        return snapshot


@dataclass(frozen=True)
class GroupBenchmark(_NamedComparison):
    """A comparison over an explicitly initialized, caller-owned group."""

    distributed = True

    def _setup(self, seed, precision, options):
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if precision not in ("float32", "float64"):
            raise ValueError("reference_dtype must be float32 or float64")
        return self.declaration.inputs(**{**self.declaration.defaults, **options})

    def case(self, *, seed: int = 2026, device: str = "cpu", reference_dtype: str | None = None,
             performance_baseline: str | None = None, process_group=None, **options) -> BenchmarkCase:
        """Borrow the given group or WORLD during measurement. Construction is metadata-only."""
        validate_device(device)
        if performance_baseline is not None and performance_baseline not in (self.reference, *self.candidates):
            raise ValueError(f"Unknown performance baseline {performance_baseline!r}")
        precision = "float64" if reference_dtype is None else reference_dtype
        setup = self._setup(seed, precision, options)
        return group_case(operation=self.operation, baseline=self.reference, candidates=self.candidates,
                          seed=seed, device=device, reference_dtype=precision, process_group=process_group,
                          performance_baseline=performance_baseline, **setup)

    def reference_outputs(self, *, rank: int = 0, size: int = 2, seed: int = 2026,
                          reference_dtype: str = "float64", **options) -> dict[str, Any]:
        """Evaluate one logical group rank's results on CPU without a process group."""
        if type(size) is not int or size < 2 or type(rank) is not int or not 0 <= rank < size:
            raise ValueError("Expected a group-local rank in a group of at least two participants")
        setup = self._setup(seed, reference_dtype, options)
        import torch

        with torch.inference_mode(False), torch.no_grad(), torch.autocast("cpu", enabled=False):
            trial = setup["prepare"]("reference", None, torch.device("cpu"), rank, size, reference_dtype, seed)
            return logical_group_outputs(trial, reference_dtype)


@dataclass(frozen=True)
class PreparedModuleBenchmark(_Comparison):
    """A stateful or distributed module with a separate, complete logical reference."""

    declaration: _Declaration
    logical: ModuleBenchmark
    candidates: tuple[str, ...]
    signatures: Mapping[str, Any]
    resources: Any = None

    @property
    def operation(self):
        return self.workload

    @property
    def distributed(self):
        return bool(self.declaration.backends)

    def _from_parameters(self, parameters, **settings):
        return self.case(**parameters, **settings)

    def _setup(self, options, resources, seed, precision):
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        settings = {**self.declaration.defaults, **options}
        if settings.keys() != self.declaration.defaults.keys() or any(
                type(v) is not type(self.declaration.defaults[k]) for k, v in settings.items()):
            raise ValueError(f"Expected parameters matching {dict(self.declaration.defaults)}")
        if precision is None:
            precision = "float64" if settings.get("dtype") == "float64" else "float32"
        if precision not in ("float32", "float64"):
            raise ValueError("reference_dtype must be float32 or float64")
        if settings.get("dtype") == "float64" and precision != "float64":
            raise ValueError("reference_dtype cannot be less precise than float64 inputs")
        context = self.resources if resources is None else resources
        setup = dict(self.declaration.inputs(logical=self.logical, resources=context, **settings))
        setup["conditions"] = {**settings, **setup.get("conditions", {}), "logical_reference": self.logical.workload}
        return precision, setup

    def reference_outputs(self, *, rank=0, size=None, seed=2026, reference_dtype=None, **options):
        """Check the local projection of the full reference without a process group or device runtime."""
        if size is None:
            size = 2 if self.distributed else 1
        if (type(size) is not int or (size < 2 if self.distributed else size != 1)
                or type(rank) is not int or not 0 <= rank < size):
            raise ValueError("Invalid participant index or size for this comparison")
        precision, setup = self._setup(options, None, seed, reference_dtype)
        import torch

        with torch.inference_mode(False), torch.no_grad(), torch.autocast("cpu", enabled=False):
            trial = setup["prepare"]("reference", None, torch.device("cpu"), rank, size, precision, seed)
            return logical_group_outputs(trial, precision)

    def case(self, *, device="cpu", seed=2026, process_group=None, resources=None,
             reference_dtype=None, performance_baseline=None, rtol=None, atol=None, **options):
        validate_device(device)
        if process_group is not None and not self.distributed:
            raise ValueError("A local comparison cannot accept a process group")
        if performance_baseline is not None and performance_baseline not in (self.reference, *self.candidates):
            raise ValueError(f"Unknown performance baseline {performance_baseline!r}")
        precision, setup = self._setup(options, resources, seed, reference_dtype)
        for key, value in (("rtol", rtol), ("atol", atol)):
            if value is not None:
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"{key} must be finite and nonnegative")
                setup[key] = value
        return group_case(operation=self.operation, baseline=self.reference, candidates=self.candidates,
                          seed=seed, device=device, reference_dtype=precision, process_group=process_group,
                          performance_baseline=performance_baseline, signatures=self.signatures,
                          distributed=self.distributed, backends=self.declaration.backends,
                          devices=self.declaration.devices, **setup)


Source = ModuleSource | _TensorSource | _GroupSource
Comparison = ModuleBenchmark | TensorBenchmark | GroupBenchmark | PreparedModuleBenchmark


def _module_benchmarks(source: ModuleSource):
    families, comparisons, logical = {}, {}, {}
    for info in source.list_components():
        for spec in getattr(info, "comparisons", ()):
            declaration, members = comparisons.setdefault(spec.workload, (spec, {}))
            if spec != declaration or info.name in members:
                raise ValueError(f"Conflicting component comparison for {spec.workload}")
            members[info.name] = info
        if info.benchmark is not None:
            families.setdefault((info.kind, info.operation), {})[info.name] = info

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
        workload = declaration.workload
        if not {"dtype", *declaration.shape_fields}.issubset(declaration.defaults):
            raise ValueError(f"{workload} requires shape and dtype defaults")
        entry = ModuleBenchmark(source, kind, operation, declaration, candidates)
        logical[entry.workload] = entry
        yield entry
    for spec, members in comparisons.values():
        base = logical.get(spec.logical)
        if base is None or any(member.kind != base.kind for member in members.values()):
            raise ValueError(f"Expected a matching logical reference for {spec.workload}")
        names = tuple(_identifier(name) for name in members if name != spec.reference)
        if not names or _identifier(spec.reference) == "reference" or "reference" in names:
            raise ValueError(f"Invalid implementations for {spec.workload}")
        yield PreparedModuleBenchmark(spec, base, names, {name: info.to_dict() for name, info in members.items()})


def list_benchmarks(source: Source) -> tuple[Comparison, ...]:
    """Discover comparisons from one explicit source without constructing inputs."""
    if hasattr(source, "list_group_benchmarks"):
        items = (GroupBenchmark(record) for record in source.list_group_benchmarks())
    elif hasattr(source, "list_tensor_benchmarks"):
        items = (TensorBenchmark(record) for record in source.list_tensor_benchmarks())
    else:
        items = _module_benchmarks(source)
    benchmarks = {}
    names = set()
    for item in items:
        workload = _identifier(item.workload)
        declaration = item.declaration
        if workload in benchmarks:
            raise ValueError(f"Duplicate workload {workload!r}")
        if _identifier(declaration.name) in names:
            raise ValueError(f"Duplicate experiment {declaration.name!r}")
        names.add(declaration.name)
        if isinstance(item, _NamedComparison):
            _identifier(item.operation)
            labels = tuple(_identifier(name) for name in (item.reference, *item.candidates))
            if len(labels) < 2 or len(set(labels)) != len(labels):
                raise ValueError(f"Invalid implementations for {workload}")
        if {"shape", "device", "seed", "rtol", "atol", "reference", "reference_dtype",
                "performance_baseline", "logical_operands", "process_group", "resources", "logical"
                }.intersection(declaration.defaults):
            raise ValueError(f"{workload} declares a reserved comparison setting")
        benchmarks[workload] = item
    return tuple(benchmarks.values())


def get_benchmark(source: Source, workload: str) -> Comparison:
    """Look up a declared comparison in the current registry."""
    for benchmark in list_benchmarks(source):
        if benchmark.workload == workload:
            return benchmark
    raise ValueError(f"Unknown benchmark {workload!r}")


def register_benchmarks(registry: BenchmarkRegistry, source: Source, *,
                        resources: Mapping[str, Any] | None = None) -> tuple[Comparison, ...]:
    """Bind the current comparisons to a caller-owned registry and return the same snapshot."""
    benchmarks = list_benchmarks(source)
    if resources:
        supported = {item.workload for item in benchmarks if isinstance(item, PreparedModuleBenchmark)}
        if set(resources) - supported:
            raise ValueError("Resources require a declared prepared module comparison")
        benchmarks = tuple(replace(item, resources=resources[item.workload]) if item.workload in resources else item
                           for item in benchmarks)
    for benchmark in benchmarks:
        registry.register(benchmark.workload, benchmark._build, validate=benchmark._validate,
                          candidates=benchmark.candidates, distributed=benchmark.distributed,
                          optional_parameters={"reference_dtype": str, "performance_baseline": str})
    return benchmarks
