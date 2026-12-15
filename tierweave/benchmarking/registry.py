"""Caller-owned bindings between data-only experiments and trusted case factories."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, ContextManager, Iterable, Mapping

from .runner import BenchmarkCase
from .schema import BenchmarkDefinition, Scalar, _identifier, parse_manifest


@dataclass(frozen=True)
class BenchmarkPoint:
    """One named comparison or one non-baseline value of a configuration sweep."""

    definition: BenchmarkDefinition
    value: Scalar | None = None

    @property
    def label(self) -> str:
        spec = self.definition
        if spec.variable is None:
            return spec.name
        return f"{spec.name}  {spec.variable} {spec.baseline} -> {self.value}"

    def settings(self) -> tuple[dict, dict]:
        """Return fresh baseline and candidate settings for this sweep point."""
        spec = self.definition
        if spec.variable is None:
            raise ValueError("Named comparisons do not have sweep settings")
        return ({**spec.fixed, spec.variable: spec.baseline}, {**spec.fixed, spec.variable: self.value})


@dataclass(frozen=True)
class _Binding:
    factory: Callable[..., BenchmarkCase | ContextManager[BenchmarkCase]]
    validate: Callable[[BenchmarkPoint], None] | None
    candidates: tuple[str, ...] | None
    optional_parameters: Mapping[str, type]
    distributed: bool


class BenchmarkRegistry:
    """Explicit, per-caller workload registry. Manifest fields never select Python imports."""

    def __init__(self):
        self._bindings: dict[str, _Binding] = {}

    def register(self, workload: str, factory: Callable, *,
                 validate: Callable[[BenchmarkPoint], None] | None = None,
                 candidates: Iterable[str] | None = None, distributed: bool = False,
                 optional_parameters: Mapping[str, type] | None = None) -> None:
        """Bind factory(point, *, seed, device). Only validate runs during discovery.

        Supply candidate names to allow "registered" and restrict explicitly selected
        implementations. The baseline is excluded automatically from discovery.
        Declare the types of any parameters that overrides may add to this workload.
        """
        _identifier(workload)
        if workload in self._bindings:
            raise ValueError(f"Duplicate workload {workload!r}")
        if not callable(factory) or (validate is not None and not callable(validate)):
            raise TypeError("Expected a callable factory and optional callable validator")
        if isinstance(candidates, (str, bytes)):
            raise TypeError("candidates must be an iterable of names")
        names = None if candidates is None else tuple(_identifier(name) for name in candidates)
        if names is not None and (not names or len(set(names)) != len(names)):
            raise ValueError("Registered candidates must be distinct and nonempty")
        optional = {} if optional_parameters is None else dict(optional_parameters)
        for key, kind in optional.items():
            _identifier(key)
            if kind not in (str, int, bool):
                raise ValueError(f"Expected str, int or bool for optional parameter {key!r}")
        if type(distributed) is not bool:
            raise TypeError("distributed must be a bool")
        self._bindings[workload] = _Binding(factory, validate, names, optional, distributed)

    @property
    def distributed_workloads(self) -> frozenset[str]:
        return frozenset(name for name, binding in self._bindings.items() if binding.distributed)

    def _expand(self, spec: BenchmarkDefinition):
        binding = self._bindings.get(spec.workload)
        if binding is None:
            raise ValueError(f"Unknown workload {spec.workload!r}")
        if spec.variable is None:
            names = spec.candidates
            if binding.candidates is not None:
                allowed = tuple(c for c in binding.candidates if c != spec.baseline)
                if names is None:
                    names = allowed
                if not names or any(c not in allowed for c in names):
                    raise ValueError(f"{spec.workload} candidates must come from {allowed}")
            if names is None:
                raise ValueError(f"{spec.workload} has no registered candidates")
            points = (BenchmarkPoint(replace(spec, candidates=names)),)
        else:
            points = tuple(BenchmarkPoint(spec, value) for value in spec.candidates)
        if binding.validate is not None:
            for point in points:
                binding.validate(point)
        return points

    def resolve(self, path: str | Path | dict, *, name: str | None = None, overrides=None,
                workloads: Iterable[str] | None = None) -> tuple[BenchmarkPoint, ...]:
        """Validate the whole file or dictionary before selecting experiments in declaration order."""
        if isinstance(path, dict):
            document, source = path, "in-memory manifest"
        else:
            document, source = Path(path).read_text(encoding="utf-8"), str(path)
        optional = {key: binding.optional_parameters for key, binding in self._bindings.items()
                    if binding.optional_parameters}
        definitions = parse_manifest(document, name=name, overrides=overrides, optional_parameters=optional)
        points = []
        for spec in definitions:
            try:
                group = self._expand(spec)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{source} [{spec.name}] {error}") from error
            if name is None or name == spec.name:
                points.extend(group)
        if not points:
            raise ValueError(f"Unknown benchmark {name!r} in {source}")
        if workloads is not None:
            if isinstance(workloads, (str, bytes)):
                raise TypeError("workloads must be an iterable of workload identifiers")
            selected = frozenset(_identifier(key) for key in workloads)
            if not selected:
                raise ValueError("workloads must be nonempty")
            unknown = selected.difference(self._bindings)
            if unknown:
                raise ValueError(f"Unknown workloads {sorted(unknown)}")
            points = [point for point in points if point.definition.workload in selected]
            if not points:
                target = f"benchmark {name!r} in {source}" if name is not None else source
                raise ValueError(f"No matching workloads {sorted(selected)} for {target}")
        return tuple(points)

    def _build(self, point: BenchmarkPoint, *, seed: int, device: str):
        return self._bindings[point.definition.workload].factory(point, seed=seed, device=device)
