"""Caller-owned bindings between data-only experiments and trusted case factories."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, ContextManager, Iterable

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


class BenchmarkRegistry:
    """Explicit, per-caller workload registry. Manifest fields never select Python imports."""

    def __init__(self):
        self._bindings: dict[str, _Binding] = {}

    def register(self, workload: str, factory: Callable, *,
                 validate: Callable[[BenchmarkPoint], None] | None = None,
                 candidates: Iterable[str] | None = None) -> None:
        """Bind factory(point, *, seed, device). Only validate runs during discovery.

        Supply candidate names to allow "registered" and restrict explicitly selected
        implementations. The baseline is excluded automatically from discovery.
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
        self._bindings[workload] = _Binding(factory, validate, names)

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

    def resolve(self, path: str | Path, *, name: str | None = None, overrides=None) -> tuple[BenchmarkPoint, ...]:
        """Validate the whole file before selecting experiments or opening resources."""
        text = Path(path).read_text(encoding="utf-8")
        definitions = parse_manifest(text, name=name, overrides=overrides)
        points = []
        for spec in definitions:
            try:
                group = self._expand(spec)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path} [{spec.name}] {error}") from error
            if name is None or name == spec.name:
                points.extend(group)
        if not points:
            raise ValueError(f"Unknown benchmark {name!r} in {path}")
        return tuple(points)

    def _build(self, point: BenchmarkPoint, *, seed: int, device: str):
        return self._bindings[point.definition.workload].factory(point, seed=seed, device=device)
