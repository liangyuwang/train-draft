"""Run caller-defined experiments without importing examples or a device backend."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

from .errors import BenchmarkNotApplicable, BenchmarkUnavailable
from .measurement import Measurement
from .registry import BenchmarkPoint, BenchmarkRegistry
from .report import format_report
from .runner import BenchmarkCase, BenchmarkReport, _validate_trials, run_benchmark


@dataclass(frozen=True)
class BenchmarkSuiteReport:
    """Per-point reports in seed and declaration order, including ineligible results."""

    reports: tuple[BenchmarkReport, ...]

    @property
    def passed(self) -> bool:
        return bool(self.reports) and all(report.passed for report in self.reports)

    def to_dict(self) -> dict:
        return {"schema_version": 1, "passed": self.passed, "reports": [
            {"label": report.conditions["label"], **report.to_dict()} for report in self.reports
        ]}

    def format_text(self) -> str:
        blocks = ["PASS" if self.passed else "FAIL"]
        for report in self.reports:
            info = report.conditions
            blocks.append(f"{info['label']}  seed {info['seed']}\n{format_report(report)}")
        return "\n\n".join(blocks)


def _run_point(point: BenchmarkPoint, registry: BenchmarkRegistry, *, seed: int, device: str,
               warmup: int, repeats: int, verify_timed: bool, suite_size: int,
               mode: str | None, implementations: tuple[str, ...] | None,
               measurement: Measurement) -> BenchmarkReport:
    spec = point.definition
    if spec.variable is None:
        comparison = {"baseline": spec.baseline, "candidates": list(spec.candidates)}
    else:
        left, right = point.settings()
        comparison = {"variable": spec.variable, "reference": left, "candidate": right}
    declared = {"seed": seed, "experiment": spec.name, "label": point.label, "workload_id": spec.workload,
                "parameters": dict(spec.parameters), "comparison": comparison}

    report = None
    with ExitStack() as stack:
        try:
            resource = registry._build(point, seed=seed, device=device)
            case = resource if isinstance(resource, BenchmarkCase) else stack.enter_context(resource)
        except (BenchmarkNotApplicable, BenchmarkUnavailable) as error:
            # A sweep's implementation names belong to the case we could not open.
            if spec.variable is None:
                reference, candidates = spec.baseline, spec.candidates
            else:
                reference, candidates = "reference", ("candidate",)
            return BenchmarkReport.excluded(
                error, case=spec.workload, reference=reference, variable=spec.variable or "implementation",
                candidates=implementations or candidates, conditions={"device": device, **declared},
                warmup=warmup, repeats=repeats, verify_timed=verify_timed, mode=mode or "both",
                measurement=measurement,
            )

        if not isinstance(case, BenchmarkCase):
            raise TypeError(f"Factory for {spec.workload!r} must provide a BenchmarkCase")
        if spec.variable is None:
            baseline = case.timed_reference or case.reference
            candidates = spec.candidates
            if mode != "performance" and case.prepare_reference is not None and case.timed_reference is not None:
                # Also check the ordinary implementation at the measured dtype.
                candidates = (baseline, *candidates)
            if spec.baseline != baseline:
                raise ValueError(f"{spec.name} requires baseline {baseline!r}")
        else:
            baseline = case.reference
            if case.variable == case.reference:
                raise ValueError("Sweep reference and candidate must have distinct names")
            candidates = (case.variable,)
        if mode == "performance":
            # Do not add a reference implementation unless it was selected
            # explicitly or the experiment requests a relative speed.
            if implementations is not None:
                if not set(implementations).issubset((baseline, *candidates)):
                    raise ValueError("Select only implementations in this experiment")
                if "performance_baseline" in spec.parameters and case.performance_baseline not in implementations:
                    raise ValueError("Select the requested performance_baseline among the implementations")
                comparison["selected"] = list(implementations)
                candidates = implementations
            elif spec.variable is not None or case.performance_baseline == baseline:
                candidates = (baseline, *candidates)
        conditions = {"device": device, **case.conditions, **declared}
        if case.participants is not None:
            # Detect unequal schedules even when one is a prefix of the other.
            conditions["suite_size"] = suite_size
        report = run_benchmark(replace(case, conditions=conditions), candidates,
                               warmup=warmup, repeats=repeats, verify_timed=verify_timed, mode=mode,
                               measurement=measurement)
    if report is None:
        raise RuntimeError(f"Workload {spec.workload!r} suppressed an execution error")
    return report


def run_manifest(path: str | Path | dict, *, registry: BenchmarkRegistry, name: str | None = None,
                 overrides=None, workloads: Iterable[str] | None = None,
                 seeds: Iterable[int] = (2026,), device: str = "cpu",
                 warmup: int = 2, repeats: int = 5, verify_timed: bool = False,
                 mode: str | None = None, implementations: Iterable[str] | None = None,
                 measurement: Measurement = Measurement()) -> BenchmarkSuiteReport:
    """Resolve a manifest file or dictionary, then construct a fresh case for each seed and point.

    The optional workloads filter selects registered IDs after full validation.
    The registered factory may return a BenchmarkCase or a context manager yielding
    one. Named comparisons must match the declared reference. For a sweep the case
    uses its own reference name and its variable as the single candidate name.
    Explicit preparation exclusions before the factory provides a case retain the
    declared comparison and block its candidates. Other points still run.
    """
    measurement.validate(mode, device)
    seeds = tuple(seeds)
    if not seeds or any(type(seed) is not int or not 0 <= seed < 2**63 for seed in seeds):
        raise ValueError("Expected at least one integer seed in [0, 2**63)")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Expected unique benchmark seeds")
    _validate_trials(warmup, repeats, verify_timed)
    if mode not in (None, "accuracy", "performance", "both") or verify_timed and mode in ("accuracy", "performance"):
        raise ValueError("Invalid benchmark mode")
    if implementations is not None:
        if isinstance(implementations, (str, bytes)) or mode != "performance" or name is None:
            raise ValueError("Selecting implementations requires a named performance experiment")
        implementations = tuple(implementations)
        if not implementations or len(set(implementations)) != len(implementations):
            raise ValueError("Expected unique implementation names")
    points = registry.resolve(path, name=name, overrides=overrides, workloads=workloads)
    return BenchmarkSuiteReport(tuple(
        _run_point(point, registry, seed=seed, device=device, warmup=warmup, repeats=repeats,
                   verify_timed=verify_timed, suite_size=len(seeds) * len(points),
                   mode=mode, implementations=implementations, measurement=measurement)
        for seed in seeds for point in points
    ))
