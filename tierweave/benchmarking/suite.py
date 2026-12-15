"""Run caller-defined experiments without importing examples or a device backend."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

from .registry import BenchmarkRegistry
from .report import format_report
from .runner import BenchmarkCase, BenchmarkReport, run_benchmark


@dataclass(frozen=True)
class BenchmarkSuiteReport:
    """Per-point reports in seed and declaration order, including ineligible results."""

    reports: tuple[BenchmarkReport, ...]

    @property
    def passed(self) -> bool:
        def passed(report):
            return (report.results[0].status == "reference"
                    and any(item.status == "passed" for item in report.results[1:])
                    and all(item.status in {"passed", "not_applicable", "unavailable"}
                            for item in report.results[1:]))
        return bool(self.reports) and all(passed(report) for report in self.reports)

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


def run_manifest(path: str | Path, *, registry: BenchmarkRegistry, name: str | None = None,
                 overrides=None, seeds: Iterable[int] = (2026,), device: str = "cpu",
                 warmup: int = 2, repeats: int = 5, verify_timed: bool = False) -> BenchmarkSuiteReport:
    """Resolve a complete manifest, then construct a fresh case for each seed and point.

    The registered factory may return a BenchmarkCase or a context manager yielding
    one. Named comparisons must match the declared reference. For a sweep the case
    uses its own reference name and its variable as the single candidate name.
    """
    seeds = tuple(seeds)
    if not seeds or any(type(seed) is not int or not 0 <= seed < 2**63 for seed in seeds):
        raise ValueError("Expected at least one integer seed in [0, 2**63)")
    points = registry.resolve(path, name=name, overrides=overrides)
    reports = []
    for seed in seeds:
        for point in points:
            spec = point.definition
            resource = registry._build(point, seed=seed, device=device)
            manager = nullcontext(resource) if isinstance(resource, BenchmarkCase) else resource
            report = None
            with manager as case:
                if not isinstance(case, BenchmarkCase):
                    raise TypeError(f"Factory for {spec.workload!r} must provide a BenchmarkCase")
                if spec.variable is None:
                    if spec.baseline != case.reference:
                        raise ValueError(f"{spec.name} requires baseline {case.reference!r}")
                    candidates = spec.candidates
                    comparison = {"baseline": spec.baseline, "candidates": list(candidates)}
                else:
                    if case.variable == case.reference:
                        raise ValueError("Sweep reference and candidate must have distinct names")
                    candidates = (case.variable,)
                    left, right = point.settings()
                    comparison = {"variable": spec.variable, "reference": left, "candidate": right}
                conditions = {"device": device, **case.conditions, "seed": seed, "experiment": spec.name,
                              "label": point.label, "workload_id": spec.workload,
                              "parameters": dict(spec.parameters), "comparison": comparison}
                report = run_benchmark(replace(case, conditions=conditions), candidates,
                                       warmup=warmup, repeats=repeats, verify_timed=verify_timed)
            if report is None:
                raise RuntimeError(f"Workload {spec.workload!r} suppressed an execution error")
            reports.append(report)
    return BenchmarkSuiteReport(tuple(reports))
