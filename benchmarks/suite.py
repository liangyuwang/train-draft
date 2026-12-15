"""Run independent comparisons and keep each trial's evidence, including failures."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess

from tierweave.benchmarking import format_report, run_benchmark

from .catalog import open_case


def source_metadata(root: Path):
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(root), *args], stderr=subprocess.DEVNULL, text=True)
    try:
        revision = git("rev-parse", "HEAD").strip()
        dirty = bool(git("status", "--porcelain").strip())
    except (OSError, subprocess.CalledProcessError):
        revision = dirty = None
    return {"revision": revision, "dirty": dirty}


def evaluate(comparisons, *, seeds, device, warmup, repeats, source, official=False):
    """Run each sweep point against its own freshly prepared, equally seeded baseline."""
    rows = []
    for seed in seeds:
        for point in comparisons:
            with open_case(point.workload, device=device, seed=seed,
                           candidates=point.candidates, **point.arguments) as (case, candidates):
                conditions = {**case.conditions, **source, "experiment": point.name, "workload_id": point.workload}
                case = replace(case, conditions=conditions)
                report = run_benchmark(case, candidates, warmup=warmup, repeats=repeats,
                                       verify_timed=official)
            rows.append((point.label, report))
    return rows


def suite_result(rows, *, policy, provenance, output_format):
    def passed(report):
        return (report.results[0].status == "reference"
                and any(item.status == "passed" for item in report.results[1:])
                and all(item.status in {"passed", "not_applicable", "unavailable"} for item in report.results[1:]))

    ok = bool(rows) and all(passed(report) for _, report in rows)
    if output_format == "text":
        blocks = [f"{policy}  {'PASS' if ok else 'FAIL'}"]
        for label, report in rows:
            blocks.append(f"{label}  seed {report.conditions['seed']}\n{format_report(report)}")
        return ok, "\n\n".join(blocks)
    return ok, {"schema_version": 1, "policy": policy, "passed": ok, **provenance,
                "reports": [{"label": label, **report.to_dict()} for label, report in rows]}
