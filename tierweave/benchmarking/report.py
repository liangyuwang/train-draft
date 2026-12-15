"""Plain-text summaries of completed benchmark comparisons."""
from __future__ import annotations

from statistics import median

from .runner import BenchmarkReport


def _milliseconds(seconds: float | None) -> str:
    return "-" if seconds is None else f"{seconds * 1000:.5g}"


def _speedup(ratio: float | None) -> str:
    if ratio is None:
        return "-"
    return f"{ratio:.3g}x" if ratio < 0.01 else f"{ratio:.2f}x"


def format_report(report: BenchmarkReport) -> str:
    """Present timings and diagnostics without changing the report's ranking rules."""
    data = report.to_dict()
    lines = [
        f"Case  {data['case']}",
        f"Mode  {report.mode}" + (" (accuracy unverified)" if report.mode == "performance" else ""),
        f"Reference  {data['reference']}    Variable  {data['variable']}"
        f"    Warmup  {data['warmup']}    Repeats  {data['repeats']}",
        f"Performance baseline  {data['performance_baseline'] or '-'}",
        f"Profile  {data['profile']}    Rounds  {report.measurement.rounds}",
        f"Timing scope  {data['timing_scope']}",
        "",
    ]
    header = ("Candidate", "Status", "Median (ms)", "p95 (ms)", "Speedup", "Failed/total")
    rows = []
    for result in data["results"]:
        checks = result["checks"]
        failed = sum(not check["passed"] for check in checks)
        rows.append((
            result["candidate"], result["status"],
            _milliseconds(result["median_seconds"]), _milliseconds(result["p95_seconds"]),
            _speedup(result["median_speedup"]),
            f"{failed}/{len(checks)}" if checks else "-",
        ))

    widths = [max(map(len, column)) for column in zip(header, *rows)]

    def aligned(row):
        return "  ".join(value.ljust(width) if index < 2 else value.rjust(width)
                         for index, (value, width) in enumerate(zip(row, widths)))

    for column in data["metric_rankings"]:
        ranks = column["ranks"]
        if column["name"] == "latency" and len(ranks) < 2:
            continue
        lines.append(f"  {column['name']} ({column['unit']}, {column['kind']}, {column['direction']} is better)"
                     f"  {column['definition']}")
        for name, value in column["values"].items():
            rank = f"  #{ranks[name]}" if name in ranks and len(ranks) > 1 else ""
            lines.append(f"    {name}  {value:.5g}{rank}")
    lines.append(aligned(header))
    for row, result in zip(rows, data["results"]):
        lines.append(aligned(row))
        stats = result["variability"]
        if stats and data["profile"] == "stable":
            cv = "-" if stats["cv"] is None else f"{stats['cv']:.2%}"
            ci = stats["median_ci95_seconds"]
            bounds = "-" if ci is None else " to ".join(map(_milliseconds, ci))
            lines.append(f"  Samples  {stats['samples']}    CV  {cv}    Median 95% CI (ms)  {bounds}")
            if any(not r["converged"] for r in result["rounds"]):
                lines.append("  Warmup hit its cap before convergence")
        if result["cuda_seconds"]:
            lines.append(f"  CUDA current stream median (ms)  {_milliseconds(median(result['cuda_seconds']))}")
        if result["reason"]:
            lines.extend(f"  Reason  {reason}" for reason in result["reason"].splitlines())
        for check in result["checks"]:
            if not check["passed"]:
                lines.append(f"  Failed check  {check['name']}  ({check['criterion']})")
        if result["peak_bytes"]:
            peaks = ", ".join(f"{scope}={size}" for scope, size in result["peak_bytes"].items())
            lines.append(f"  Peak bytes  {peaks}")
        if result["resources"]:
            resources = result["resources"]
            for rank, record in resources.get("by_rank", {None: resources}).items():
                prefix = "  " if rank is None else f"  Rank {rank}  "
                for source in ("observed", "declared", "estimated"):
                    sizes = ", ".join(f"{key}={value}" for key, value in record[source].items())
                    if sizes:
                        lines.append(f"{prefix}{source.title()} bytes  {sizes}")
                if "cuda_peak_scope" in record:
                    lines.append(f"{prefix}{record['cuda_peak_scope']}")
    return "\n".join(lines)


__all__ = ["format_report"]
