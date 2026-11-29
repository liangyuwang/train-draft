"""Collect/import measured FLA schedule traffic; standard library only.

No allocator sizes or shape-based traffic estimates are substituted for counters.
Use `collect --output-prefix PATH -- [profile_fla_schedule arguments]` on the GPU.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import uuid

REQUIRED_METRICS = (
    "dram__bytes_read.sum", "dram__bytes_write.sum",
    "lts__t_sectors_op_read.sum", "lts__t_sectors_op_write.sum",
)
L2_SECTOR_BYTES = 32
RANGE_PREFIX = "gdn_fla_schedule_steady"
CLI_DOC = "https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html"
SECTOR_DOC = "https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#quantities"


class TrafficError(ValueError):
    """Counter data cannot support a complete, scoped traffic result."""


def discover_metrics(query_text):
    """Require exact available counter names, never guess from a base-name match."""
    available = set(re.findall(r"[A-Za-z][A-Za-z0-9_]*__[A-Za-z0-9_.]+", query_text))
    missing = sorted(set(REQUIRED_METRICS) - available)
    if missing:
        raise TrafficError("Required counters unavailable in ncu --query-metrics: " + ", ".join(missing))
    return list(REQUIRED_METRICS)


def _number(text):
    text = text.strip()
    # Commas are only valid thousands separators, never a decimal-comma locale.
    pattern = r"[+]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
    if not re.fullmatch(pattern, text):
        raise TrafficError("Invalid/nonfinite/negative counter value: " + repr(text))
    try:
        value = Decimal(text.replace(",", ""))
    except InvalidOperation as exc:
        raise TrafficError("Invalid counter value: " + repr(text)) from exc
    if not value.is_finite() or value < 0 or value.adjusted() > 308:
        raise TrafficError("Counter values must be finite, nonnegative and within the JSON numeric range")
    return value


def _base_value(value, unit, metric):
    dimension = "sector" if metric.startswith("lts__") else "byte"
    normalized = unit.strip().lower().replace(" ", "")
    aliases = {"b": "byte", "bytes": "byte", "sectors": "sector"}
    normalized = aliases.get(normalized, normalized)
    prefixes = {"": 1, "k": 1000, "m": 1000**2, "g": 1000**3, "t": 1000**4,
                "ki": 1024, "mi": 1024**2, "gi": 1024**3, "ti": 1024**4}
    for prefix, factor in prefixes.items():
        variants = {prefix + dimension, prefix + dimension + "s"}
        if dimension == "byte":
            variants.add(prefix + "b")
        if normalized in variants:
            return _number(value) * factor
    raise TrafficError("Unsupported unit %r for %s (expected %s count, not rate)" % (unit, metric, dimension))


def _json_number(value):
    if value == value.to_integral_value():
        return int(value)
    result = float(value)
    if result == float("inf"):
        raise TrafficError("Counter exceeds JSON finite numeric range")
    return result


def parse_ncu_csv(text):
    """Parse ncu `--page raw --csv` metric rows, fail closed on incomplete data.

    IDs identify kernel invocations, not kernel names. Repeated CSV headers and
    profiler preamble are accepted; duplicate metrics for an invocation are not.
    This low-level parser does not establish which NVTX range was collected.
    Use import_collection() to verify collector provenance and file digests.
    """
    header = None
    invocations = {}
    units = {metric: set() for metric in REQUIRED_METRICS}
    reader = csv.reader(io.StringIO(text.lstrip("\ufeff")), strict=True)
    required_columns = {"ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value"}
    try:
        for line_no, row in enumerate(reader, 1):
            if not row or not any(cell.strip() for cell in row):
                continue
            if any("==ERROR==" in cell for cell in row):
                raise TrafficError("Profiler error in CSV at line %d" % line_no)
            if row[0].strip().startswith(("==PROF==", "==WARNING==")):
                continue
            stripped = [cell.strip() for cell in row]
            if required_columns.issubset(stripped):
                if len(set(stripped)) != len(stripped):
                    raise TrafficError("Duplicate CSV column names")
                header = stripped
                continue
            if header is None:
                # A non-CSV preamble is acceptable, an incompatible CSV table is not.
                if len(row) > 1:
                    raise TrafficError("Expected long-form raw CSV metric header; unsupported table at line %d" % line_no)
                continue
            if len(row) != len(header):
                raise TrafficError("Malformed/truncated metric row at line %d" % line_no)
            item = dict(zip(header, stripped))
            if not item["ID"] or not item["Kernel Name"] or not item["Metric Name"]:
                raise TrafficError("Missing kernel invocation identity or metric at line %d" % line_no)
            identity = tuple(item.get(name, "") for name in ("Process ID", "Device", "Context", "Stream", "ID"))
            entry = invocations.setdefault(identity, {"identity": dict(zip(
                ("process_id", "device", "context", "stream", "id"), identity)),
                "kernel": item["Kernel Name"], "metrics": {}})
            if entry["kernel"] != item["Kernel Name"]:
                raise TrafficError("Conflicting kernel names for one invocation ID")
            metric = item["Metric Name"]
            if metric not in REQUIRED_METRICS:
                continue
            if metric in entry["metrics"]:
                raise TrafficError("Duplicate counter %s for invocation %s; do not concatenate replay passes/reports" % (metric, identity))
            entry["metrics"][metric] = _base_value(item["Metric Value"], item["Metric Unit"], metric)
            units[metric].add(item["Metric Unit"])
    except csv.Error as exc:
        raise TrafficError("Invalid CSV: " + str(exc)) from exc
    if not invocations:
        raise TrafficError("No kernel invocations/counters found; verify NVTX filtering and profiler completion")
    totals = {metric: Decimal(0) for metric in REQUIRED_METRICS}
    kernels = []
    for entry in invocations.values():
        missing = sorted(set(REQUIRED_METRICS) - set(entry["metrics"]))
        if missing:
            raise TrafficError("Incomplete invocation %s: missing %s" % (entry["identity"], ", ".join(missing)))
        for metric, value in entry["metrics"].items():
            totals[metric] += value
        kernels.append(dict(entry, metrics={name: _json_number(value) for name, value in entry["metrics"].items()}))
    read, write, l2read, l2write = (totals[name] for name in REQUIRED_METRICS)
    return {
        "kind": "measured_kernel_counter_totals", "scope_verified": False,
        "kernel_invocations": len(kernels), "counter_rows": len(kernels) * len(REQUIRED_METRICS),
        "dram_read_bytes": _json_number(read), "dram_write_bytes": _json_number(write),
        "dram_read_write_bytes": _json_number(read + write),
        "l2_read_sectors": _json_number(l2read), "l2_write_sectors": _json_number(l2write),
        "l2_read_bytes": _json_number(l2read * L2_SECTOR_BYTES),
        "l2_write_bytes": _json_number(l2write * L2_SECTOR_BYTES),
        "l2_read_write_bytes": _json_number((l2read + l2write) * L2_SECTOR_BYTES),
        "l2_sector_bytes": L2_SECTOR_BYTES,
        "counter_input_units": {key: sorted(value) for key, value in units.items()},
        "counters_in_base_units": {key: _json_number(value) for key, value in totals.items()},
        "kernels": kernels,
        "limitations": ["Kernel-attributed traffic only; does not include unprofiled setup or standalone copy-engine transfers.",
                        "L2 read/write sector traffic is not unique bytes, allocated memory, or a cache-residency guarantee.",
                        "Read/write metrics do not claim to include every L2 operation class (e.g. atomic-specific counters).",
                        "Replay perturbs execution/cache behavior; compare repeated runs and use the unprofiled benchmark for latency."],
        "sector_definition_source": SECTOR_DOC,
    }


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def build_ncu_command(ncu, python, output_prefix, profiler_args, metrics, run_id):
    """Return argv, never shell code. Discovery is required before collection."""
    if tuple(metrics) != REQUIRED_METRICS:
        raise TrafficError("All four discovered metrics are required")
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise TrafficError("run_id must be a 32-character lowercase hexadecimal identifier")
    if any(arg.split("=", 1)[0] in ("--report", "--run-id") for arg in profiler_args):
        raise TrafficError("Collector owns --report and --run-id; omit these from profiler arguments")
    prefix = str(output_prefix)
    range_name = RANGE_PREFIX + "_" + run_id
    return [str(ncu), "--config-file", "off", "--target-processes", "application-only",
            "--cache-control", "none", "--clock-control", "none", "--replay-mode", "application",
            "--app-replay-mode", "strict", "--nvtx", "--nvtx-push-pop-scope", "process",
            "--nvtx-include", range_name + "/",
            "--metrics", ",".join(metrics), "--csv", "--page", "raw", "--print-units", "base",
            "--log-file", prefix + ".csv", "--export", prefix + ".ncu-rep",
            str(python), "-m", "shared_gdn_cuda.torch.profile_fla_schedule", *profiler_args,
            "--run-id", run_id, "--report", prefix + ".profile.json"]


def import_collection(manifest_path):
    """Import one successful collector run; stale/swapped data fail digest checks."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "collected" or manifest.get("ncu_exit_code") != 0:
        raise TrafficError("Collection did not complete successfully")
    files = manifest["files"]
    for name in ("csv", "profile"):
        if _sha(files[name]) != manifest["sha256"][name]:
            raise TrafficError("%s digest differs from the completed collection" % name)
    profile = json.loads(Path(files["profile"]).read_text())
    expected_range = RANGE_PREFIX + "_" + manifest["run_id"]
    if (profile.get("status") != "ok" or profile.get("gpu_executed") is not True or
            profile.get("run_id") != manifest["run_id"] or
            profile.get("nvtx_range") != expected_range or profile.get("steady_samples") != 1):
        raise TrafficError("Profiler metadata does not identify the successful single-sample NVTX run")
    argv = manifest["ncu_argv"]
    for flag, expected in (("--nvtx-include", expected_range + "/"), ("--cache-control", "none"),
                           ("--replay-mode", "application"), ("--app-replay-mode", "strict"),
                           ("--nvtx-push-pop-scope", "process")):
        if argv.count(flag) != 1 or argv[argv.index(flag) + 1] != expected:
            raise TrafficError("Collection command does not preserve the declared NVTX/replay contract")
    traffic = parse_ncu_csv(Path(files["csv"]).read_text())
    traffic.update(scope_verified=True, scope="one warmed NVTX sample, all selected kernel invocations",
                   nvtx_range=expected_range)
    return {"schema_version": 1, "status": "ok", "profile": profile, "traffic": traffic,
            "collection": manifest, "manifest_path": str(manifest_path.resolve())}


def _run_checked(argv):
    result = subprocess.run(argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    if result.returncode:
        raise TrafficError("Command failed (%d): %s\n%s" % (result.returncode, shlex.join(argv), result.stderr or result.stdout))
    return result.stdout + result.stderr



def workload_role(workload):
    """Classify order effects without confusing a one-window control with evidence."""
    length, window = workload.get("length"), workload.get("window_size")
    count = (length + window - 1) // window if length and window else None
    loops = workload.get("config", {}).get("loops")
    degenerate = count is None or count <= 1 or loops is None or loops <= 1
    return {"case_role": "unknown" if count is None else
            "single_window_control" if count <= 1 else "multi_window_experiment",
            "window_count": count, "order_effect_degenerate": degenerate,
            "schedule_order_evidence_eligible": not degenerate}


def _benchmark_measurement(row):
    keys = ("host_ms_median", "host_ms_min", "host_ms_max", "event_ms_median",
            "resident_allocated_bytes", "resident_reserved_bytes", "peak_allocated_bytes",
            "peak_reserved_bytes", "incremental_peak_allocated_bytes", "accuracy_scope",
            "accuracy_passed", "full_vjp_passed", "timing_classification")
    return {key: row.get(key) for key in keys}


def benchmark_profile_jobs(report, *, loops=None, phases=None, schedules=None):
    """Plan qualified rows and retain every selected missing/failed row explicitly.

    A case that failed before producing any result is not silently dropped. It
    cannot supply counters, and prevents the selected sweep being called complete.
    """
    if report.get("experiment") != "same_official_fla_bf16_shared_weight_schedule":
        raise TrafficError("Not an official-FLA scheduling benchmark report")
    status = report.get("status")
    if status is not None and status not in ("passed", "failed"):
        raise TrafficError("Benchmark must be finished (passed or failed), not " + str(status))
    if report.get("schema_version", 1) >= 2 and status not in ("passed", "failed"):
        raise TrafficError("Schema 2 benchmark is missing its finished status; partial reports cannot establish coverage")
    if not report.get("source") or not report.get("runtime"):
        raise TrafficError("Benchmark report lacks source/runtime identity (possibly unavailable)")
    jobs, skipped = [], []
    for case_index, case in enumerate(report.get("cases", [])):
        workload = case["workload"]
        if loops is not None and workload["config"]["loops"] not in loops:
            continue
        if not case.get("results"):
            skipped.append({"case_index": case_index, "result_index": None,
                            "workload": workload, **workload_role(workload),
                            "status": "skipped_case_without_results", "traffic": None,
                            "reason": case.get("error", "Benchmark produced no phase results")})
            continue
        for row_index, row in enumerate(case["results"]):
            if phases is not None and row["phase"] not in phases:
                continue
            if schedules is not None and row["schedule"] not in schedules:
                continue
            identity = {"source": report["source"], "runtime": report["runtime"], "workload": workload,
                        "schedule": row["schedule"], "checkpoint_mode": row["checkpoint_mode"], "phase": row["phase"]}
            key = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
            job = {"case_index": case_index, "result_index": row_index, "identity": identity, "key": key,
                   **workload_role(workload), "benchmark": _benchmark_measurement(row)}
            if (row.get("status") != "measured" or row.get("accuracy_passed") is not True
                    or row.get("measurement_complete") is False):
                skipped.append(dict(job, status="skipped_accuracy_or_unmeasured", traffic=None,
                                    reason=row.get("error", row.get("status", "accuracy not qualified"))))
            else:
                jobs.append(job)
    return jobs, skipped


def sweep_comparisons(rows):
    """Join qualified unprofiled latency/capacity with independently measured traffic.

    Rows only become measured after exact source/runtime/workload matching. Ratios
    remain null when either side is absent; zero traffic denominator stays null.
    The matched one-window or one-loop comparison is explicitly a control.
    """
    index = {(r["case_index"], r["identity"]["schedule"], r["identity"]["checkpoint_mode"],
              r["identity"]["phase"]): r for r in rows if "identity" in r}
    result = []
    def ratio(a, b):
        return a / b if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b > 0 else None
    for (case, schedule, checkpoint, phase), candidate in index.items():
        if schedule != "window_major":
            continue
        for baseline, effect in (("loop_major", "total_windowing_and_order_effect"),
                                 ("loop_major_windowed", "matched_window_order_effect")):
            other = index.get((case, baseline, checkpoint, phase))
            measured = candidate["status"] == "measured" and other is not None and other["status"] == "measured"
            row = {"case_index": case, "workload": candidate["identity"]["workload"],
                   **workload_role(candidate["identity"]["workload"]),
                   "candidate": schedule, "baseline": baseline, "checkpoint_mode": checkpoint,
                   "phase": phase, "effect": effect, "status": "measured" if measured else "incomplete",
                   "candidate_key": candidate["key"], "baseline_key": other["key"] if other else None,
                   "speedup_host": None, "speedup_event": None, "peak_allocated_saving_bytes": None,
                   "traffic_ratios_baseline_over_candidate": None, "traffic_savings_bytes": None}
            # L=1 still changes granularity vs full sequence, but not window order.
            row["comparison_order_effect_degenerate"] = row["order_effect_degenerate"]
            if measured:
                a, b = other["benchmark"], candidate["benchmark"]
                row["speedup_host"] = ratio(a.get("host_ms_median"), b.get("host_ms_median"))
                row["speedup_event"] = ratio(a.get("event_ms_median"), b.get("event_ms_median"))
                if a.get("peak_allocated_bytes") is not None and b.get("peak_allocated_bytes") is not None:
                    row["peak_allocated_saving_bytes"] = a["peak_allocated_bytes"] - b["peak_allocated_bytes"]
                traffic_fields = ("dram_read_bytes", "dram_write_bytes", "dram_read_write_bytes",
                                  "l2_read_bytes", "l2_write_bytes", "l2_read_write_bytes")
                row["traffic_ratios_baseline_over_candidate"] = {key: ratio(other["traffic"][key], candidate["traffic"][key])
                                                                  for key in traffic_fields}
                row["traffic_savings_bytes"] = {key: other["traffic"][key] - candidate["traffic"][key] for key in traffic_fields}
                row["traffic_note"] = "Independent warmed Nsight replay; do not interpret as identical cache states to latency samples"
            result.append(row)
    return result


def sweep_coverage(rows, *, require_primary=False):
    """Expose skipped primary measurements, including failed cases without rows."""
    def workload(row):
        return row.get("identity", {}).get("workload", row.get("workload", {}))
    primary = [r for r in rows if workload(r).get("length") == 8192 and workload(r).get("window_size") == 2048]
    measured = [r for r in rows if r.get("status") == "measured"]
    skipped = [r for r in rows if r.get("status") != "measured"]
    primary_loops = sorted({workload(r).get("config", {}).get("loops") for r in primary})
    primary_measured_loops = sorted({workload(r).get("config", {}).get("loops") for r in primary if r.get("status") == "measured"})
    missing = [n for n in (1, 4, 16) if n not in primary_measured_loops]
    primary_failed = [r for r in primary if r.get("status") != "measured"]
    primary_complete = not missing and not primary_failed
    return {"selected_rows": len(rows), "measured_rows": len(measured), "unmeasured_rows": len(skipped),
            "selected_grid_complete": bool(rows) and not skipped,
            "primary_definition": "N=8192,W=2048,loops=1/4/16; every selected phase/schedule/checkpoint must be measured",
            "primary_loop_counts_present": primary_loops, "primary_loop_counts_measured": primary_measured_loops,
            "primary_loop_counts_missing_measurement": missing,
            "primary_unmeasured_rows": len(primary_failed), "primary_complete": primary_complete,
            "require_primary": require_primary,
            "passed": bool(rows) and not skipped and (primary_complete or not require_primary)}


def validate_profile_identity(profile, job):
    expected = job["identity"]
    actual = {"source": profile.get("source_identity"), "runtime": profile.get("runtime"),
              "workload": profile.get("workload"), "schedule": profile.get("schedule"),
              "checkpoint_mode": profile.get("checkpoint"), "phase": profile.get("phase")}
    mismatches = [name for name in expected if expected[name] != actual[name]]
    if mismatches:
        raise TrafficError("Profile identity differs from benchmark: " + ", ".join(mismatches))


def _sweep(args):
    from .fla_schedule_experiment import source_identity
    benchmark = json.loads(args.benchmark_report.read_text())
    jobs, skipped = benchmark_profile_jobs(benchmark, loops=args.loops, phases=args.phases, schedules=args.schedules)
    if benchmark["source"] != source_identity():
        raise TrafficError("Current experiment source differs from benchmark; rerun the benchmark before collecting traffic")
    output_dir = args.output_dir.resolve()
    summary_path = output_dir / "traffic_summary.json"
    if summary_path.exists():
        raise TrafficError("traffic_summary.json already exists; use a new output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"schema_version": 2, "status": "running", "benchmark_report": str(args.benchmark_report.resolve()),
               "benchmark_sha256": _sha(args.benchmark_report), "rows": skipped, "selected_jobs": len(jobs),
               "contract": "Counters attach only after full source/runtime/workload/schedule/phase/checkpoint identity match; no inferred traffic"}
    _write_json(summary_path, summary)
    device = benchmark["runtime"]["device"]
    match = re.fullmatch(r"cuda:([0-9]+)", device)
    if not match:
        raise TrafficError("Benchmark must record an explicit CUDA ordinal, e.g. cuda:0")
    warmup = args.warmup if args.warmup is not None else max(1, benchmark.get("args", {}).get("warmup", 3))
    if warmup < 1:
        raise TrafficError("Profiling warmup must be >=1")
    for ordinal, job in enumerate(jobs):
        identity = job["identity"]
        workload, cfg = identity["workload"], identity["workload"]["config"]
        name = "L%d_B%d_N%d_W%d_%s_%s_%s_%s" % (cfg["loops"], workload["batch_size"], workload["length"],
                 workload["window_size"], identity["schedule"], identity["checkpoint_mode"], identity["phase"], job["key"][:12])
        prefix = output_dir / name
        profile_args = ["--schedule", identity["schedule"], "--checkpoint", identity["checkpoint_mode"],
                        "--phase", identity["phase"], "--warmup", str(warmup),
                        "--gradient-policy", workload.get("gradient_policy", "bf16")]
        for option, value in (("loops", cfg["loops"]), ("dim", cfg["dim"]), ("heads", cfg["heads"]),
                              ("key-dim", cfg["key_dim"]), ("value-dim", cfg["value_dim"]), ("conv-size", cfg["conv_size"]),
                              ("batch-size", workload["batch_size"]), ("length", workload["length"]),
                              ("window-size", workload["window_size"]), ("chunk-size", workload["chunk_size"]), ("seed", workload["seed"])):
            profile_args += ["--" + option, str(value)]
        command = [sys.executable, "-m", "shared_gdn_cuda.torch.fla_schedule_traffic", "collect", "--ncu", args.ncu,
                   "--python", sys.executable, "--device-index", match.group(1), "--output-prefix", str(prefix), "--", *profile_args]
        print("[%d/%d] %s" % (ordinal + 1, len(jobs), name), flush=True)
        row = dict(job, command=command, status="failed", traffic=None)
        completed = subprocess.run(command)
        row["collector_exit_code"] = completed.returncode
        if completed.returncode == 2:
            row.update(status="unavailable", reason="Nsight Compute unavailable; no counters measured")
        elif completed.returncode:
            row["reason"] = "Collection failed; inspect per-case collection/profile reports"
        else:
            try:
                report = import_collection(str(prefix) + ".collection.json")
                validate_profile_identity(report["profile"], job)
                row.update(status="measured", traffic_report=str(prefix) + ".traffic.json",
                           traffic={name: report["traffic"][name] for name in (
                               "kernel_invocations", "dram_read_bytes", "dram_write_bytes", "dram_read_write_bytes",
                               "l2_read_sectors", "l2_write_sectors", "l2_read_bytes", "l2_write_bytes", "l2_read_write_bytes")})
            except (TrafficError, OSError, ValueError, KeyError) as exc:
                row.update(status="failed_identity_or_import", reason=str(exc))
        summary["rows"].append(row)
        summary["comparisons"] = sweep_comparisons(summary["rows"])
        summary["coverage"] = sweep_coverage(summary["rows"], require_primary=getattr(args, "require_primary", False))
        _write_json(summary_path, summary)
    summary["comparisons"] = sweep_comparisons(summary["rows"])
    summary["coverage"] = sweep_coverage(summary["rows"], require_primary=getattr(args, "require_primary", False))
    summary["status"] = "complete" if summary["coverage"]["passed"] else "incomplete"
    summary["measured_cases"] = summary["coverage"]["measured_rows"]
    _write_json(summary_path, summary)
    print(json.dumps({"status": summary["status"], "report": str(summary_path), "measured_cases": summary["measured_cases"]}))
    return 0 if summary["coverage"]["passed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    collect = commands.add_parser("collect", help="discover counters and profile exactly one steady sample; installs nothing")
    collect.add_argument("--ncu", default="ncu")
    collect.add_argument("--python", default=sys.executable)
    collect.add_argument("--output-prefix", type=Path, required=True)
    collect.add_argument("--device-index", type=int, default=0, help="visible CUDA ordinal; also selects profiler --device")
    collect.add_argument("--emit-only", action="store_true", help="query counters and print argv, do not launch a profile")
    collect.add_argument("profile_args", nargs=argparse.REMAINDER)
    sweep = commands.add_parser("collect-sweep", help="profile matching accuracy-qualified benchmark rows; never infer traffic")
    sweep.add_argument("--benchmark-report", type=Path, required=True)
    sweep.add_argument("--output-dir", type=Path, required=True)
    sweep.add_argument("--ncu", default="ncu")
    sweep.add_argument("--warmup", type=int)
    sweep.add_argument("--require-primary", action="store_true", help="require measured N=8192,W=2048 rows for all loops=1/4/16; controls alone cannot pass")
    sweep.add_argument("--loops", type=int, nargs="+")
    sweep.add_argument("--phases", choices=("prefill", "backward", "forward_backward"), nargs="+")
    sweep.add_argument("--schedules", choices=("loop_major", "loop_major_windowed", "window_major"), nargs="+")
    imp = commands.add_parser("import", help="revalidate/reimport an existing successful collection")
    imp.add_argument("--manifest", type=Path, required=True)
    imp.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "collect-sweep":
            return _sweep(args)
        if args.action == "import":
            result = import_collection(args.manifest)
            args.report.parent.mkdir(parents=True, exist_ok=True)
            _write_json(args.report, result)
            print(json.dumps({"status": "ok", "report": str(args.report), "traffic": result["traffic"]}, indent=2))
            return 0
        ncu = shutil.which(args.ncu)
        if ncu is None:
            print(json.dumps({"status": "unavailable", "reason": "Nsight Compute is not installed/on PATH; nothing installed.",
                              "traffic_measured": False}))
            return 2
        if args.device_index < 0:
            raise TrafficError("device-index must be nonnegative")
        profiler_args = list(args.profile_args)
        if profiler_args[:1] == ["--"]:
            profiler_args.pop(0)
        if any(arg.split("=", 1)[0] == "--device" for arg in profiler_args):
            raise TrafficError("Use collector --device-index instead of profiler --device")
        profiler_args += ["--device", "cuda:%d" % args.device_index]
        query_argv = [ncu, "--config-file", "off", "--query-metrics", "--query-metrics-mode", "all", "--devices", str(args.device_index)]
        query = _run_checked(query_argv)
        metrics = discover_metrics(query)
        version = _run_checked([ncu, "--version"])
        prefix = args.output_prefix.resolve()
        run_id = uuid.uuid4().hex
        ncu_argv = build_ncu_command(ncu, args.python, prefix, profiler_args, metrics, run_id)
        if args.emit_only:
            print(json.dumps({"status": "command_only", "traffic_measured": False, "argv": ncu_argv,
                              "shell_command": shlex.join(ncu_argv), "ncu_version": version,
                              "note": "Run collect without --emit-only to record provenance and import measured traffic."}, indent=2))
            return 0
        files = {name: str(prefix) + suffix for name, suffix in
                 (("csv", ".csv"), ("profile", ".profile.json"), ("ncu_report", ".ncu-rep"),
                  ("manifest", ".collection.json"), ("traffic", ".traffic.json"))}
        if any(Path(path).exists() for path in files.values()):
            raise TrafficError("Output files already exist; choose a new prefix to avoid mixing runs")
        prefix.parent.mkdir(parents=True, exist_ok=True)
        manifest = {"schema_version": 1, "status": "collecting", "run_id": run_id,
                    "ncu_argv": ncu_argv, "query_argv": query_argv, "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
                    "metrics": metrics, "ncu_version": version.strip(), "files": files,
                    "counter_scope": "NVTX-filtered kernel invocations; setup and copy-engine transfers excluded",
                    "documentation": CLI_DOC}
        _write_json(files["manifest"], manifest)
        completed = subprocess.run(ncu_argv)  # argv only; never invoke a shell.
        manifest.update(ncu_exit_code=completed.returncode, status="failed")
        if completed.returncode == 0 and all(Path(files[name]).is_file() for name in ("csv", "profile")):
            manifest.update(status="collected", sha256={name: _sha(files[name]) for name in ("csv", "profile")})
        _write_json(files["manifest"], manifest)
        if manifest["status"] != "collected":
            raise TrafficError("Nsight collection failed/incomplete; see " + files["manifest"])
        result = import_collection(files["manifest"])
        _write_json(files["traffic"], result)
        summary = {key: result["traffic"][key] for key in ("kernel_invocations", "dram_read_bytes", "dram_write_bytes",
                                                          "l2_read_bytes", "l2_write_bytes")}
        print(json.dumps({"status": "ok", "report": files["traffic"], "traffic": summary}, indent=2))
        return 0
    except (TrafficError, OSError, ValueError, KeyError, TypeError, IndexError, subprocess.TimeoutExpired) as exc:
        print(json.dumps({"status": "error", "traffic_measured": False, "reason": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
