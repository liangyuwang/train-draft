"""Compare saved benchmark timings. Reports are data and never select code to run."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import json
import math
from pathlib import Path
from statistics import median

from .measurement import Measurement
from .schema import _object


_EXCLUDED = ("not_applicable", "unavailable")
_DEVICE = ("device", "device_name", "platform", "torch_version", "cuda_version",
           "torch_num_threads", "float32_matmul_precision")
# Execution evidence such as observed cache usage, graph size and serving
# latency distributions can legitimately change between revisions.
_ENVIRONMENT = (*_DEVICE, "dependency_versions", "environment", "hardware", "software", "driver_version",
                "python_version", "compute_capability", "backend", "provider", "adapter", "contract", "contracts",
                "implementation", "precision", "completion", "semantics", "output_dtype", "dtype",
                "parallel_signature", "cache_dtype", "gradient_dtype", "settings", "recipe")


@dataclass(frozen=True)
class HistoryComparison:
    """Comparable timings and explicitly excluded rows, in baseline order."""

    rows: tuple[dict, ...]
    excluded: tuple[dict, ...]
    max_regression_percent: float | None

    @property
    def passed(self) -> bool:
        return bool(self.rows) and all(row["passed"] for row in self.rows)

    def to_dict(self) -> dict:
        return {"schema_version": 1, "passed": self.passed,
                "max_regression_percent": self.max_regression_percent,
                "rows": list(self.rows), "excluded": list(self.excluded)}

    def format_text(self) -> str:
        summary = f"Compared {len(self.rows)} timings, excluded {len(self.excluded)}"
        if self.max_regression_percent is not None:
            summary += f"    Limit {self.max_regression_percent:g}%    {'PASS' if self.passed else 'FAIL'}"
        lines = [summary, "Workload  Label  Seed  Candidate  Mode  Profile  Samples  Baseline (s)  Current (s)  Change"]
        for row in (*self.rows, *self.excluded):
            mode = "performance (unchecked)" if row["mode"] == "performance" else row["mode"]
            line = f"{row['workload']}  {row['label']}  {row['seed']}  {row['candidate']}  {mode}  {row['profile']}"
            if "excluded" in row:
                lines.append(f"{line}  {row['excluded']}")
            else:
                flag = "" if row["passed"] else "  FAIL"
                if row["warmup_warning"]:
                    flag += "  warmup cap reached"
                samples = f"{row['baseline_samples']}/{row['current_samples']}"
                lines.append(f"{line}  {samples}  {row['baseline_median_seconds']:.6g}"
                             f"  {row['current_median_seconds']:.6g}  {row['change_percent']:+.4g}%{flag}")
        return "\n".join(lines)


def _read(source):
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise ValueError("Expected a regular benchmark JSON file")
        with path.open(encoding="utf-8") as stream:
            source = json.load(stream, object_pairs_hook=_object)
    # Reject JSON NaN, Infinity and overflowing exponents even in summaries.
    json.dumps(source, allow_nan=False)
    return source


def _validate(record):
    if type(record) is not dict or type(record.get("schema_version")) is not int or record["schema_version"] != 1:
        raise ValueError("Expected a benchmark report with schema_version 1")
    if record.get("passed", True) is not True or record.get("performance_passed", True) is not True:
        raise ValueError("Cannot compare a failed report")


def _name(record, field, default=None):
    value = record.get(field, default)
    if type(value) is not str or not value.strip() or not value.isprintable():
        raise ValueError(f"Expected a printable {field}")
    return value


def _number(value, field):
    number = Decimal(str(value)) if type(value) in (int, float) else None
    if number is None or not math.isfinite(number):
        raise ValueError(f"Expected a finite {field}")
    return number


def _same(left, right):
    # JSON equality distinguishes booleans from integers and ignores object key order.
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _upgrade_v1_metadata(metadata):
    # Early v1 reports stored these fields at the top level. Other flat
    # observations can vary between runs and must not become settings.
    for section, keys in (("settings", ("foreach", "fused")), ("environment", ("fused_cpu_kernel_available",))):
        legacy = {key: metadata[key] for key in keys if key in metadata}
        if not legacy:
            continue
        declared = metadata.get(section, {})
        if type(declared) is not dict:
            raise ValueError(f"Expected a metadata.{section} object")
        for key in legacy.keys() & declared.keys():
            if not _same(legacy[key], declared[key]):
                raise ValueError(f"Conflicting legacy metadata for {section}.{key}")
        metadata = {**metadata, section: {**legacy, **declared}}
    return metadata


def _environment(metadata, conditions):
    env = {key: metadata[key] for key in _ENVIRONMENT if key in metadata}
    # Some workloads share the measured environment in report conditions.
    for key in _DEVICE:
        env.setdefault(key, conditions.get(key))
        if key == "torch_num_threads":
            if type(env[key]) is not int or env[key] < 1:
                raise ValueError("Missing or invalid torch_num_threads")
        elif key != "cuda_version" or env[key] is not None:
            _name(env, key)
    if env["device"] != conditions["device"] and not (
            conditions["device"] == "cuda" and env["device"].startswith("cuda:")):
        raise ValueError("Timing environment disagrees with the requested device")
    return env


def _check_samples(result, report, samples):
    repeats = report["repeats"]
    policy = report.get("measurement", {})
    if not samples:
        raise ValueError("Missing timing samples")
    warning = False
    if report.get("profile", "quick") == "quick":
        if len(samples) != repeats:
            raise ValueError("Inconsistent timing samples for fixed repeats")
    else:
        rounds = result.get("rounds")
        if type(rounds) is not list or len(rounds) != policy["rounds"]:
            raise ValueError("Missing measurement rounds")
        offset = 0
        minimum = policy["min_seconds"] / len(rounds)
        for record in rounds:
            count = record.get("samples") if type(record) is dict else None
            if type(count) is not int or not repeats <= count <= max(repeats, 10000):
                raise ValueError("Invalid round sample count")
            if type(record.get("converged")) is not bool:
                raise ValueError("Missing warmup convergence evidence")
            warning |= not record["converged"]
            values = samples[offset:offset + count]
            if len(values) != count:
                raise ValueError("Missing timing samples in round")
            if count > repeats and (not minimum or sum(values[:-1]) > minimum * (1 + 1e-9)):
                raise ValueError("Unexpected extra timing samples in round")
            total = sum(values)
            if total < minimum and not math.isclose(total, minimum):
                raise ValueError("Incomplete measurement duration")
            offset += count
        if offset != len(samples):
            raise ValueError("Inconsistent timing samples across rounds")
    if policy.get("cuda_events"):
        events = result.get("cuda_seconds")
        if (type(events) is not list or len(events) != len(samples)
                or any(_number(x, "CUDA duration") < 0 for x in events)):
            raise ValueError("Missing or invalid CUDA event samples")
    return warning


@dataclass(frozen=True)
class _Timing:
    status: str
    environment: dict
    work: dict
    seconds: Decimal | None = None
    samples: int = 0
    warmup_warning: bool = False


def _fixed_work(result):
    """Read declared work per completed call, ignoring cached rates and percentiles."""
    metrics = result.get("metrics", [])
    if type(metrics) is not list or any(type(item) is not dict for item in metrics):
        raise ValueError("Expected a list of benchmark metrics")
    work = {}
    for item in metrics:
        if "amount" in item:
            key = (_name(item, "name"), _name(item, "unit"), _name(item, "definition"))
            amount = _number(item["amount"], "declared work")
            if amount <= 0 or key in work:
                raise ValueError("Expected positive, distinct work declarations")
            work[key] = amount
    return work


def _measurement(result, report, mode, conditions):
    status = result.get("status")
    samples, checks, metadata = (result.get(field) for field in ("seconds", "checks", "metadata"))
    if type(samples) is not list or type(checks) is not list or type(metadata) is not dict:
        raise ValueError("Expected seconds, checks and metadata for every result")
    if any(type(c) is not dict or c.get("passed") is not True for c in checks) or metadata.get("failed_ranks"):
        raise ValueError("Cannot compare results with failed checks or ranks")
    if status in _EXCLUDED and not samples:
        return _Timing(status, {}, {})
    reference = result["candidate"] == report["reference"]
    expected = "measured" if mode == "performance" else "reference" if reference else "passed"
    if status != expected or result.get("reason") is not None:
        raise ValueError(f"Unexpected status {status!r} for {result['candidate']!r}")
    if mode == "both" and not checks and (not reference or not samples or conditions.get("verify_timed")):
        raise ValueError(f"Missing numerical checks for {result['candidate']!r}")
    if status == "reference" and not samples:
        return _Timing(status, {}, {})
    values = [_number(value, "timing sample") for value in samples]
    warning = _check_samples(result, report, samples)
    if min(values) <= 0:
        raise ValueError("Timings must be positive")
    environment = _environment(_upgrade_v1_metadata(metadata), conditions)
    return _Timing(status, environment, _fixed_work(result), median(values), len(values), warning)


def _candidates(report, key, mode, conditions):
    reference, results = report["reference"], report["results"]
    candidates = {}
    for result in results:
        if type(result) is not dict:
            raise ValueError(f"Invalid result for {key!r}")
        candidate = _name(result, "candidate")
        if candidate in candidates:
            raise ValueError(f"Duplicate candidate {candidate!r} for {key!r}")
        candidates[candidate] = _measurement(result, report, mode, conditions)
    if mode == "both" and (reference not in candidates or candidates[reference].status != "reference"):
        raise ValueError(f"Missing numerical reference for {key!r}")
    baseline = report.get("performance_baseline")
    if baseline is not None and (type(baseline) is not str or baseline not in candidates):
        raise ValueError(f"Missing performance baseline for {key!r}")
    comparison = conditions.get("comparison", {})
    if type(comparison) is not dict:
        raise ValueError("Invalid comparison declaration")
    # A performance run may explicitly select just one implementation,
    # even the named baseline. The manifest still lists all candidates.
    requested = comparison.get("candidates", list(candidates))
    if mode == "performance":
        if "selected" in comparison:
            requested = comparison["selected"]
        elif type(requested) is list and any(name not in candidates for name in requested if type(name) is str):
            # Older reports only record a subset selection in the result names.
            requested = list(candidates)
    if type(requested) is not list or any(type(name) is not str or name not in candidates for name in requested):
        raise ValueError(f"Missing requested candidates for {key!r}")
    if "selected" in comparison and (len(requested) != len(candidates) or set(requested) != candidates.keys()):
        raise ValueError(f"Selection does not match measured implementations for {key!r}")
    if not any(candidates[name].status in ("passed", "measured") for name in requested):
        raise ValueError(f"No timed candidate for {key!r}")
    return candidates


def _index(source):
    document = _read(source)
    _validate(document)
    reports = document.get("reports", [document])
    if type(reports) is not list or not reports or (
            "reports" in document and (document.get("passed") is not True or "results" in document)):
        raise ValueError("Expected a successful, nonempty benchmark suite")
    index = {}
    for report in reports:
        _validate(report)
        case, reference = _name(report, "case"), _name(report, "reference")
        mode, profile = report.get("mode", "both"), report.get("profile", "quick")
        if mode not in ("both", "performance") or profile not in ("quick", "stable"):
            raise ValueError("Timing comparison requires both or performance mode and a recognized profile")
        accuracy = mode == "both"
        if report.get("accuracy_requested", accuracy) is not accuracy:
            raise ValueError("Numerical verification disagrees with the benchmark mode")
        conditions, results = report.get("conditions"), report.get("results")
        if type(conditions) is not dict or type(results) is not list or not results:
            raise ValueError("Expected benchmark conditions and nonempty results")
        workload = _name(conditions, "workload_id", case)
        label = _name(conditions, "label", report.get("label", case))
        if report.get("label", label) != label:
            raise ValueError("Inconsistent report labels")
        seed = conditions.get("seed")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("Missing or invalid benchmark seed")
        key = workload, label, seed
        if key in index:
            raise ValueError(f"Duplicate benchmark point {key!r}")
        for field, minimum in (("warmup", 0), ("repeats", 1)):
            if type(report.get(field)) is not int or report[field] < minimum:
                raise ValueError(f"Invalid {field} for {key!r}")
        _name(conditions, "device")
        if "group_size" in conditions or "ranks" in conditions:
            ranks, size = conditions.get("ranks"), conditions.get("group_size")
            if (type(ranks) is not list or type(size) is not int or size < 2 or len(ranks) != size
                    or any(type(rank) is not int or rank < 0 for rank in ranks) or len(set(ranks)) != size):
                raise ValueError(f"Invalid process group for {key!r}")
            _name(conditions, "backend")
            _name(conditions, "sample_duration")
        measurement = report.get("measurement", {})
        if type(measurement) is not dict:
            raise ValueError(f"Invalid measurement policy for {key!r}")
        try:
            policy = Measurement(profile, **measurement)
            policy.validate(mode, conditions["device"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid measurement settings for {key!r}") from exc
        if profile == "stable" and (type(measurement.get("min_seconds")) not in (int, float)
                                    or type(measurement.get("rounds")) is not int):
            raise ValueError("Incomplete stable measurement settings")
        protocol = dict(case=case, reference=reference, mode=mode, profile=profile, variable=_name(report, "variable"),
                        timing_scope=_name(report, "timing_scope"), warmup=report["warmup"], repeats=report["repeats"],
                        performance_baseline=report.get("performance_baseline"), measurement=measurement)
        settings = {k: v for k, v in conditions.items() if k not in ("revision", "dirty")}
        candidates = _candidates(report, key, mode, conditions)
        # The validated selection is already part of the candidate identities.
        # Older reports did not repeat the names in the comparison declaration.
        if mode == "performance" and "comparison" in settings:
            settings["comparison"] = {k: v for k, v in settings["comparison"].items() if k != "selected"}
        index[key] = protocol, settings, candidates
    return index


def _match(left, right, key, part):
    for field in sorted(left.keys() | right.keys()):
        if field not in left or field not in right or not _same(left[field], right[field]):
            raise ValueError(f"Incompatible {part} field {field!r} for {key!r}")


def compare_reports(baseline, current, *, max_regression_percent=None) -> HistoryComparison:
    """Compare two saved JSON paths or report dictionaries, rejecting ambiguous or unmatched measurements.

    A positive change means slower execution. Check the optional limit against
    unrounded median changes. Cached statistics and relative speedups are ignored.
    """
    limit = None
    if max_regression_percent is not None:
        limit = _number(max_regression_percent, "regression limit")
        if limit < 0:
            raise ValueError("Expected a nonnegative maximum regression percentage")
    before, after = _index(baseline), _index(current)
    if before.keys() != after.keys():
        raise ValueError(f"Unmatched benchmark point {next(iter(before.keys() ^ after.keys()))!r}")
    rows, excluded = [], []
    for key, (protocol, settings, candidates) in before.items():
        other_protocol, other_settings, others = after[key]
        _match(protocol, other_protocol, key, "protocol")
        _match(settings, other_settings, key, "conditions")
        if candidates.keys() != others.keys():
            raise ValueError(f"Unmatched candidates for {key!r}")
        for name, previous in candidates.items():
            latest = others[name]
            old, new = previous.seconds, latest.seconds
            status = previous.status
            if status != latest.status or (old is None) != (new is None):
                raise ValueError(f"Incompatible timing eligibility for {(*key, name)!r}")
            row = dict(workload=key[0], label=key[1], seed=key[2], candidate=name,
                       mode=protocol["mode"], profile=protocol["profile"])
            if old is None:
                excluded.append(dict(row, excluded="untimed_reference" if status == "reference" else status))
                continue
            _match(previous.environment, latest.environment, (*key, name), "environment")
            for metric in previous.work.keys() & latest.work.keys():
                if previous.work[metric] != latest.work[metric]:
                    raise ValueError(f"Incompatible declared work for {metric[0]!r} in {(*key, name)!r}")
            change = (new - old) * 100 / old
            if not math.isfinite(float(change)):
                raise ValueError("Timing ratio is outside the supported range")
            rows.append(dict(row, status=status, baseline_samples=previous.samples, current_samples=latest.samples,
                             baseline_median_seconds=float(old), current_median_seconds=float(new),
                             warmup_warning=previous.warmup_warning or latest.warmup_warning,
                             change_percent=float(change), passed=limit is None or change <= limit))
    return HistoryComparison(tuple(rows), tuple(excluded), max_regression_percent)


__all__ = ("HistoryComparison", "compare_reports")
