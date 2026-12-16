"""Compare owner-prepared implementations at an explicit completion boundary."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
import json
import math
from statistics import median
from time import perf_counter
from typing import Any, ContextManager, Protocol

from .backends.torch import prepare_events
from .errors import BenchmarkNotApplicable, BenchmarkUnavailable
from .evidence import changed_conditions, changed_work
from .measurement import Measurement, variability, warm_up
from .metrics import Metric, metric_values, rank_metrics


def _text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} requires nonempty text")


def _record(values: Mapping[str, Any]) -> dict[str, Any]:
    """Keep standalone JSON evidence after the prepared run releases its state."""
    return json.loads(json.dumps(dict(values), allow_nan=False))


@dataclass(frozen=True)
class AccuracyCheck:
    name: str
    passed: bool
    criterion: str
    metrics: Mapping[str, Any]

    def __post_init__(self) -> None:
        _text(self.name, "check name")
        _text(self.criterion, "criterion")
        if type(self.passed) is not bool:
            raise TypeError("passed must be a bool")
        object.__setattr__(self, "metrics", _record(self.metrics))


def compare_tensors(name: str, reference: Any, actual: Any, *, rtol: float, atol: float,
                    allow_mixed_dtype: bool = False) -> AccuracyCheck:
    """Compare same-shape real floating tensors in logical order.

    Require equal dtypes unless the owner explicitly requests a cross-precision
    comparison. Retain both original dtypes and compare in double precision
    on the host outside timing. Nonfinite elements always fail.
    """
    import torch

    for value in (rtol, atol):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("rtol and atol must be finite and nonnegative")
    if not isinstance(reference, torch.Tensor) or not isinstance(actual, torch.Tensor):
        raise TypeError("compare_tensors requires tensors")
    if type(allow_mixed_dtype) is not bool:
        raise TypeError("allow_mixed_dtype must be a bool")
    layout = "matching shape, real floating dtypes" if allow_mixed_dtype else "matching shape and dtype"
    criterion = f"{layout}, finite values, abs(error) <= {atol} + {rtol} * abs(reference)"
    metrics = {"rtol": rtol, "atol": atol, "elements": reference.numel(),
               "reference_shape": list(reference.shape), "actual_shape": list(actual.shape),
               "reference_dtype": str(reference.dtype), "actual_dtype": str(actual.dtype),
               "mismatched": None, "nonfinite": None, "max_abs_error": None}
    if reference.shape != actual.shape or (not allow_mixed_dtype and reference.dtype != actual.dtype):
        return AccuracyCheck(name, False, criterion, metrics)
    if not reference.is_floating_point() or not actual.is_floating_point():
        raise TypeError("compare_tensors requires real floating-point tensors")
    expected = reference.detach().to(device="cpu", dtype=torch.float64)
    observed = actual.detach().to(device="cpu", dtype=torch.float64)
    finite = expected.isfinite() & observed.isfinite()
    error = (expected - observed).abs()
    matches = finite & error.isfinite() & (error <= atol + rtol * expected.abs())
    mismatched = int((~matches).sum().item())
    nonfinite = int((~finite).sum().item())
    peak = error.max().item() if error.numel() else 0.0
    metrics.update(mismatched=mismatched, nonfinite=nonfinite,
                   max_abs_error=peak if math.isfinite(peak) else None)
    return AccuracyCheck(name, mismatched == 0, criterion, metrics)


def _noop() -> None:
    pass


@dataclass(frozen=True)
class PreparedBenchmark:
    """One implementation owned by the case's preparation context.

    before_each restores equivalent input/state outside the sample. synchronize
    drains prior work before each start and waits for completion before its end.
    validate_sample receives each timed result after the timer stops and before
    the next reset. Return None on success or raise ValueError or RuntimeError
    to disqualify the measurement while keeping all timings and diagnostics.
    snapshot must produce an independent observation that survives later resets
    and remains valid after this context closes.
    The default copies ordinary Python values. Tensor owners can detach and
    copy only the logical observables to the host.
    An optional measure_peak_bytes performs an independent memory observation
    and returns named byte counts with their measurement scopes as keys.
    timing_context enables owner telemetry around the timed sample loop.
    Its setup and teardown stay outside the clock.
    """

    run: Callable[[], Any]
    synchronize: Callable[[], None] = _noop
    snapshot: Callable[[Any], Any] = deepcopy
    before_each: Callable[[], None] = _noop
    metadata: Mapping[str, Any] = field(default_factory=dict)
    measure_peak_bytes: Callable[[], Mapping[str, int]] | None = None
    validate_sample: Callable[[Any], None] | None = None
    metrics: tuple[Metric, ...] = ()
    resource_bytes: Callable[[], Mapping[str, Mapping[str, int]]] | None = None
    timing_context: Callable[[], ContextManager] = nullcontext


_Compare = Callable[[Any, Any], Sequence[AccuracyCheck]]


class _Participants(Protocol):
    """Coordinate a common trial order and collect results outside measured work."""

    def agree(self, case: BenchmarkCase, names: tuple[str, ...], warmup: int,
              repeats: int, verify_timed: bool) -> Mapping[str, Any]: ...

    def local_step(self, stage: str) -> ContextManager: ...

    def collect_resources(self, report: dict) -> dict: ...

    def maximum(self, seconds: float) -> float: ...

    def summarize(self, result: BenchmarkResult) -> BenchmarkResult: ...


@dataclass(frozen=True)
class BenchmarkCase:
    """The owner defines numerical checks for each side of a comparison.

    compare_reference compares an independent reference observation to a
    timed reference result. Symmetric workloads may supply compare for both.
    Supplying prepare_reference makes the reference a single untimed observation.
    In that mode compare_reference must validate the snapshot independently
    when passed the same snapshot twice. All timed names share one set of
    performance conditions, including the optional performance_baseline.
    timed_reference names the ordinary implementation when a manifest also
    times the reference at the candidates' precision.
    """

    name: str
    reference: str
    variable: str
    conditions: Mapping[str, Any]
    timing_scope: str
    prepare: Callable[[str], ContextManager[PreparedBenchmark]]
    compare: _Compare
    compare_reference: _Compare | None = None
    performance_baseline: str | None = None
    prepare_reference: Callable[[], ContextManager[PreparedBenchmark]] | None = None
    timed_reference: str | None = None
    participants: _Participants | None = None
    prepare_timing: Callable[[str], ContextManager[PreparedBenchmark]] | None = None
    metrics: tuple[Metric, ...] = ()

    def timing_factory(self, verify_timed: bool):
        """Use the same setup for timing and its independent resource observation."""
        return self.prepare if verify_timed or self.prepare_timing is None else self.prepare_timing


@dataclass(frozen=True)
class BenchmarkResult:
    candidate: str
    status: str
    seconds: tuple[float, ...] = ()
    checks: tuple[AccuracyCheck, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    peak_bytes: Mapping[str, int] | None = None
    reason: str | None = None
    metrics: tuple[Metric, ...] = ()
    cuda_seconds: tuple[float, ...] = ()
    rounds: tuple[dict, ...] = ()
    resources: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        samples = sorted(self.seconds)
        return {"candidate": self.candidate, "status": self.status, "seconds": list(self.seconds),
                "cuda_seconds": list(self.cuda_seconds), "rounds": list(self.rounds),
                "variability": variability(samples),
                "resources": _record(self.resources) if self.resources is not None else None,
                "reason": self.reason, "checks": [asdict(check) for check in self.checks],
                "metadata": _record(self.metadata),
                "metrics": metric_values(self.metrics, seconds=self.seconds, metadata=self.metadata),
                "peak_bytes": None if self.peak_bytes is None else dict(self.peak_bytes),
                "median_seconds": median(samples) if samples else None,
                "p95_seconds": samples[math.ceil(0.95 * len(samples)) - 1] if samples else None}


@dataclass(frozen=True)
class BenchmarkReport:
    case: str
    reference: str
    variable: str
    conditions: Mapping[str, Any]
    timing_scope: str
    warmup: int
    repeats: int
    results: tuple[BenchmarkResult, ...]
    performance_baseline: str | None = None
    mode: str = "both"
    measurement: Measurement = Measurement()

    @property
    def passed(self):
        comparison = self.conditions.get("comparison", {})
        requested = comparison.get("candidates")
        if self.mode == "performance":
            requested = comparison.get("selected", requested)
            return (any(r.status == "measured" and (requested is None or r.candidate in requested)
                        for r in self.results)
                    and all(r.status in ("measured", "not_applicable", "unavailable") for r in self.results))
        return (bool(self.results) and self.results[0].status == "reference"
                and any(r.status == "passed" and (requested is None or r.candidate in requested)
                        for r in self.results[1:])
                and all(r.status in ("passed", "not_applicable", "unavailable") for r in self.results[1:]))

    @classmethod
    def excluded(cls, error: BenchmarkNotApplicable | BenchmarkUnavailable, *, case: str, reference: str,
                 variable: str, candidates: Iterable[str], conditions: Mapping[str, Any],
                 warmup: int, repeats: int, verify_timed: bool = False,
                 performance_baseline: str | None = None, mode: str = "both",
                 measurement: Measurement = Measurement()) -> BenchmarkReport:
        """Record an explicit preparation exclusion before a case is available."""
        if not isinstance(error, (BenchmarkNotApplicable, BenchmarkUnavailable)):
            raise TypeError("Expected a benchmark preparation exclusion")
        _text(case, "name")
        _text(reference, "reference")
        _text(variable, "variable")
        _validate_trials(warmup, repeats, verify_timed)
        names = _candidate_names(None if mode == "performance" else reference, candidates)
        baseline = _excluded_result(reference, error)
        results = (baseline, *(_not_run(name, baseline) for name in names))
        if mode == "performance":
            results = tuple(_excluded_result(name, error) for name in names)
        if mode == "accuracy":
            warmup = repeats = 0
        return cls(case, reference, variable, _report_conditions(conditions, verify_timed),
                   "Excluded before timing", warmup, repeats, results, performance_baseline, mode, measurement)

    def to_dict(self) -> dict[str, Any]:
        results = [result.to_dict() for result in self.results]
        name = self.performance_baseline
        if (self.mode == "both" and name is None
                and any(item["candidate"] == self.reference and item["seconds"] for item in results)):
            name = self.reference
        baseline = next((item["median_seconds"] for item in results
                         if item["candidate"] == name and item["status"] in ("reference", "passed", "measured")), None)
        for item in results:
            measured = item["median_seconds"]
            # Keep the raw times of a failed comparison without ranking it.
            item["median_speedup"] = None
            if (item["candidate"] != name and item["status"] in ("reference", "passed", "measured")
                    and baseline is not None and baseline > 0
                    and measured is not None and measured > 0):
                item["median_speedup"] = baseline / measured
        return {"schema_version": 1, "case": self.case, "reference": self.reference, "mode": self.mode,
                "accuracy_requested": self.mode != "performance",
                "profile": self.measurement.profile, "measurement": self.measurement.settings(),
                "performance_baseline": name,
                "variable": self.variable, "conditions": _record(self.conditions),
                "timing_scope": self.timing_scope, "warmup": self.warmup, "repeats": self.repeats,
                "results": results, "metric_rankings": rank_metrics(results)}


def _untimed(prepared: PreparedBenchmark) -> Any:
    prepared.before_each()
    prepared.synchronize()
    value = prepared.run()
    prepared.synchronize()
    return value


def _checks(compare: _Compare, reference: Any, observation: Any) -> tuple[AccuracyCheck, ...]:
    checks = tuple(compare(reference, observation))
    if not checks or any(not isinstance(check, AccuracyCheck) for check in checks):
        raise ValueError("compare must return at least one AccuracyCheck")
    if len({check.name for check in checks}) != len(checks):
        raise ValueError("accuracy check names must be unique")
    return checks


def _validation_failure(prepared: PreparedBenchmark, value: Any) -> str | None:
    if prepared.validate_sample is not None:
        try:
            if prepared.validate_sample(value) is not None:
                raise TypeError("validate_sample must return None or raise a validation error")
        except (ValueError, RuntimeError) as error:
            return str(error) or type(error).__name__
    return None


def _observe_reference(case: BenchmarkCase, prepared: PreparedBenchmark) -> tuple[BenchmarkResult, Any]:
    """Take one validated snapshot outside timing before any candidate is prepared."""
    if case.prepare_reference and not callable(prepared.validate_sample):
        raise ValueError(f"prepare_reference requires validate_sample for {case.reference!r}")
    value = _untimed(prepared)
    failure = _validation_failure(prepared, value)
    if failure is not None:
        return BenchmarkResult(case.reference, "mismatch", reason=f"Reference failed validation ({failure})",
                               metadata=_record(prepared.metadata)), None
    anchor = prepared.snapshot(value)
    checks = _checks(case.compare_reference, anchor, anchor) if case.compare_reference else ()
    failed = next((check for check in checks if not check.passed), None)
    reason = f"Reference failed numerical check {failed.name!r}" if failed else None
    return BenchmarkResult(case.reference, "mismatch" if failed else "reference",
                           checks=checks, metadata=_record(prepared.metadata), reason=reason), anchor


def _cleanup_after_failure(primary, cleanup, *args):
    try:
        cleanup(*args)
    except BaseException as secondary:
        raise primary from secondary


def _sample(
    prepared: PreparedBenchmark, repeats: int, reference: Any, compare: _Compare | None,
    measurement: Measurement, case: BenchmarkCase,
):
    events = None
    if measurement.cuda_events:
        with case.participants.local_step("CUDA event setup") if case.participants else nullcontext():
            events = prepare_events(case.conditions["device"], declared=prepared.metadata.get("device"))
    cuda_seconds = []
    minimum = measurement.min_seconds / measurement.rounds
    elapsed = 0.
    seconds = []
    failures = []
    failure_count = 0

    def record_failure(message):
        nonlocal failure_count
        failure_count += 1
        # Group diagnostics must fit the bounded JSON control packet even
        # when every sample fails and each character needs escaping.
        if len(failures) < 8:
            failures.append(message[:512])

    evidence = ()
    mismatch = False
    # Bound adaptive work even on a stalled clock or an unrealistically short operation.
    limit = max(10000, repeats) if minimum else repeats
    for index in range(1, limit + 1):
        if index > repeats and elapsed >= minimum:
            break
        prepared.before_each()
        prepared.synchronize()
        start = perf_counter()
        if events is not None:
            events.start()
        value = prepared.run()
        if events is not None:
            try:
                events.stop()
            except BaseException as exc:
                # The owner returned work. Drain it even if recording the event failed.
                _cleanup_after_failure(exc, prepared.synchronize)
                raise
        prepared.synchronize()
        duration = perf_counter() - start
        if events is not None:
            cuda_seconds.append(events.seconds())
        if minimum and case.participants is not None:
            duration = case.participants.maximum(duration)
        elapsed += duration
        seconds.append(duration)
        failure = _validation_failure(prepared, value)
        if failure is not None:
            record_failure(f"Timed sample {index} failed validation ({failure})")
            del value
            continue
        if compare is not None:
            # Keep one set of diagnostics and discard each snapshot before reset.
            checks = _checks(compare, reference, prepared.snapshot(value))
            failed = next((check for check in checks if not check.passed), None)
            if not evidence or (failed is not None and not mismatch):
                evidence = checks
            if failed is not None:
                mismatch = True
                record_failure(f"Timed sample {index} failed numerical check {failed.name!r}")
        del value
    if failure_count > len(failures):
        failures.append(f"{failure_count} failures in total, showing the first {len(failures)}")
    if elapsed < minimum:
        failures.append("Minimum measurement duration not reached at the sample cap")
    return tuple(seconds), tuple(cuda_seconds), evidence, "\n".join(failures) or None


def _excluded_result(name: str, error: BenchmarkNotApplicable | BenchmarkUnavailable) -> BenchmarkResult:
    status = "not_applicable" if isinstance(error, BenchmarkNotApplicable) else "unavailable"
    reason = str(error)
    _text(reason, "preparation exclusion reason")
    return BenchmarkResult(name, status, reason=reason)


def _not_run(name: str, reference: BenchmarkResult) -> BenchmarkResult:
    cause = "failed sample validation" if reference.status == "mismatch" else "did not run"
    return BenchmarkResult(name, "not_run", reason=f"Reference {reference.candidate!r} {cause}")


def _measure_candidate(case: BenchmarkCase, name: str, warmup: int, repeats: int,
                       reference: Any, *, verify_timed: bool, phase: str,
                       measurement: Measurement) -> tuple[BenchmarkResult, Any]:
    separate = case.prepare_reference if name == case.reference and phase != "performance" else None
    prepare = case.timing_factory(verify_timed) if phase == "performance" else case.prepare
    try:
        resources = prepare(name) if separate is None else separate()
        prepared = resources.__enter__()
    except (BenchmarkNotApplicable, BenchmarkUnavailable) as exc:
        return _excluded_result(name, exc), reference

    try:
        if separate is not None or phase == "accuracy" and name == case.reference:
            result = _observe_reference(case, prepared)
        elif phase == "accuracy":
            sample = _untimed(prepared)
            failure = _validation_failure(prepared, sample)
            checks = () if failure else _checks(case.compare, reference, prepared.snapshot(sample))
            valid = not failure and all(check.passed for check in checks)
            result = BenchmarkResult(name, "passed" if valid else "mismatch", checks=checks,
                                     metadata=_record(prepared.metadata), reason=failure), reference
        else:
            if verify_timed and not callable(prepared.validate_sample):
                raise ValueError(f"verify_timed requires validate_sample for {name!r}")
            converged = None
            if measurement.profile == "stable":
                warmup, converged = warm_up(prepared, warmup, perf_counter, case.participants)
            else:
                for _ in range(warmup):
                    _untimed(prepared)
            compare = None
            if verify_timed:
                compare = case.compare
                if name == case.reference:
                    if phase == "both":
                        reference = prepared.snapshot(_untimed(prepared))
                    compare = case.compare_reference
            samples = None
            with prepared.timing_context():
                samples = _sample(prepared, repeats, reference, compare, measurement, case)
            if samples is None:
                raise RuntimeError("Timing context suppressed a sample error")
            seconds, cuda_seconds, checks, reason = samples
            if phase == "both" and not verify_timed:
                # Preserve separate numerical observations in the default mode.
                observation = prepared.snapshot(_untimed(prepared))
            peak_bytes = None
            if prepared.measure_peak_bytes is not None:
                peak_bytes = dict(prepared.measure_peak_bytes())
                for scope, value in peak_bytes.items():
                    _text(scope, "memory measurement scope")
                    if type(value) is not int or value < 0:
                        raise ValueError("peak byte counts must be nonnegative integers")
            metadata = _record(prepared.metadata)
    except BaseException as exc:
        # Let owners retire resources on failure. Even a suppressing context
        # cannot turn a failed execution or invalid observation into a sample.
        _cleanup_after_failure(exc, resources.__exit__, type(exc), exc, exc.__traceback__)
        raise
    resources.__exit__(None, None, None)

    if separate is not None or phase == "accuracy":
        observation, anchor = result
        return replace(observation, metrics=(*case.metrics, *prepared.metrics)), anchor
    if phase == "performance":
        status = "measured" if reason is None else "mismatch"
    elif name == case.reference:
        status = "reference" if reason is None else "mismatch"
        if not verify_timed:
            reference = observation
    else:
        if not verify_timed:
            checks = _checks(case.compare, reference, observation)
        status = "passed" if reason is None and all(check.passed for check in checks) else "mismatch"
    rounds = ({"warmup": warmup, "converged": converged, "samples": len(seconds)},)
    return BenchmarkResult(name, status, seconds, checks, metadata, peak_bytes, reason,
                           (*case.metrics, *prepared.metrics), cuda_seconds, rounds), reference


def _validate_trials(warmup: int, repeats: int, verify_timed: bool) -> None:
    if type(warmup) is not int or warmup < 0 or type(repeats) is not int or repeats < 1:
        raise ValueError("warmup must be a nonnegative integer and repeats must be a positive integer")
    if type(verify_timed) is not bool:
        raise TypeError("verify_timed must be a bool")


def _report_conditions(values: Mapping[str, Any], verify_timed: bool) -> dict[str, Any]:
    conditions = _record(values)
    if verify_timed or "verify_timed" in conditions:
        conditions["verify_timed"] = verify_timed
    return conditions


def _candidate_names(reference: str | None, candidates: Iterable[str]) -> tuple[str, ...]:
    if isinstance(candidates, (str, bytes)):
        raise TypeError("candidates must be an iterable of names")
    names = tuple(candidates)
    for name in names:
        _text(name, "candidate")
    if len(set(names)) != len(names):
        raise ValueError("candidate names must be unique")
    return tuple(name for name in names if name != reference)


def _combine(accuracy, measured):
    """Keep accuracy evidence and every completed timing, even on failure."""
    if measured.status != "measured" and accuracy.status != "mismatch":
        if measured.checks:
            return measured
        metadata = dict(measured.metadata)
        if accuracy.checks and "checked_rank" in accuracy.metadata:
            metadata["checked_rank"] = accuracy.metadata["checked_rank"]
        return replace(measured, checks=accuracy.checks, metadata=metadata)
    reason = "\n".join(filter(None, (accuracy.reason, measured.reason))) or None
    # An owner can supply metric samples during validation. Only observations
    # from the timing pass count, even when that pass omits a metric entirely.
    sources = {metric.source for metric in measured.metrics}
    evidence = {key: value for key, value in accuracy.metadata.items() if key not in sources}
    metadata = {**evidence, **measured.metadata}
    if accuracy.status == "mismatch" and "checked_rank" in evidence:
        metadata["checked_rank"] = evidence["checked_rank"]
        metadata["failed_ranks"] = sorted(set(evidence.get("failed_ranks", ()))
                                          | set(measured.metadata.get("failed_ranks", ())))
    return replace(measured, status=accuracy.status, checks=accuracy.checks, reason=reason,
                   metadata=metadata)


def _append_round(previous, current):
    metadata = dict(current.metadata)
    for key in {metric.source for metric in current.metrics if metric.source is not None}:
        if key in previous.metadata:
            metadata[key] = [*previous.metadata[key], *metadata.get(key, ())]
    peaks = dict(previous.peak_bytes or {})
    for key, value in (current.peak_bytes or {}).items():
        peaks[key] = max(value, peaks.get(key, 0))
    return replace(current, seconds=previous.seconds + current.seconds, rounds=previous.rounds + current.rounds,
                   cuda_seconds=previous.cuda_seconds + current.cuda_seconds, metadata=metadata,
                   peak_bytes=peaks or current.peak_bytes)


def run_benchmark(case: BenchmarkCase, candidates: Iterable[str], *, warmup: int = 2,
                  repeats: int = 5, verify_timed: bool = False, mode: str | None = None,
                  measurement: Measurement = Measurement()) -> BenchmarkReport:
    """Measure reference and candidates independently and retain failed comparisons.

    Explicit mode="both" checks all implementations before a fresh timing pass.
    Accuracy alone has no warmup, clocks or repeated measurements. Performance
    alone measures exactly the requested names, without a numerical reference.
    Omitting mode in the Python API retains the original
    single-pass lifecycle for callers that depend on the preparation order.

    Only owner-declared exclusions during preparation become skip records.
    Invalid timed samples disqualify that implementation, including a reference.
    Execution, comparison and cleanup exceptions propagate to the caller.

    verify_timed requires validate_sample and compare_reference. An independent
    reference run after warmup anchors all timed comparisons. Each structurally
    valid result is checked outside timing before reset. The report keeps the
    first numerical mismatch's checks or the first valid sample's checks, and
    lists the first eight failures and counts further failures.

    A separate prepare_reference runs once without timing or warmup, even
    when verify_timed is false. Choose a timed performance_baseline to
    report relative speeds in that mode.
    """
    for label in ("name", "reference", "variable", "timing_scope"):
        _text(getattr(case, label), label)
    measurement.validate(mode, case.conditions.get("device"))
    legacy = mode is None and measurement == Measurement()
    mode = "both" if mode is None else mode
    _validate_trials(warmup, repeats, verify_timed)
    if mode not in ("accuracy", "performance", "both") or verify_timed and mode != "both":
        raise ValueError("Expected accuracy, performance or both. Timed verification requires both")
    if verify_timed or (mode != "performance" and case.prepare_reference is not None):
        if not callable(case.compare_reference) or not callable(case.compare):
            raise ValueError("Reference verification requires both compare_reference and compare")
    names = _candidate_names(None if mode == "performance" else case.reference, candidates)
    if mode == "performance" and (not names or case.prepare_reference and case.reference in names):
        raise ValueError("Performance requires a timed implementation")
    timed = (case.reference, *names) if mode != "performance" and case.prepare_reference is None else names
    baseline = None if mode == "accuracy" else case.performance_baseline
    if mode == "both" and baseline is None and case.prepare_reference is None:
        baseline = case.reference
    if baseline is not None:
        _text(baseline, "performance_baseline")
    conditions = _report_conditions(case.conditions, verify_timed)
    if case.participants is not None:
        try:
            schedule = replace(case, conditions={**case.conditions, "benchmark_mode": mode, "legacy": legacy,
                                                 "measurement": asdict(measurement)})
            conditions.update(case.participants.agree(schedule, names, warmup, repeats, verify_timed))
        except (BenchmarkNotApplicable, BenchmarkUnavailable) as exc:
            return BenchmarkReport.excluded(exc, case=case.name, reference=case.reference, variable=case.variable,
                                            candidates=names, conditions=conditions, warmup=warmup, repeats=repeats,
                                            verify_timed=verify_timed, performance_baseline=baseline, mode=mode,
                                            measurement=measurement)
    # Agree on selection first so one rank cannot reject a missing baseline while peers enter preparation.
    if mode == "performance" and baseline not in timed:
        baseline = None
    if baseline is not None and baseline not in timed:
        raise ValueError(f"performance_baseline must name a timed implementation, got {baseline!r}")
    if mode == "accuracy":
        warmup = repeats = 0

    def execute(name, reference, phase, expected=None):
        result, anchor = _measure_candidate(case, name, warmup, repeats, reference,
                                            verify_timed=verify_timed, phase=phase, measurement=measurement)
        if expected is not None and result.seconds:
            changed = changed_conditions(expected.metadata, result.metadata)
            if expected.metrics != result.metrics and (
                    expected.seconds or changed_work(expected.metrics, result.metrics)):
                changed += ("metrics",)
            if changed:
                # Vote before dropping samples so all ranks reduce the same number of durations.
                result = replace(result, status="inconsistent", checks=(),
                                 reason=f"Benchmark conditions changed: {', '.join(changed)}")
        if case.participants is not None:
            result = case.participants.summarize(result)
        return result, anchor

    results = {}
    reference = None
    if mode != "performance":
        phase = "both" if legacy else "accuracy"
        for name in (case.reference, *names):
            if results and results[case.reference].status != "reference":
                results[name] = _not_run(name, results[case.reference])
            else:
                results[name], reference = execute(name, reference, phase)
    if not legacy and mode != "accuracy":
        measured = {}
        for index in range(measurement.rounds):
            for name in reversed(timed) if index % 2 else timed:
                if results and results[name].status not in ("passed", "reference", "mismatch"):
                    continue
                if results and results[case.reference].status != "reference":
                    continue
                prior = measured.get(name)
                if prior is not None and prior.status != "measured":
                    continue
                expected = prior or results.get(name)
                result, _ = execute(name, reference, "performance", expected)
                if result.status == "inconsistent" or (
                        prior is not None and result.status in ("unavailable", "not_applicable")):
                    # Only the failed ranks belong to this round. The retained checks came from an earlier one.
                    metadata = dict(expected.metadata)
                    if "failed_ranks" in result.metadata:
                        metadata["failed_ranks"] = result.metadata["failed_ranks"]
                    result = replace(expected, status="mismatch", reason=result.reason,
                                     metadata=metadata)
                elif prior is not None:
                    result = _append_round(prior, result)
                measured[name] = result
        for name, result in measured.items():
            results[name] = _combine(results[name], result) if name in results else result
    if measurement.resources:
        from .resources import observe_resources

        for name, result in results.items():
            if result.seconds and result.status in ("reference", "measured", "passed"):
                results[name] = replace(result, resources=observe_resources(case, result, verify_timed=verify_timed))
    return BenchmarkReport(case.name, case.reference, case.variable, conditions, case.timing_scope,
                           warmup, repeats, tuple(results.values()), baseline, mode, measurement)


__all__ = ["AccuracyCheck", "BenchmarkCase", "BenchmarkReport",
           "BenchmarkResult", "PreparedBenchmark", "compare_tensors", "run_benchmark"]
