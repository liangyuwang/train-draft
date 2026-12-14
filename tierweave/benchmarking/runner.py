"""Compare owner-prepared implementations at an explicit completion boundary."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import math
from statistics import median
from time import perf_counter
from typing import Any, ContextManager


class BenchmarkNotApplicable(Exception):
    """The owner determined during preparation that the case does not apply."""


class BenchmarkUnavailable(Exception):
    """The case applies but its required runtime or hardware is unavailable."""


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


def compare_tensors(name: str, reference: Any, actual: Any, *, rtol: float, atol: float) -> AccuracyCheck:
    """Compare same-shape, same-dtype real floating tensors in logical order.

    Nonfinite elements always fail. Owners can explicitly promote tensors before
    a cross-precision comparison or supply a different check for discrete data.
    Diagnostics run outside timing and use double precision on the host.
    """
    import torch

    for value in (rtol, atol):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("rtol and atol must be finite and nonnegative")
    if not isinstance(reference, torch.Tensor) or not isinstance(actual, torch.Tensor):
        raise TypeError("compare_tensors requires tensors")
    criterion = f"matching shape and dtype, finite values, abs(error) <= {atol} + {rtol} * abs(reference)"
    metrics = {"rtol": rtol, "atol": atol, "elements": reference.numel(),
               "reference_shape": list(reference.shape), "actual_shape": list(actual.shape),
               "reference_dtype": str(reference.dtype), "actual_dtype": str(actual.dtype),
               "mismatched": None, "nonfinite": None, "max_abs_error": None}
    if reference.shape != actual.shape or reference.dtype != actual.dtype:
        return AccuracyCheck(name, False, criterion, metrics)
    if not reference.is_floating_point():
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
    snapshot must produce an independent observation after this context closes.
    The default copies ordinary Python values. Tensor owners can detach and
    copy only the logical observables to the host.
    An optional measure_peak_bytes performs an independent memory observation
    and returns named byte counts with their measurement scopes as keys.
    """

    run: Callable[[], Any]
    synchronize: Callable[[], None] = _noop
    snapshot: Callable[[Any], Any] = deepcopy
    before_each: Callable[[], None] = _noop
    metadata: Mapping[str, Any] = field(default_factory=dict)
    measure_peak_bytes: Callable[[], Mapping[str, int]] | None = None


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    reference: str
    variable: str
    conditions: Mapping[str, Any]
    timing_scope: str
    prepare: Callable[[str], ContextManager[PreparedBenchmark]]
    compare: Callable[[Any, Any], Sequence[AccuracyCheck]]


@dataclass(frozen=True)
class BenchmarkResult:
    candidate: str
    status: str
    seconds: tuple[float, ...] = ()
    checks: tuple[AccuracyCheck, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    peak_bytes: Mapping[str, int] | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        samples = sorted(self.seconds)
        return {"candidate": self.candidate, "status": self.status, "seconds": list(self.seconds),
                "reason": self.reason, "checks": [asdict(check) for check in self.checks],
                "metadata": _record(self.metadata),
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

    def to_dict(self) -> dict[str, Any]:
        results = [result.to_dict() for result in self.results]
        baseline = next((item["median_seconds"] for item in results
                         if item["candidate"] == self.reference and item["status"] == "reference"), None)
        for item in results:
            measured = item["median_seconds"]
            # Keep the raw times of a failed comparison without ranking it.
            item["median_speedup"] = None
            if (item["status"] == "passed" and baseline is not None and baseline > 0
                    and measured is not None and measured > 0):
                item["median_speedup"] = baseline / measured
        return {"schema_version": 1, "case": self.case, "reference": self.reference,
                "variable": self.variable, "conditions": _record(self.conditions),
                "timing_scope": self.timing_scope, "warmup": self.warmup, "repeats": self.repeats,
                "results": results}


def _sample(prepared: PreparedBenchmark, warmup: int, repeats: int) -> tuple[tuple[float, ...], Any]:
    for _ in range(warmup):
        prepared.before_each()
        prepared.synchronize()
        value = prepared.run()
        prepared.synchronize()
        del value

    seconds = []
    for _ in range(repeats):
        prepared.before_each()
        prepared.synchronize()
        start = perf_counter()
        value = prepared.run()
        prepared.synchronize()
        seconds.append(perf_counter() - start)
        del value

    prepared.before_each()
    prepared.synchronize()
    value = prepared.run()
    prepared.synchronize()
    return tuple(seconds), prepared.snapshot(value)


def _measure_candidate(case: BenchmarkCase, name: str, warmup: int, repeats: int,
                       reference: Any) -> tuple[BenchmarkResult, Any]:
    try:
        resources = case.prepare(name)
        prepared = resources.__enter__()
    except (BenchmarkNotApplicable, BenchmarkUnavailable) as exc:
        status = "not_applicable" if isinstance(exc, BenchmarkNotApplicable) else "unavailable"
        _text(str(exc), "preparation exclusion reason")
        return BenchmarkResult(name, status, reason=str(exc)), reference

    try:
        seconds, observation = _sample(prepared, warmup, repeats)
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
        resources.__exit__(type(exc), exc, exc.__traceback__)
        raise
    resources.__exit__(None, None, None)

    if name == case.reference:
        return BenchmarkResult(name, "reference", seconds, metadata=metadata, peak_bytes=peak_bytes), observation
    checks = tuple(case.compare(reference, observation))
    if not checks or any(not isinstance(check, AccuracyCheck) for check in checks):
        raise ValueError("compare must return at least one AccuracyCheck")
    if len({check.name for check in checks}) != len(checks):
        raise ValueError("accuracy check names must be unique")
    status = "passed" if all(check.passed for check in checks) else "mismatch"
    return BenchmarkResult(name, status, seconds, checks, metadata, peak_bytes), reference


def run_benchmark(case: BenchmarkCase, candidates: Iterable[str], *, warmup: int = 2,
                  repeats: int = 5) -> BenchmarkReport:
    """Measure reference and candidates independently and retain failed comparisons.

    Only owner-declared exclusions during preparation become skip records.
    Execution, comparison and cleanup exceptions propagate to the caller.
    """
    for label in ("name", "reference", "variable", "timing_scope"):
        _text(getattr(case, label), label)
    if type(warmup) is not int or warmup < 0 or type(repeats) is not int or repeats < 1:
        raise ValueError("warmup must be a nonnegative integer and repeats must be a positive integer")
    if isinstance(candidates, (str, bytes)):
        raise TypeError("candidates must be an iterable of names")
    names = tuple(candidates)
    for name in names:
        _text(name, "candidate")
    if len(set(names)) != len(names):
        raise ValueError("candidate names must be unique")
    conditions = _record(case.conditions)
    order = (case.reference, *(name for name in names if name != case.reference))
    results = []
    reference = None
    for name in order:
        if results and results[0].status != "reference":
            results.append(BenchmarkResult(name, "not_run", reason=f"Reference {case.reference!r} did not run"))
            continue
        result, reference = _measure_candidate(case, name, warmup, repeats, reference)
        results.append(result)
    return BenchmarkReport(case.name, case.reference, case.variable, conditions, case.timing_scope,
                           warmup, repeats, tuple(results))


__all__ = ["AccuracyCheck", "BenchmarkCase", "BenchmarkNotApplicable", "BenchmarkReport",
           "BenchmarkResult", "BenchmarkUnavailable", "PreparedBenchmark", "compare_tensors", "run_benchmark"]
