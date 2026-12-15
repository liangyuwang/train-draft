"""Reference comparisons through the public framework entry point."""
from contextlib import contextmanager, suppress
from dataclasses import replace
import importlib.util
import json
import unittest
from unittest.mock import Mock, patch

from tierweave.benchmarking import (
    AccuracyCheck, BenchmarkCase, BenchmarkNotApplicable, BenchmarkReport, BenchmarkUnavailable,
    PreparedBenchmark, compare_tensors, run_benchmark,
)


def exact(reference, actual):
    return [AccuracyCheck("output", actual == reference, "exact", {"difference": actual - reference})]


def workload(prepare, compare=exact):
    return BenchmarkCase("step", "baseline", "implementation", {"batch": 2},
                         "until data ready", prepare, compare)


class BenchmarkRunnerTests(unittest.TestCase):
    def test_excluded_report_requires_an_explicit_preparation_exclusion(self):
        options = dict(case="sum", reference="loop", variable="implementation", candidates=["loop", "builtin"],
                       conditions={"seed": 7}, warmup=0, repeats=1)
        with self.assertRaises(TypeError):
            BenchmarkReport.excluded(RuntimeError("execution failed"), **options)
        report = BenchmarkReport.excluded(BenchmarkNotApplicable("requires integers"), **options)
        self.assertEqual([(r.candidate, r.status) for r in report.results],
                         [("loop", "not_applicable"), ("builtin", "not_run")])

    def test_completion_reset_setup_and_checks_are_outside_or_inside_the_declared_boundary(self):
        ticks = 0
        closed = []
        calls = []
        validated = []

        @contextmanager
        def prepare(name):
            nonlocal ticks
            ticks += 100
            output = [0]
            ready = False

            def reset():
                nonlocal ticks
                ticks += 10
                output[0] = 2

            def run():
                nonlocal ticks, ready
                ticks += 1
                calls.append(name)
                ready = False
                output[0] *= 3
                return output

            def synchronize():
                nonlocal ticks, ready
                ticks += 2
                ready = True

            def snapshot(value):
                nonlocal ticks
                ticks += 20
                return value[0]

            def validate(value):
                nonlocal ticks
                self.assertTrue(ready)
                self.assertIs(value, output)
                self.assertEqual(value, [6])
                validated.append((name, calls.count(name)))
                ticks += 30

            try:
                yield PreparedBenchmark(run, synchronize, snapshot, reset, {"path": name},
                                        lambda: {"workspace": 0}, validate_sample=validate)
            finally:
                output.clear()
                closed.append(name)

        with patch("tierweave.benchmarking.runner.perf_counter", side_effect=lambda: ticks):
            report = run_benchmark(workload(prepare), ["alternate", "baseline"], warmup=1, repeats=2)
        baseline, alternate = report.results
        self.assertEqual(calls, ["baseline"] * 4 + ["alternate"] * 4)
        self.assertEqual(validated, [("baseline", 2), ("baseline", 3), ("alternate", 2), ("alternate", 3)])
        self.assertEqual(closed, ["baseline", "alternate"])
        self.assertEqual((baseline.status, alternate.status), ("reference", "passed"))
        self.assertEqual(alternate.seconds, (3, 3))
        self.assertEqual(alternate.peak_bytes, {"workspace": 0})
        data = json.loads(json.dumps(report.to_dict(), allow_nan=False))
        self.assertEqual(data["results"][1]["checks"][0]["metrics"], {"difference": 0})
        self.assertEqual(data["results"][1]["median_seconds"], 3)
        self.assertEqual(data["results"][1]["median_speedup"], 1.0)
        self.assertEqual(data["results"][1]["metadata"], {"path": "alternate"})

    def test_skipped_timed_step_cannot_pass_via_a_valid_separate_observation(self):
        @contextmanager
        def prepare(name):
            # Three measured runs followed by a valid untimed observation.
            steps = iter([2, None, 2, 2] if name == "skipped" else [2] * 4)

            def validate(value):
                if value is None:
                    raise RuntimeError("second update did not run")

            yield PreparedBenchmark(lambda: next(steps), validate_sample=validate)

        with patch("tierweave.benchmarking.runner.perf_counter", side_effect=range(18)):
            report = run_benchmark(workload(prepare), ["skipped", "valid"], warmup=0, repeats=3)
        _, skipped, valid = report.to_dict()["results"]
        self.assertEqual(skipped["status"], "mismatch")
        self.assertEqual(skipped["seconds"], [1, 1, 1])
        self.assertRegex(skipped["reason"], "Timed sample 2.*second update did not run")
        self.assertTrue(skipped["checks"][0]["passed"])
        self.assertIsNone(skipped["median_speedup"])
        self.assertEqual((valid["status"], valid["median_speedup"]), ("passed", 1.0))

    def test_failed_reference_samples_block_dependent_candidates(self):
        prepared = []

        @contextmanager
        def prepare(name):
            prepared.append(name)

            def validate(value):
                raise ValueError("stale version")

            yield PreparedBenchmark(lambda: 1, validate_sample=validate)

        report = run_benchmark(workload(prepare), ["a", "b"], warmup=0, repeats=2)
        self.assertEqual(prepared, ["baseline"])
        reference, *others = report.results
        self.assertEqual(reference.status, "mismatch")
        self.assertEqual(len(reference.seconds), 2)
        self.assertRegex(reference.reason, "Timed sample 1.*stale version")
        self.assertRegex(reference.reason, "Timed sample 2.*stale version")
        for result in others:
            self.assertEqual(result.status, "not_run")
            self.assertIn("failed sample validation", result.reason)
        self.assertTrue(all(r["median_speedup"] is None for r in report.to_dict()["results"]))

    def test_only_validation_errors_from_the_callback_become_mismatches(self):
        for stage, error in (("run", ValueError), ("synchronize", RuntimeError), ("validate_sample", TypeError)):
            closed = []

            @contextmanager
            def prepare(name):
                # The second synchronization completes a timed invocation.
                failure = error(stage)
                callbacks = {"run": lambda: 1, "validate_sample": lambda value: None}
                callbacks[stage] = Mock(side_effect=[None, failure] if stage == "synchronize" else failure)
                try:
                    yield PreparedBenchmark(**callbacks)
                finally:
                    closed.append(name)

            with self.subTest(stage=stage), self.assertRaisesRegex(error, stage):
                run_benchmark(workload(prepare), [], warmup=0, repeats=1)
            self.assertEqual(closed, ["baseline"])

    def test_validator_cannot_silently_return_false(self):
        @contextmanager
        def prepare(name):
            yield PreparedBenchmark(lambda: 1, validate_sample=lambda value: False)

        with self.assertRaisesRegex(TypeError, "validate_sample"):
            run_benchmark(workload(prepare), [], warmup=0, repeats=1)

    def test_verified_timing_checks_every_result_against_one_independent_reference(self):
        ticks = 0
        observed = []

        @contextmanager
        def prepare(name):
            values = iter([4] * 4 if name == "baseline" else [4, 4.0001, 4])
            buffer = []

            def run():
                nonlocal ticks
                ticks += 1
                buffer.append(next(values))
                return buffer

            def snapshot(value):
                nonlocal ticks
                ticks += 10
                return {name: value[0]}

            yield PreparedBenchmark(run, before_each=buffer.clear, snapshot=snapshot,
                                    validate_sample=lambda value: self.assertEqual(len(value), 1))

        def compare(expected, actual):
            nonlocal ticks
            ticks += 20
            observed.append(actual["candidate"])
            return exact(expected["baseline"], actual["candidate"])

        def compare_reference(expected, actual):
            return exact(expected["baseline"], actual["baseline"])

        case = replace(workload(prepare, compare), compare_reference=compare_reference)
        with patch("tierweave.benchmarking.runner.perf_counter", side_effect=lambda: ticks):
            report = run_benchmark(case, ["candidate"], warmup=0, repeats=3, verify_timed=True)
        self.assertIs(report.conditions["verify_timed"], True)
        self.assertEqual(observed, [4, 4.0001, 4])
        reference, candidate = report.results
        self.assertEqual((reference.status, candidate.status), ("reference", "mismatch"))
        self.assertTrue(reference.checks[0].passed)
        self.assertEqual(reference.seconds, (1, 1, 1))
        self.assertEqual(candidate.seconds, (1, 1, 1))
        self.assertRegex(candidate.reason, "Timed sample 2.*output")
        self.assertFalse(candidate.checks[0].passed)
        self.assertAlmostEqual(candidate.checks[0].metrics["difference"], .0001)
        self.assertIsNone(report.to_dict()["results"][1]["median_speedup"])

    def test_verified_reference_does_not_use_its_only_timed_sample_as_truth(self):
        @contextmanager
        def prepare(name):
            self.assertEqual(name, "baseline")
            values = iter([1., 1.001])
            yield PreparedBenchmark(lambda: next(values), validate_sample=lambda value: None)

        case = replace(workload(prepare), compare_reference=exact)
        reference, candidate = run_benchmark(case, ["candidate"], warmup=0, repeats=1,
                                             verify_timed=True).results
        self.assertEqual((reference.status, candidate.status), ("mismatch", "not_run"))
        self.assertRegex(reference.reason, "Timed sample 1.*output")
        self.assertFalse(reference.checks[0].passed)

    def test_verified_timing_requires_declared_reference_checks_and_each_validator(self):
        @contextmanager
        def prepare(name):
            validator = (lambda value: None) if name == "baseline" else None
            yield PreparedBenchmark(lambda: 1, validate_sample=validator)

        case = workload(prepare)
        with self.assertRaisesRegex(TypeError, "verify_timed"):
            run_benchmark(case, [], verify_timed=1)
        with self.assertRaisesRegex(ValueError, "compare_reference"):
            run_benchmark(case, [], verify_timed=True)
        with self.assertRaisesRegex(ValueError, "validate_sample.*candidate"):
            run_benchmark(replace(case, compare_reference=exact), ["candidate"], verify_timed=True)

    def test_verified_timing_skips_snapshot_for_a_structurally_invalid_sample(self):
        @contextmanager
        def prepare(name):
            values = iter([1, 1, 1] if name == "baseline" else [None, 1])

            def validate(value):
                if value is None:
                    raise RuntimeError("missing output")

            yield PreparedBenchmark(lambda: next(values), snapshot=int, validate_sample=validate)

        case = replace(workload(prepare), compare_reference=exact)
        result = run_benchmark(case, ["candidate"], warmup=0, repeats=2, verify_timed=True).results[-1]
        self.assertEqual((result.status, len(result.seconds)), ("mismatch", 2))
        self.assertRegex(result.reason, "Timed sample 1.*missing output")
        self.assertTrue(result.checks[0].passed)

    def test_preserves_mismatch_samples_and_distinct_skip_reasons(self):
        @contextmanager
        def prepare(name):
            if name == "uninstalled":
                raise BenchmarkUnavailable("missing library")
            if name == "different":
                raise BenchmarkNotApplicable("different semantics")
            yield PreparedBenchmark(lambda: int(name == "alternate"))

        case = workload(prepare)
        report = run_benchmark(case, ["uninstalled", "different", "alternate"], warmup=0, repeats=1)
        _, missing, different, mismatch = report.results
        self.assertEqual((missing.status, missing.reason), ("unavailable", "missing library"))
        self.assertEqual((different.status, different.reason), ("not_applicable", "different semantics"))
        self.assertEqual((mismatch.status, mismatch.checks[0].metrics), ("mismatch", {"difference": 1}))
        self.assertEqual(len(mismatch.seconds), 1)
        self.assertIsNone(mismatch.peak_bytes)
        self.assertTrue(all(item["median_speedup"] is None for item in report.to_dict()["results"]))
        skipped = run_benchmark(replace(case, reference="uninstalled"), ["alternate"])
        self.assertEqual([r.status for r in skipped.results], ["unavailable", "not_run"])

    def test_native_errors_propagate_after_cleanup(self):
        closed = []

        @contextmanager
        def prepare(name):
            def fail():
                raise BenchmarkUnavailable("failure after preparation")

            try:
                with suppress(BenchmarkUnavailable):
                    yield PreparedBenchmark(fail)
            finally:
                closed.append(name)

        with self.assertRaisesRegex(BenchmarkUnavailable, "after preparation"):
            run_benchmark(workload(prepare), ["alternate"])
        self.assertEqual(closed, ["baseline"])

    def test_owner_reusing_output_storage_cannot_overwrite_the_reference(self):
        buffer = []

        @contextmanager
        def prepare(name):
            def run():
                buffer[:] = [0 if name == "baseline" else 1]
                return buffer
            yield PreparedBenchmark(run)

        case = workload(prepare, lambda ref, actual: exact(ref[0], actual[0]))
        result = run_benchmark(case, ["candidate"], repeats=1).results[-1]
        self.assertEqual(result.status, "mismatch")
        self.assertEqual(result.checks[0].metrics["difference"], 1)

    def test_empty_or_duplicate_checks_cannot_qualify_a_candidate(self):
        @contextmanager
        def prepare(name):
            yield PreparedBenchmark(lambda: 1)

        for checks in ([], exact(1, 1) * 2):
            with self.subTest(checks=checks), self.assertRaises(ValueError):
                run_benchmark(workload(prepare, lambda ref, actual: checks), ["candidate"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class TensorComparisonTests(unittest.TestCase):
    def test_records_nonfinite_and_checks_relative_to_reference(self):
        import torch

        ref = torch.tensor([2., 0., 4., float("inf")])
        actual = torch.tensor([3., .1, 8., float("inf")])
        check = compare_tensors("output", ref, actual, rtol=.5, atol=.11)
        self.assertFalse(check.passed)
        self.assertEqual(check.metrics["mismatched"], 2)
        self.assertEqual(check.metrics["nonfinite"], 1)
        self.assertIsNone(check.metrics["max_abs_error"])
        json.dumps(check.metrics, allow_nan=False)
        self.assertEqual(compare_tensors("output", ref[:3], actual[:3], rtol=.5,
                                         atol=.11).metrics["max_abs_error"], 4)

    def test_shapes_and_dtypes_are_checked_before_arithmetic(self):
        import torch

        reference = torch.ones(2)
        for actual in (reference[:1], reference.double()):
            self.assertFalse(compare_tensors("output", reference, actual, rtol=0., atol=0.).passed)
        empty = reference[:0]
        self.assertTrue(compare_tensors("output", empty, empty, rtol=0., atol=0.).passed)
