"""Reference comparisons through the public framework entry point."""
from contextlib import contextmanager, suppress
from dataclasses import replace
import importlib.util
import json
import unittest
from unittest.mock import patch

from tierweave.benchmarking import (
    AccuracyCheck, BenchmarkCase, BenchmarkNotApplicable, BenchmarkUnavailable,
    PreparedBenchmark, compare_tensors, run_benchmark,
)


def exact(reference, actual):
    return [AccuracyCheck("output", actual == reference, "exact", {"difference": actual - reference})]


def workload(prepare, compare=exact):
    return BenchmarkCase("step", "baseline", "implementation", {"batch": 2},
                         "until data ready", prepare, compare)


class BenchmarkRunnerTests(unittest.TestCase):
    def test_completion_reset_setup_and_checks_are_outside_or_inside_the_declared_boundary(self):
        ticks = 0
        closed = []
        calls = []

        @contextmanager
        def prepare(name):
            nonlocal ticks
            ticks += 100
            output = [0]

            def reset():
                nonlocal ticks
                ticks += 10
                output[0] = 2

            def run():
                nonlocal ticks
                ticks += 1
                calls.append(name)
                output[0] *= 3
                return output

            def synchronize():
                nonlocal ticks
                ticks += 2

            def snapshot(value):
                nonlocal ticks
                ticks += 20
                return value[0]

            try:
                yield PreparedBenchmark(run, synchronize, snapshot, reset, {"path": name},
                                        lambda: {"workspace": 0})
            finally:
                output.clear()
                closed.append(name)

        with patch("tierweave.benchmarking.runner.perf_counter", side_effect=lambda: ticks):
            report = run_benchmark(workload(prepare), ["alternate", "baseline"], warmup=1, repeats=2)
        baseline, alternate = report.results
        self.assertEqual(calls, ["baseline"] * 4 + ["alternate"] * 4)
        self.assertEqual(closed, ["baseline", "alternate"])
        self.assertEqual((baseline.status, alternate.status), ("reference", "passed"))
        self.assertEqual(alternate.seconds, (3, 3))
        self.assertEqual(alternate.peak_bytes, {"workspace": 0})
        data = json.loads(json.dumps(report.to_dict(), allow_nan=False))
        self.assertEqual(data["results"][1]["checks"][0]["metrics"], {"difference": 0})
        self.assertEqual(data["results"][1]["median_seconds"], 3)
        self.assertEqual(data["results"][1]["median_speedup"], 1.0)
        self.assertEqual(data["results"][1]["metadata"], {"path": "alternate"})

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
