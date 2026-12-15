"""Stable timing is deterministic under a supplied clock and independent of tensor backends."""
from contextlib import contextmanager
from dataclasses import replace
from itertools import count
import unittest
from unittest.mock import MagicMock, patch

from tierweave.benchmarking import (
    AccuracyCheck, BenchmarkCase, Measurement, Metric, PreparedBenchmark, format_report, run_benchmark,
)
from tierweave.benchmarking.measurement import variability


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        self.order = []

        @contextmanager
        def prepare(name):
            self.order.append(name)
            times = []
            yield PreparedBenchmark(lambda: 1, validate_sample=lambda value: times.append(value),
                                    metadata={"times": times},
                                    metrics=(Metric("time", "s", "Time observed by owner", source="times"),))

        def check(a, b):
            return [AccuracyCheck("value", a == b, "equal", {})]

        self.case = BenchmarkCase("trial", "base", "impl", {}, "step", prepare, check, check)

    def test_stable_rounds_reverse_prepare_order_and_aggregate_observations(self):
        policy = Measurement("stable", rounds=2, min_seconds=10)
        with patch("tierweave.benchmarking.runner.perf_counter", side_effect=count()):
            report = run_benchmark(self.case, ["other"], mode="both", repeats=2, measurement=policy)
        self.assertEqual(self.order, ["base", "other", "base", "other", "other", "base"])
        self.assertTrue(report.passed)
        for row in report.results:
            self.assertEqual(row.seconds, (1,) * 10)
            self.assertEqual(row.metadata["times"], [1] * 10)
            self.assertEqual([r["warmup"] for r in row.rounds], [5, 5])
            self.assertEqual(row.to_dict()["variability"]["median_ci95_seconds"], [1, 1])
        self.assertIn("Median 95% CI", format_report(report))

    def test_warmup_has_a_cap_and_small_samples_do_not_claim_confidence(self):
        stream = (x for i in range(22) for x in (0, 1 + i % 2))
        with patch("tierweave.benchmarking.runner.perf_counter", side_effect=stream):
            report = run_benchmark(self.case, ["x"], mode="performance", repeats=2,
                                   measurement=Measurement("stable", rounds=1, min_seconds=0))
        self.assertFalse(report.results[0].rounds[0]["converged"])
        self.assertIn("cap", format_report(report))
        self.assertIsNone(variability([0])["cv"])
        self.assertIsNone(variability([.1, .2])["median_ci95_seconds"])
        self.assertGreater(variability([.1, .2])["cv"], 0)

    def test_repeated_failures_fit_the_group_diagnostic_limit(self):
        @contextmanager
        def prepare(name):
            def invalid(value):
                raise ValueError("invalid" * 1000)
            yield PreparedBenchmark(lambda: 1, validate_sample=invalid)

        report = run_benchmark(replace(self.case, prepare=prepare), ["x"], mode="performance", repeats=11)
        self.assertFalse(report.passed)
        self.assertIn("11 failures in total", report.results[0].reason)
        self.assertLess(len(report.results[0].reason), 5000)

    def test_bad_preflight_retains_evidence_and_stops_before_timing(self):
        def mismatch(a, b):
            return [AccuracyCheck("anchor", False, "independent", {})]
        report = run_benchmark(replace(self.case, compare_reference=mismatch), ["other"], mode="both")
        self.assertEqual(self.order, ["base"])
        self.assertEqual([r.status for r in report.results], ["mismatch", "not_run"])
        self.assertIn("anchor", report.results[0].reason)

    def test_invalid_timing_combinations_stop_before_setup(self):
        for config in (dict(rounds=2), dict(min_seconds=-1), dict(profile="other"),
                       dict(rounds=True), dict(profile="stable", min_seconds=float("nan"))):
            with self.assertRaises(ValueError):
                Measurement(**config)
        for mode, policy in (("accuracy", Measurement("stable")), ("performance", Measurement(cuda_events=True))):
            with self.assertRaises(ValueError):
                run_benchmark(self.case, ["x"], mode=mode, measurement=policy)
        self.assertFalse(self.order)

    def test_cuda_events_are_secondary_to_completion_time(self):
        start, end, stream = MagicMock(), MagicMock(), object()
        start.elapsed_time.return_value = 2.
        with patch("tierweave.benchmarking.runner.prepare_events", return_value=(start, end, stream)), \
                patch("tierweave.benchmarking.runner.perf_counter", side_effect=[2., 3.]):
            report = run_benchmark(replace(self.case, conditions={"device": "cuda:0"}), ["x"],
                                   mode="performance", warmup=0, repeats=1, measurement=Measurement(cuda_events=True))
        start.record.assert_called_once_with(stream)
        end.record.assert_called_once_with(stream)
        end.synchronize.assert_called_once()
        self.assertEqual(report.results[0].seconds, (1.,))
        self.assertEqual(report.results[0].cuda_seconds, (.002,))
