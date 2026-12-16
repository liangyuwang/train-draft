"""Stable timing is deterministic under a supplied clock and independent of tensor backends."""
from contextlib import contextmanager
from dataclasses import replace
from itertools import count
import sys
import unittest
from unittest.mock import MagicMock, call, patch

from tierweave.benchmarking import (
    AccuracyCheck, BenchmarkCase, BenchmarkUnavailable, Measurement, Metric, PreparedBenchmark, format_report,
    run_benchmark,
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

    def test_late_exclusion_keeps_the_environment_of_completed_rounds(self):
        @contextmanager
        def prepare(name):
            if self.order:
                raise BenchmarkUnavailable("provider unavailable")
            with self.case.prepare(name) as prepared:
                yield replace(prepared, metadata={**prepared.metadata, "device": "cpu", "provider": "first"})

        policy = Measurement("stable", rounds=2, min_seconds=0)
        with patch("tierweave.benchmarking.runner.perf_counter", side_effect=count()):
            report = run_benchmark(replace(self.case, prepare=prepare), ["x"], mode="performance",
                                   repeats=1, measurement=policy)
        result, = report.results
        self.assertEqual((result.status, result.reason), ("mismatch", "provider unavailable"))
        self.assertEqual(result.seconds, (1.,))
        self.assertEqual(result.metadata, {"times": [1], "device": "cpu", "provider": "first"})

    def test_stable_measurement_stops_when_the_provider_changes(self):
        @contextmanager
        def prepare(name):
            with self.case.prepare(name) as prepared:
                provider = "first" if len(self.order) == 1 else "replacement"
                yield replace(prepared, metadata={**prepared.metadata, "provider": provider})

        policy = Measurement("stable", rounds=3, min_seconds=0)
        with patch("tierweave.benchmarking.runner.perf_counter", side_effect=count()):
            report = run_benchmark(replace(self.case, prepare=prepare), ["x"], mode="performance",
                                   repeats=1, measurement=policy)
        self.assertFalse(report.passed)
        self.assertEqual(self.order, ["x", "x"])
        result, = report.results
        self.assertEqual(result.status, "mismatch")
        self.assertIn("conditions changed", result.reason)
        self.assertEqual(result.metadata["provider"], "first")
        self.assertEqual(result.metadata["times"], [1])
        self.assertEqual(result.seconds, (1.,))
        self.assertEqual(len(result.rounds), 1)
        self.assertTrue(all("x" not in column["ranks"] for column in report.to_dict()["metric_rankings"]))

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
        for policy in (Measurement(cuda_events=True), Measurement(resources=True)):
            with self.assertRaises(ValueError):
                run_benchmark(replace(self.case, conditions={"device": "cuda:-1"}), ["x"],
                              mode="performance", measurement=policy)
        self.assertFalse(self.order)

    def test_cuda_events_reject_narrowed_ordinals_before_using_a_stream(self):
        torch = MagicMock()
        torch.cuda.device_count.return_value = 300
        torch.device.return_value.index = 0  # A narrowed cuda:256 must not silently select cuda:0.
        with patch.dict(sys.modules, {"torch": torch}), self.assertRaisesRegex(BenchmarkUnavailable, "256"):
            run_benchmark(replace(self.case, conditions={"device": "cuda:256"}), ["x"],
                          mode="performance", warmup=0, measurement=Measurement(cuda_events=True))
        torch.cuda.current_stream.assert_not_called()
        torch.cuda.Event.assert_not_called()

    def test_cuda_events_follow_the_prepared_device_and_reject_conflicts_before_stream_lookup(self):
        torch = MagicMock()
        torch.cuda.device_count.return_value = 2
        torch.cuda.current_device.return_value = 0
        torch.device.side_effect = lambda kind, index: MagicMock(type=kind, index=index)
        torch.cuda.Event.return_value.elapsed_time.return_value = 1.

        @contextmanager
        def prepare(name):
            yield PreparedBenchmark(lambda: 1, metadata={"device": "cuda:1"})

        def measure(device):
            case = replace(self.case, prepare=prepare, conditions={"device": device})
            return run_benchmark(case, ["x"], mode="performance", warmup=0, repeats=1,
                                 measurement=Measurement(cuda_events=True))

        with patch.dict(sys.modules, {"torch": torch}):
            with self.assertRaises(ValueError):
                measure("cuda:0")
            torch.cuda.current_stream.assert_not_called()
            self.assertTrue(measure("cuda").passed)
        self.assertEqual(torch.cuda.current_stream.call_args.args[0].index, 1)

    def test_cuda_events_are_secondary_to_completion_time(self):
        torch = MagicMock()
        torch.cuda.device_count.return_value = 4
        torch.cuda.current_device.return_value = 2
        target = torch.device.return_value
        target.type, target.index = "cuda", 2
        start, end, stream = MagicMock(), MagicMock(), object()
        torch.cuda.Event.side_effect = (start, end)
        torch.cuda.current_stream.return_value = stream
        start.elapsed_time.return_value = 2.
        with patch.dict(sys.modules, {"torch": torch}), patch("tierweave.benchmarking.runner.perf_counter",
                                                             side_effect=[2., 3., 4., 6.]):
            report = run_benchmark(replace(self.case, conditions={"device": "cuda"}), ["x"],
                                   mode="performance", warmup=0, repeats=2, measurement=Measurement(cuda_events=True))
        torch.cuda.current_device.assert_called_once_with()
        torch.device.assert_called_once_with("cuda", 2)
        torch.cuda.current_stream.assert_called_once_with(target)
        self.assertEqual(start.record.call_args_list, [call(stream)] * 3)  # Setup and two timed calls.
        self.assertEqual(end.record.call_args_list, start.record.call_args_list)
        self.assertEqual(end.synchronize.call_count, 3)
        self.assertEqual(report.results[0].seconds, (1., 2.))
        self.assertEqual(report.results[0].cuda_seconds, (.002, .002))
