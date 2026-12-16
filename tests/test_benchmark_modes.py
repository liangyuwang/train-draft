"""Ensure independent numerical observations and completed timing runs."""
from contextlib import contextmanager, nullcontext, redirect_stdout
from dataclasses import replace
import importlib.util
import io
import json
import unittest
from unittest.mock import patch

from scripts.benchmark import main
from tierweave.benchmarking import (
    AccuracyCheck, BenchmarkCase, Metric, PreparedBenchmark, format_report, run_benchmark,
)


class BenchmarkModes(unittest.TestCase):
    def setUp(self):
        self.calls = []

        @contextmanager
        def prepare(name):
            self.calls.append(("check", name))
            yield PreparedBenchmark(lambda: 2, validate_sample=lambda value: None)

        @contextmanager
        def timing(name):
            self.calls.append(("time", name))
            yield PreparedBenchmark(lambda: 2, snapshot=lambda _: self.fail("unexpected snapshot"),
                                    validate_sample=lambda value: self.calls.append(("validated", name)))

        def check(left, right):
            return [AccuracyCheck("match", left == right, "exact", {})]

        self.case = BenchmarkCase("test", "slow", "impl", {}, "completed", prepare, check, check,
                                  prepare_timing=timing)

    def test_accuracy_never_starts_a_timer(self):
        with patch("tierweave.benchmarking.runner.perf_counter", side_effect=AssertionError):
            report = run_benchmark(self.case, ["fast"], mode="accuracy")
        self.assertTrue(report.passed)
        self.assertEqual((report.warmup, report.repeats), (0, 0))
        self.assertEqual(self.calls, [("check", "slow"), ("check", "fast")])
        self.assertTrue(all(not row.seconds and row.checks for row in report.results))

    def test_performance_needs_no_anchor_but_checks_each_sample(self):
        case = replace(self.case, prepare_reference=lambda: self.fail("unexpected oracle"))
        report = run_benchmark(case, ["fast"], mode="performance", repeats=2)
        self.assertTrue(report.passed)
        self.assertEqual(self.calls, [("time", "fast"), ("validated", "fast"), ("validated", "fast")])
        self.assertIn("accuracy unverified", format_report(report))
        self.assertFalse(report.to_dict()["accuracy_requested"])
        self.assertEqual(report.results[0].status, "measured")
        self.assertFalse(report.results[0].checks)

    def test_both_preflights_all_names_then_uses_fresh_contexts(self):
        report = run_benchmark(self.case, ["fast"], mode="both", repeats=1)
        self.assertTrue(report.passed)
        self.assertEqual(self.calls[:3], [("check", "slow"), ("check", "fast"), ("time", "slow")])
        self.assertTrue(all(row.checks and len(row.seconds) == 1 for row in report.results))

    def test_timing_cannot_inherit_checks_from_a_different_execution(self):
        for first, current in (
            ({"implementation": "checked"}, {"implementation": "replacement"}),
            ({"settings": {"enabled": False}}, {"settings": {"enabled": 0}}),
            ({"environment": {"runtime": "v1"}}, {}),
            ({}, {"cuda_version": None}),
        ):
            with self.subTest(first=first, current=current):
                def prepare(name):
                    return nullcontext(PreparedBenchmark(lambda: 2, metadata=first if name == "fast" else {}))

                def timing(name):
                    return nullcontext(PreparedBenchmark(lambda: 0 if name == "fast" else 2,
                                                         metadata=current if name == "fast" else {}))

                case = replace(self.case, prepare=prepare, prepare_timing=timing)
                report = run_benchmark(case, ["fast"], mode="both", warmup=0, repeats=1)
                baseline, fast = report.results
                self.assertFalse(report.passed)
                self.assertEqual((baseline.status, fast.status), ("reference", "mismatch"))
                self.assertIn("conditions changed", fast.reason)
                self.assertEqual(fast.metadata, first)
                self.assertTrue(fast.checks[0].passed)
                self.assertEqual(fast.seconds, ())
                self.assertTrue(all("fast" not in column["ranks"] for column in report.to_dict()["metric_rankings"]))

    def test_timing_can_add_observations_and_reorder_settings(self):
        def prepare(name):
            return nullcontext(PreparedBenchmark(lambda: 2, metadata={
                "settings": {"tile": 4, "cache": True}, "cache_hits": 0, "tasks": 2}))

        def timing(name):
            return nullcontext(PreparedBenchmark(lambda: 2, metadata={
                "settings": {"cache": True, "tile": 4}, "cache_hits": 3, "ttft_seconds": [.1]}))

        report = run_benchmark(replace(self.case, prepare=prepare, prepare_timing=timing), ["fast"], mode="both")
        self.assertTrue(report.passed)
        metadata = report.results[-1].metadata
        self.assertEqual((metadata["tasks"], metadata["cache_hits"], metadata["ttft_seconds"]), (2, 3, [.1]))

    def test_timing_can_add_a_rate_but_cannot_change_preflight_work(self):
        rate = Metric("rate", "items/s", "Items per call", amount=2)

        def timing(name):
            return nullcontext(PreparedBenchmark(lambda: 2, metrics=(rate,)))

        case = replace(self.case, prepare_timing=timing)
        report = run_benchmark(case, ["fast"], mode="both", warmup=0, repeats=1)
        self.assertTrue(report.passed)
        self.assertEqual(report.results[1].metrics, (rate,))
        for changed in ("slow", "fast"):
            def prepare(name):
                metric = replace(rate, amount=1) if name == changed else rate
                return nullcontext(PreparedBenchmark(lambda: 2, metrics=(metric,)))

            with self.subTest(changed=changed):
                report = run_benchmark(replace(case, prepare=prepare), ["fast"], mode="both", warmup=0, repeats=1)
                result = next(row for row in report.results if row.candidate == changed)
                self.assertEqual((result.status, result.seconds), ("mismatch", ()))
                self.assertFalse(report.passed)
                self.assertTrue(all(changed not in col["ranks"] for col in report.to_dict()["metric_rankings"]))

    def test_preflight_samples_cannot_fill_a_missing_timing_metric(self):
        @contextmanager
        def prepare(name):
            yield PreparedBenchmark(lambda: 2, metadata={"wait": [99], "shape": [2]})

        metric = Metric("wait_time", "s", "Queue wait", source="wait", direction="lower", kind="measured")
        report = run_benchmark(replace(self.case, prepare=prepare, metrics=(metric,)), ["fast"], mode="both")
        self.assertEqual([item["name"] for item in report.to_dict()["metric_rankings"]], ["latency"])
        self.assertEqual(report.results[-1].metadata, {"shape": [2]})

    def test_validation_failure_never_becomes_a_pass(self):
        @contextmanager
        def broken(name):
            def validate(_):
                raise ValueError("missing completion")
            yield PreparedBenchmark(lambda: 2, validate_sample=validate)
        for mode in ("both", "performance"):
            report = run_benchmark(replace(self.case, prepare_timing=broken), ["fast"], mode=mode)
            self.assertFalse(report.passed)
            self.assertEqual(report.results[0].status, "mismatch")
            self.assertTrue(all(row["median_speedup"] is None for row in report.to_dict()["results"]))
        with self.assertRaises(ValueError):
            run_benchmark(self.case, ["fast"], mode="performance", verify_timed=True)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_cli_selects_only_requested_implementation_including_eager(self):
        for name in ("sdpa", "eager"):
            with redirect_stdout(io.StringIO()) as out:
                status = main(["run", "--builtin", "--name", "causal_attention_training", "--mode",
                               "performance", "--implementation", name, "--warmup", "0", "--repeats", "1"])
            self.assertEqual(status, 0)
            report, = json.loads(out.getvalue())["reports"]
            self.assertEqual(report["mode"], "performance")
            self.assertEqual([row["candidate"] for row in report["results"]], [name])
