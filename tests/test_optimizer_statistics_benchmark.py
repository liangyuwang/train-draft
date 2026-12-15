"""Local statistics and partial reductions have separate mathematical boundaries."""
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.benchmarking import get_benchmark, run_benchmark
from tierweave.training import optimizers
from tierweave.training.optimizers import norms


class OptimizerStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.benchmark = get_benchmark(optimizers, "optimizer.gradient_statistics")

    def test_invalid_settings_fail_before_allocating_gradients(self):
        for options in ({"matrices": False}, {"rows": 0}, {"columns": -1},
                        {"dtype": "float16"}, {"mode": "unknown"}, {"flags": "unknown"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.benchmark.case(**options)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_all_modes_compare_fp32_statistics_to_a_separate_reference(self):
        import torch

        rng = torch.get_rng_state()
        for dtype in ("float32", "bfloat16"):
            for mode in ("finite", "squared_norm", "merge_max", "merge_sum"):
                with self.subTest(mode=mode, dtype=dtype):
                    case = self.benchmark.case(mode=mode, dtype=dtype, matrices=3, rows=2, columns=7)
                    report = run_benchmark(case, ["functional", "eager"], warmup=0, repeats=1, verify_timed=True)
                    self.assertEqual([item.status for item in report.results], ["reference", "passed", "passed"])
                    self.assertEqual(report.results[0].seconds, ())
                    expected = "float32" if mode.startswith("merge_") else dtype
                    self.assertEqual(report.conditions["input_dtype"], expected)
                    checks = {c.name: c.metrics for c in report.results[-1].checks}
                    self.assertEqual(checks["nonfinite"]["rtol"], 0)
                    self.assertEqual("squared_norm" in checks, mode in ("squared_norm", "merge_sum"))
                    for metrics in checks.values():
                        self.assertEqual(metrics["actual_dtype"], "torch.float32")
                        self.assertEqual(metrics["reference_dtype"], "torch.float64")
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_reference_promotes_bfloat16_before_squaring_and_reports_nonfinite_flags(self):
        import torch

        gradient = torch.tensor([[1.0, 0.0625]], dtype=torch.bfloat16)
        options = dict(matrices=1, rows=1, columns=2, dtype="bfloat16")
        values = {"gradient_0": gradient}
        result = self.benchmark.reference_outputs(values, **options)
        self.assertEqual(result["squared_norm"].item(), 1 + 1 / 256)
        self.assertEqual(result["nonfinite"].item(), 0)
        self.assertEqual(self.benchmark.reference_outputs(values, mode="finite", **options)["nonfinite"].item(), 0)
        for nonfinite in (float("inf"), float("nan")):
            gradient[0, 1] = nonfinite
            result = self.benchmark.reference_outputs(values, mode="finite", **options)
            self.assertEqual(result["nonfinite"].item(), 1.0)
            with self.assertRaises(ValueError):
                self.benchmark.reference_outputs(values, mode="squared_norm", **options)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_long_reductions_report_the_native_error_without_assuming_a_backend_specific_failure(self):
        import torch

        for dtype in ("float32", "bfloat16"):
            with self.subTest(dtype=dtype):
                options = dict(matrices=1, rows=1024, columns=1024, dtype=dtype, mode="squared_norm")
                case = self.benchmark.case(**options, seed=0, performance_baseline="functional")
                generate = self.benchmark.declaration.inputs(**options)["operands"]
                gradient = generate(torch, torch.Generator().manual_seed(0))["gradient_0"]
                expected = gradient.double().square().sum().item()
                native = torch.linalg.vector_norm(gradient, dtype=torch.float32).square().item()
                report = run_benchmark(case, ["functional", "eager"], warmup=0, repeats=1, verify_timed=True)
                reference, _, eager = report.results
                self.assertEqual(reference.status, "reference")
                checks = {c.name: c for c in eager.checks}
                self.assertTrue(checks["nonfinite"].passed)
                error = abs(native - expected)
                self.assertEqual(checks["squared_norm"].metrics["max_abs_error"], error)
                if error > 1e-5 * expected:
                    self.assertEqual(eager.status, "mismatch")
                    self.assertIsNone(report.to_dict()["results"][-1]["median_speedup"])
                else:
                    self.assertEqual(eager.status, "passed")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_flags_detect_constant_truncated_and_inexact_reductions(self):
        import torch

        def imprecise_count(values, **kwargs):
            result = sum(values)
            result[1] += 1e-5
            return result

        for mode, flags, broken in (
            ("finite", "clear", lambda *args, **kwargs: torch.ones(1)),
            ("merge_max", "clear", lambda *args, **kwargs: torch.ones(1)),
            ("merge_max", "auto", lambda values, **kwargs: sum(values)),
            ("merge_max", "auto", lambda values, **kwargs: values[0]),
            ("merge_sum", "auto", imprecise_count),
        ):
            case = self.benchmark.case(mode=mode, flags=flags)
            function = "finite_statistics" if mode == "finite" else "merge_statistics"
            with self.subTest(mode=mode, flags=flags), patch.object(norms, function, broken):
                report = run_benchmark(case, ["eager"], warmup=0, repeats=1, verify_timed=True)
                self.assertEqual(report.results[-1].status, "mismatch")
                self.assertEqual([c.name for c in report.results[-1].checks if not c.passed], ["nonfinite"])
