"""Command selection, reproducibility and machine-readable benchmark results."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import unittest
from unittest.mock import patch

from scripts.benchmark import main
from tierweave.benchmarking import BenchmarkReport, BenchmarkResult


class BenchmarkCommandTests(unittest.TestCase):
    def test_inspect_and_compare_registered_options(self):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["options", "training"]), 0)
        self.assertIn("engine.coalescing_mode", [o["name"] for o in json.loads(output.getvalue())["options"]])
        for candidate, expected in (('{"offload.grad":true}', 0),
                                    ('{"offload.weight":true,"offload.master_weight":false}', 1)):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(["options", "offload", "--candidate", candidate]), expected)
            comparison = json.loads(output.getvalue())
            if expected:
                self.assertIsNone(comparison["changes"])
                self.assertFalse(comparison["candidate"]["valid"])
            else:
                change, = comparison["changes"]
                self.assertEqual((change["name"], change["reference"], change["candidate"]),
                                 ("offload.grad", False, True))
                self.assertEqual(comparison["candidate"]["issues"][0]["code"], "offload_rounding_difference")

    def invoke(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            status = main([*args, "--warmup", "0", "--repeats", "1"])
        return status, json.loads(output.getvalue())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_real_cases_share_the_report_format_and_preserve_rng(self):
        import torch

        rng = torch.get_rng_state()
        cases = (
            (("rms-norm", "--mode", "decode", "--shape", "2", "1", "8"), "rms_norm", "torch_rms_norm"),
            (("attention-training", "--shape", "2", "4", "8", "--heads", "2"), "eager", "sdpa"),
            (("prefix-reuse", "--prompt-length", "5", "--steps", "2", "--branches", "3",
              "--page-size", "2"), "independent", "fork"),
        )
        for args, reference, candidate in cases:
            with self.subTest(command=args[0]):
                status, report = self.invoke(*args, "--seed", "123")
                self.assertEqual(status, 0)
                self.assertEqual(report["schema_version"], 1)
                self.assertEqual(report["reference"], reference)
                self.assertEqual(report["conditions"]["seed"], 123)
                results = {r["candidate"]: r for r in report["results"]}
                self.assertEqual(results[reference]["status"], "reference")
                self.assertEqual(results[candidate]["status"], "passed")
                self.assertEqual(len(results[candidate]["seconds"]), 1)
                self.assertTrue(results[candidate]["checks"])
                if candidate == "fork":
                    self.assertEqual(report["conditions"]["num_pages"], 12)
                    self.assertEqual(results[candidate]["metadata"]["kv_pages"], 8)
                torch.testing.assert_close(torch.get_rng_state(), rng)

    def test_mismatch_or_unavailable_reference_returns_failure_with_report(self):
        for results in ((BenchmarkResult("rms_norm", "reference"), BenchmarkResult("other", "mismatch", (0.1,))),
                        (BenchmarkResult("rms_norm", "unavailable", reason="missing device"),)):
            report = BenchmarkReport("norm", "rms_norm", "implementation", {}, "forward", 0, 1, results)
            with patch("tierweave.benchmarking.run_benchmark", return_value=report):
                status, body = self.invoke("rms-norm")
            self.assertEqual(status, 1)
            self.assertEqual(body, report.to_dict())

    def test_prefix_preparation_failure_keeps_the_single_report_and_speedup_verdict(self):
        with patch.dict("sys.modules", {"torch": None}):
            status, body = self.invoke("prefix-reuse", "--branches", "3", "--steps", "0", "--min-speedup", "1.1")
        self.assertEqual(status, 1)
        self.assertFalse(body["performance_passed"])
        self.assertEqual(body["conditions"]["branches"], 3)
        self.assertEqual(body["conditions"]["decode_steps"], 0)
        self.assertEqual([(r["candidate"], r["status"]) for r in body["results"]],
                         [("independent", "unavailable"), ("fork", "not_run")])
        self.assertTrue(all(r["median_speedup"] is None for r in body["results"]))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_performance_threshold_times_the_ordinary_baseline_without_numerical_checks(self):
        for selected in ((), ("--implementation", "float32", "--implementation", "bfloat16")):
            with self.assertWarnsRegex(RuntimeWarning, "BF16 gradient storage"):
                status, body = self.invoke("gradient-accumulation", "--mode", "performance",
                                           "--min-speedup", "0.000001", "--elements", "16", *selected)
            self.assertEqual(status, 0)
            self.assertEqual(body["performance_baseline"], "float32")
            self.assertTrue(body["performance_passed"])
            self.assertTrue(all(r["status"] == "measured" and not r["checks"] for r in body["results"]))
            self.assertGreater(body["results"][-1]["median_speedup"], 0)

    def test_requested_speedup_requires_an_eligible_measured_candidate(self):
        reference = BenchmarkResult("rms_norm", "reference", (4, 5, 6))
        optional = BenchmarkResult("optional", "unavailable", reason="missing library")
        for candidates, expected in (((optional,), 1),
                                     ((optional, BenchmarkResult("other", "passed", (1, 2, 6))), 0),
                                     ((BenchmarkResult("other", "passed", (0,)),), 1),
                                     ((BenchmarkResult("other", "passed", (3,)),), 1),
                                     ((BenchmarkResult("other", "mismatch", (1,)),), 1)):
            report = BenchmarkReport("norm", "rms_norm", "implementation", {}, "forward", 0, 1,
                                     (reference, *candidates))
            with patch("tierweave.benchmarking.run_benchmark", return_value=report):
                status, body = self.invoke("rms-norm", "--min-speedup", "2.5")
            self.assertEqual(status, expected)
            self.assertEqual(body["performance_passed"], expected == 0)
            self.assertEqual(body["min_speedup"], 2.5)
            if status == 0:
                self.assertEqual(body["results"][-1]["median_speedup"], 2.5)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_precision_case_records_accuracy_failure_and_registered_option(self):
        with self.assertWarnsRegex(RuntimeWarning, "BF16 gradient storage"):
            status, report = self.invoke("gradient-accumulation", "--atol", "0", "--elements", "64")
        self.assertEqual(status, 1)
        self.assertEqual(report["conditions"]["configuration"]["changes"][0]["name"], report["variable"])
        self.assertEqual(report["results"][-1]["status"], "mismatch")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_training_step_reports_completed_work_for_offload_options(self):
        import torch

        rng = torch.get_rng_state()
        for option_args, option in (((), "offload.weight"), (("--option", "offload.grad"), "offload.grad")):
            with self.subTest(option=option):
                status, report = self.invoke("training-step", *option_args, "--microbatches", "2",
                                             "--batch-size", "2", "--width", "4", "--seed", "123")
                self.assertEqual(status, 0)
                self.assertEqual(report["reference"], "baseline")
                self.assertEqual(report["variable"], option)
                self.assertEqual(report["conditions"]["seed"], 123)
                self.assertEqual([change["name"] for change in report["conditions"]["configuration"]["changes"]],
                                 [option])
                results = {result["candidate"]: result for result in report["results"]}
                self.assertEqual(results["baseline"]["status"], "reference")
                self.assertEqual(results[option]["status"], "passed")
                for result in results.values():
                    self.assertEqual(len(result["seconds"]), 1)
                    self.assertTrue(result["metadata"]["tensor_bytes"])
                    self.assertIsInstance(result["peak_bytes"], dict)
                self.assertTrue(results[option]["checks"])
                torch.testing.assert_close(torch.get_rng_state(), rng)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_training_step_precision_mismatch_keeps_completed_timings(self):
        option = "precision.grad_storage_dtype"
        with self.assertWarnsRegex(RuntimeWarning, "BF16 gradient storage"):
            status, report = self.invoke("training-step", "--option", option, "--microbatches", "2",
                                         "--batch-size", "2", "--width", "4", "--rtol", "0", "--atol", "0")
        self.assertEqual(status, 1)
        self.assertEqual(report["variable"], option)
        self.assertEqual(report["conditions"]["configuration"]["changes"][0]["name"], option)
        candidate = report["results"][-1]
        self.assertEqual(candidate["candidate"], option)
        self.assertEqual(candidate["status"], "mismatch")
        self.assertEqual(len(candidate["seconds"]), 1)
        self.assertTrue(candidate["checks"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_training_step_json_configurations_report_all_effective_changes(self):
        cases = (
            ("gpt", ("--reference", '{"offload.weight":true,"engine.prefetch_depth":1}',
                     "--candidate", '{"offload.weight":true,"engine.prefetch_depth":2}'),
             {"engine.prefetch_depth": (1, 2)}),
            ("linear", ("--candidate", '{"offload.grad":true,"engine.grad_transfer_window":1}'),
             {"offload.grad": (False, True), "engine.grad_transfer_window": (2, 1)}),
        )
        for workload, configurations, expected in cases:
            with self.subTest(workload=workload):
                status, report = self.invoke("training-step", "--workload", workload, *configurations,
                                             "--microbatches", "2", "--batch-size", "2", "--width", "8")
                self.assertEqual(status, 0)
                self.assertEqual(report["reference"], "baseline")
                self.assertEqual(report["variable"], "configuration")
                changes = report["conditions"]["configuration"]["changes"]
                self.assertEqual({change["name"]: (change["reference"], change["candidate"]) for change in changes},
                                 expected)
                candidate = report["results"][-1]
                self.assertEqual(candidate["candidate"], "configuration")
                self.assertEqual(candidate["status"], "passed")
                self.assertEqual(len(candidate["seconds"]), 1)
                self.assertTrue(candidate["checks"])

    def test_training_step_invalid_json_fails_with_diagnostic(self):
        for candidate in ("{", "[]", '{"unknown.setting":true}'):
            output, errors = io.StringIO(), io.StringIO()
            with self.subTest(candidate=candidate), redirect_stdout(output), redirect_stderr(errors):
                status = main(["training-step", "--candidate", candidate, "--warmup", "0", "--repeats", "1"])
                self.assertEqual(status, 1)
                self.assertEqual(output.getvalue(), "")
                self.assertIn("benchmark:", errors.getvalue())

    def test_invalid_configuration_fails_before_execution(self):
        for args in (("prefix-reuse", "--branches", "1"), ("prefix-reuse", "--steps", "-1"),
                     ("rms-norm", "--atol", "nan"), ("attention-training", "--repeats", "0"),
                     ("attention-training", "--min-speedup", "inf"), ("rms-norm", "--min-speedup", "0"),
                     ("training-step", "--width", "0"), ("training-step", "--microbatches", "0"),
                     ("training-step", "--batch-size", "-1"), ("training-step", "--option", "offload.master_weight"),
                     ("training-step", "--workload", "unknown"), ("training-step", "--reference", "{}"),
                     ("training-step", "--option", "offload.weight", "--candidate", "{}"),
                     ("training-step", "--option", "offload.grad", "--reference", "{}", "--candidate", "{}")):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args)


if __name__ == "__main__":
    unittest.main()
