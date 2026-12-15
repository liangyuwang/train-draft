"""Command-level checks for discovery and development benchmark sweeps."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.benchmark import main
from tierweave.benchmarking import AccuracyCheck, BenchmarkReport, BenchmarkResult


ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = "examples/benchmarking/defaults.json"


class BenchmarkSuiteCommandTests(unittest.TestCase):
    def invoke(self, *args, expected=0):
        output, errors = io.StringIO(), io.StringIO()
        with patch("scripts.benchmark.source_metadata", return_value={"revision": "test"}), \
                redirect_stdout(output), redirect_stderr(errors):
            status = main(list(args))
        self.assertEqual(status, expected, errors.getvalue() or output.getvalue()[:500])
        return output.getvalue()

    def test_list_exposes_every_sweep_point_in_text_and_json(self):
        rows = json.loads(self.invoke("list", "--format", "json"))
        labels = [row["label"] for row in rows if row["manifest"] == DEFAULTS and row["name"] == "weight_prefetch"]
        self.assertEqual(labels, [f"weight_prefetch  engine.prefetch_depth 1 -> {depth}" for depth in (2, 4)])
        listing = self.invoke("list")
        for label in labels:
            self.assertIn(f"{DEFAULTS}  {label}", listing)

    def test_run_rejects_tolerance_and_policy_overrides_before_evaluation(self):
        with patch("tierweave.benchmarking.run_manifest") as evaluate:
            for key, value in (("--rtol", "1"), ("--atol", "1"), ("--policy", "unknown")):
                with self.subTest(key=key), self.assertRaises(SystemExit) as rejected:
                    self.invoke("run", str(ROOT / DEFAULTS), key, value)
                self.assertEqual(rejected.exception.code, 2)
            evaluate.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_real_cpu_sweep_runs_both_gpt_prefetch_depths_against_one(self):
        body = json.loads(self.invoke("run", str(ROOT / DEFAULTS), "--name", "weight_prefetch",
                                      "--device", "cpu", "--warmup", "0", "--repeats", "1"))
        self.assertEqual(body["policy"], "development")
        self.assertTrue(body["passed"])
        for report, depth in zip(body["reports"], (2, 4), strict=True):
            conditions = report["conditions"]
            self.assertEqual(conditions["workload_id"], "training.gpt.adamw_step")
            self.assertEqual(conditions["experiment"], "weight_prefetch")
            self.assertEqual(conditions["revision"], "test")
            change, = conditions["configuration"]["changes"]
            self.assertEqual((change["name"], change["reference"], change["candidate"]),
                             ("engine.prefetch_depth", 1, depth))
            reference, candidate = report["results"]
            self.assertEqual((reference["status"], candidate["status"]), ("reference", "passed"))
            self.assertEqual([len(item["seconds"]) for item in report["results"]], [1, 1])
            self.assertTrue({c["name"]: c["passed"] for c in candidate["checks"]}["window_effect"])

    def test_removed_official_command_and_ambiguous_override_are_rejected(self):
        for args in (("official", "--target", "."), ("run", "--override", "{}")):
            with self.subTest(args=args), self.assertRaises(SystemExit) as rejected:
                self.invoke(*args)
            self.assertEqual(rejected.exception.code, 2)

    def test_missing_runtime_preserves_the_prefix_report(self):
        with patch.dict("sys.modules", {"torch": None}):
            body = json.loads(self.invoke("run", "--name", "shared_prefix", expected=1))
        self.assertFalse(body["passed"])
        row, = body["reports"]
        self.assertEqual(row["label"], "shared_prefix")
        self.assertEqual([(r["candidate"], r["status"]) for r in row["results"]],
                         [("independent", "unavailable"), ("fork", "not_run")])
        self.assertIn("torch", row["results"][0]["reason"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_unavailable_device_keeps_all_default_reports(self):
        labels = [row["label"] for row in json.loads(self.invoke("list", "--format", "json"))]
        with patch("torch.cuda.is_available", return_value=False):
            body = json.loads(self.invoke("run", "--device", "cuda", expected=1))
            text = self.invoke("run", "--name", "shared_prefix", "--device", "cuda", "--format", "text", expected=1)
        self.assertFalse(body["passed"])
        self.assertEqual([row["label"] for row in body["reports"]], labels)
        self.assertIn("shared_prefix  seed 2026", text)
        self.assertIn("Reason  CUDA device cuda is unavailable", text)
        self.assertIn("not_run", text)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_component_overrides_reach_the_measured_shape_and_composition(self):
        cases = (
            ("embedding_training", {"vocab_size": 5, "index_dtype": "int32"},
             "learned", "token.weight_gradient", [5, 12]),
            ("lm_head_training", {"vocab_size": 17, "mode": "decode", "sequence_length": 1},
             "linear", "output", [2, 1, 17]),
            ("dense_ffn_swiglu", {"intermediate_size": 19, "bias": False},
             "swiglu", "gate.weight_gradient", [19, 12]),
            ("moe_swiglu", {"num_experts": 3, "top_k": 1, "intermediate_size": 7},
             "routed", "experts.2.gate.weight_gradient", [7, 12]),
            ("gated_delta_training", {"num_heads": 3, "bias": False},
             "gated_delta", "o_norm.weight_gradient", [4]),
            ("transformer_block_training", {"activation": "swiglu", "num_heads": 3, "intermediate_size": 13},
             "sdpa", "mlp.gate.weight_gradient", [13, 12]),
        )
        for name, parameters, candidate, field, shape in cases:
            with self.subTest(name=name):
                override = {"parameters": {"hidden_size": 12, "batch_size": 2, **parameters}}
                result = json.loads(self.invoke("run", "--name", name, "--override", json.dumps(override),
                                                "--warmup", "0", "--repeats", "1"))
                row, = result["reports"]
                self.assertTrue(result["passed"])
                measured = next(r for r in row["results"] if r["candidate"] == candidate)
                checks = {c["name"]: c for c in measured["checks"]}
                self.assertEqual(checks[field]["metrics"]["actual_shape"], shape)
                self.assertEqual(row["conditions"]["shape"][-1], 12)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_defaults_run_and_nano_gpt_training_can_be_overridden(self):
        before = (ROOT / DEFAULTS).read_bytes()
        result = json.loads(self.invoke("run", "--warmup", "0", "--repeats", "1"))
        self.assertTrue(result["passed"])
        self.assertTrue(all(row["conditions"]["verify_timed"] for row in result["reports"]))
        self.assertEqual([row["label"] for row in result["reports"]],
                         [point["label"] for point in json.loads(self.invoke("list", "--format", "json"))])
        prefix, = (r for r in result["reports"] if r["label"] == "shared_prefix")
        self.assertTrue(prefix["conditions"]["model"]["tie_weights"])
        overridden = json.loads(self.invoke("run", "--name", "nanogpt_training", "--warmup", "0",
                                            "--repeats", "1", "--override", '{"parameters":{"batch_size":2}}'))
        row, = overridden["reports"]
        self.assertEqual(row["conditions"]["parameters"]["batch_size"], 2)
        self.assertEqual(row["conditions"]["batch_size"], 2)
        self.assertEqual(row["conditions"]["dataset"], "SyntheticTokens")
        self.assertEqual((ROOT / DEFAULTS).read_bytes(), before)

    def test_single_case_text_keeps_the_requested_speedup_verdict(self):
        report = BenchmarkReport("norm", "rms_norm", "implementation", {}, "forward", 0, 1, (
            BenchmarkResult("rms_norm", "reference", (.004,)),
            BenchmarkResult("other", "passed", (.002,), (AccuracyCheck("output", True, "exact", {}),)),
        ))
        with patch("tierweave.benchmarking.run_benchmark", return_value=report):
            text = self.invoke("rms-norm", "--format", "text", "--min-speedup", "3", expected=1)
        self.assertIn("Median (ms)", text)
        self.assertIn("2.00x", text)
        self.assertIn("Minimum speedup  3.0x   FAIL", text)

    def test_unavailable_or_incorrect_candidate_cannot_win_in_either_format(self):
        baseline = BenchmarkResult("rms_norm", "reference", (.004,))
        mismatch = BenchmarkResult("fast", "mismatch", (.001,), (AccuracyCheck("output", False, "exact", {}),))
        missing = BenchmarkResult("optional", "unavailable", reason="missing kernel")
        for candidate, diagnostic in ((mismatch, "Failed check  output"), (missing, "Reason  missing kernel")):
            report = BenchmarkReport("norm", "rms_norm", "implementation", {"seed": 5}, "forward", 0, 1,
                                     (baseline, candidate))
            with self.subTest(status=candidate.status), patch(
                    "tierweave.benchmarking.suite.run_benchmark",
                    side_effect=lambda case, *a, **kw: replace(report, conditions=case.conditions)):
                args = ("run", "--name", "rms_norm_training", "--seed", "5")
                data = json.loads(self.invoke(*args, expected=1))
                self.assertFalse(data["passed"])
                self.assertIsNone(data["reports"][0]["results"][1]["median_speedup"])
                text = self.invoke(*args, "--format", "text", expected=1)
                self.assertIn("development  FAIL", text)
                self.assertIn("rms_norm_training  seed 5", text)
                self.assertIn(diagnostic, text)
                self.assertNotIn("4.00x", text)
