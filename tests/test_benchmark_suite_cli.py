"""Command-level checks for discovery and development benchmark sweeps."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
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

    def test_builtin_defaults_list_and_run_without_examples_or_a_manifest_file(self):
        from tierweave import communication
        from tierweave.benchmarking import list_benchmarks
        from tierweave.modeling import gpt
        from tierweave.training import optimizers

        unavailable = {"torch": None, "examples": None, "examples.benchmarking.catalog": None}
        with patch.dict("sys.modules", unavailable), patch.object(Path, "read_text", side_effect=AssertionError):
            rows = json.loads(self.invoke("list", "--builtin", "--format", "json"))
            text = self.invoke("list", "--builtin")
            with patch.dict("sys.modules", {"tierweave.modeling": None, "tierweave.training": None}):
                groups = json.loads(self.invoke("list", "--builtin", "--distributed", "--format", "json"))
            failed = json.loads(self.invoke("run", "--builtin", expected=1))
        builtins = {bench.workload: bench for source in (gpt, optimizers, communication)
                    for bench in list_benchmarks(source)}
        self.assertEqual(groups, [r for r in rows if r["workload"].startswith("communication.")])
        self.assertEqual(json.loads(self.invoke("list", "--builtin", "--distributed", "--format", "json")),
                         [r for r in rows if r.get("distributed")])
        self.assertEqual({r["workload"] for r in groups}, {b.workload for b in list_benchmarks(communication)})
        self.assertEqual([r["label"] for r in rows if not r.get("distributed") and "cpu" in r.get("devices", ["cpu"])],
                         [r["label"] for r in failed["reports"]])
        self.assertTrue(all(r["results"][0]["status"] == "unavailable" for r in failed["reports"]))
        self.assertEqual({r["workload"] for r in rows}, set(builtins))
        self.assertTrue({"norm.rms", "attention.causal.training", "embedding.learned", "head.linear",
                         "ffn.dense.gelu", "ffn.dense.swiglu", "ffn.moe.gelu", "ffn.moe.swiglu",
                         "attention.gated_delta", "optimizer.adamw.direction", "optimizer.adamw.apply",
                         "optimizer.muon.direction", "optimizer.gradient_statistics"} <= set(builtins))
        for row in rows:
            bench = builtins[row["workload"]]
            self.assertEqual(row["manifest"], "builtin")
            self.assertEqual(row["name"], bench.default_experiment()["name"])
            self.assertEqual((row["operation"], row["reference"]), (bench.operation, bench.reference))
            self.assertTrue(row["candidates"])
            self.assertNotIn(bench.reference, row["candidates"])
            self.assertIn(f"{row['workload']}  {row['reference']} -> {', '.join(row['candidates'])}", text)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_owned_world_selects_device_before_initialization_and_cleans_up_on_error(self):
        import torch.distributed as dist
        from scripts.benchmark import _world

        events = []
        with (patch.dict("os.environ", WORLD_SIZE="2", RANK="1", LOCAL_RANK="1"),
              patch.object(dist, "is_initialized", return_value=False),
              patch.object(dist, "is_nccl_available", return_value=True),
              patch("torch.cuda.device_count", return_value=2), patch("torch.cuda.device") as device,
              patch("tierweave.communication.backends.nccl.prepare_nccl_environment") as prepare,
              patch.object(dist, "init_process_group") as initialize, patch.object(dist, "get_rank", return_value=1),
              patch.object(dist, "destroy_process_group") as destroy):
            device.return_value.__enter__.side_effect = lambda *_: events.append("device")
            prepare.side_effect = lambda: events.append("prepare")
            initialize.side_effect = lambda **kwargs: events.append(kwargs["backend"])
            destroy.side_effect = lambda: events.append("destroy")
            with self.assertRaisesRegex(ValueError, "one visible"):
                with _world("cuda:0"):
                    self.fail("Explicit ordinal under torchrun")
            self.assertEqual(events, [])
            with self.assertRaisesRegex(RuntimeError, "trial"):
                with _world("cuda") as rank:
                    self.assertEqual(rank, 1)
                    raise RuntimeError("trial")
            device.assert_called_once_with(1)
            self.assertEqual(events, ["device", "prepare", "nccl", "destroy"])

    def test_builtin_filter_uses_workload_ids_and_respects_custom_candidates(self):
        data = json.loads((ROOT / DEFAULTS).read_text(encoding="utf-8"))
        rms = next(spec for spec in data["benchmarks"] if spec["workload"] == "norm.rms")
        data["benchmarks"] = [{**rms, "name": "custom", "candidates": ["torch_rms_norm"]}]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "custom.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            row, = json.loads(self.invoke("list", str(path), "--builtin", "--format", "json"))
            self.assertEqual((row["name"], row["candidates"]), ("custom", ["torch_rms_norm"]))
            data["benchmarks"].append({"name": "other", "workload": "unknown", "parameters": {},
                                       "baseline": "base", "candidates": ["new"]})
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(self.invoke("list", str(path), "--builtin", expected=1), "")
        self.assertEqual(self.invoke("run", "--builtin", "--name", "transformer_block_training", expected=1), "")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_builtin_cached_decode_injects_a_real_cache(self):
        params = {"cache": True, "mode": "decode", "sequence_length": 1, "history_length": 7, "page_size": 4}
        report, = json.loads(self.invoke("run", "--builtin", "--name", "causal_attention_inference",
                                         "--override", json.dumps({"parameters": params}),
                                         "--warmup", "1", "--repeats", "2"))["reports"]
        results = {r["candidate"]: r for r in report["results"]}
        for name in ("eager", "sdpa"):
            self.assertEqual(results[name]["status"], "passed")
            self.assertEqual({check["name"] for check in results[name]["checks"]}, {"output", "key", "value"})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_builtin_runs_only_selected_experiments_and_applies_named_overrides(self):
        args = ("run", "--builtin", "--warmup", "0", "--repeats", "1")
        body = json.loads(self.invoke(*args))
        rows = json.loads(self.invoke("list", "--builtin", "--format", "json"))
        expected = [r["label"] for r in rows if not r.get("distributed") and "cpu" in r.get("devices", ["cpu"])]
        self.assertEqual([r["label"] for r in body["reports"]], expected)
        self.assertTrue(all(r["conditions"]["verify_timed"] for r in body["reports"]))
        overridden = json.loads(self.invoke(*args, "--name", "causal_attention_training",
                                            "--override", '{"parameters":{"num_heads":2,"hidden_size":16}}'))
        report, = overridden["reports"]
        self.assertEqual(report["conditions"]["shape"], [2, 8, 16])
        self.assertEqual(report["conditions"]["num_heads"], 2)

    def test_group_settings_are_checked_before_opening_the_world(self):
        with patch("scripts.benchmark._world", side_effect=AssertionError):
            with patch("tierweave.benchmarking.run_manifest", side_effect=AssertionError):
                self.assertEqual(self.invoke("run", "--builtin", "--name", "all_reduce", expected=1), "")
            for invalid in ({"parameters": {"async_op": 1}}, {"parameters": {"root": -1}},
                            {"candidates": ["torch_all_reduce"]}, {"parameters": {"dtype": "unknown"}}):
                with self.subTest(invalid=invalid):
                    self.assertEqual(self.invoke("run", "--builtin", "--distributed", "--name", "reduce",
                                                 "--override", json.dumps(invalid), expected=1), "")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_optimizer_declaration_runs_in_both_builtin_and_custom_manifests(self):
        from tierweave.benchmarking import get_benchmark
        from tierweave.training import optimizers

        entry = get_benchmark(optimizers, "optimizer.muon.direction").default_experiment()
        options = {"parameters": {"matrices": 3, "rows": 7, "columns": 5, "nesterov": False, "ns_steps": 2,
                                  "dtype": "bfloat16", "performance_baseline": "eager"},
                   "candidates": ["eager", "split"]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "custom.json"
            path.write_text(json.dumps({"schema_version": 1, "benchmarks": [entry]}), encoding="utf-8")
            for files in (("--builtin",), (str(path),), ("--builtin", str(path))):
                data = json.loads(self.invoke("run", *files, "--name", entry["name"], "--override",
                                              json.dumps(options), "--warmup", "0", "--repeats", "1"))
                report, = data["reports"]
                self.assertEqual(report["performance_baseline"], "eager")
                self.assertEqual(report["conditions"]["unit_shape"], [7, 5])
                self.assertEqual([r["candidate"] for r in report["results"]],
                                 ["functional.float64", "functional", "eager", "split"])
                self.assertGreater(report["results"][-1]["median_speedup"], 0)

    def test_run_rejects_tolerance_and_policy_overrides_before_evaluation(self):
        with patch("tierweave.benchmarking.run_manifest") as evaluate:
            for key, value in (("--rtol", "1"), ("--atol", "1"), ("--policy", "unknown")):
                with self.subTest(key=key), self.assertRaises(SystemExit) as rejected:
                    self.invoke("run", str(ROOT / DEFAULTS), key, value)
                self.assertEqual(rejected.exception.code, 2)
            evaluate.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_accuracy_and_speed_baselines_can_be_chosen_independently(self):
        for dtype, reference_dtype in (("float16", "float32"), ("float32", "float64"), ("float32", "float32")):
            with self.subTest(dtype=dtype, reference_dtype=reference_dtype):
                settings = {"dtype": dtype, "reference_dtype": reference_dtype, "performance_baseline": "sdpa",
                            "batch_size": 1, "sequence_length": 3, "hidden_size": 8, "num_heads": 2}
                override = json.dumps({"parameters": settings, "candidates": ["sdpa"]})
                data = json.loads(self.invoke("run", "--builtin", "--name", "causal_attention_training",
                                              "--override", override, "--warmup", "0", "--repeats", "1"))
                report, = data["reports"]
                self.assertTrue(data["passed"])
                self.assertEqual(report["performance_baseline"], "sdpa")
                results = {r["candidate"]: r for r in report["results"]}
                self.assertIsNone(results["sdpa"]["median_speedup"])
                self.assertAlmostEqual(results["eager"]["median_speedup"],
                                       results["sdpa"]["median_seconds"] / results["eager"]["median_seconds"])
                if dtype != reference_dtype:
                    anchor = results["eager." + reference_dtype]
                    self.assertEqual((anchor["status"], anchor["seconds"]), ("reference", []))
                    self.assertIsNone(anchor["median_speedup"])
                    self.assertEqual(results["eager"]["status"], "passed")
                self.assertEqual(results["sdpa"]["metadata"]["dtype"], dtype)
                self.assertEqual(results["sdpa"]["checks"][0]["metrics"]["reference_dtype"],
                                 "torch." + reference_dtype)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_timed_reference_alone_cannot_pass_a_manifest_with_only_excluded_candidates(self):
        override = {"parameters": {"dtype": "float16", "performance_baseline": "liger_rms_norm"},
                    "candidates": ["liger_rms_norm"]}
        data = json.loads(self.invoke("run", "--builtin", "--name", "rms_norm_training", "--warmup", "0",
                                      "--repeats", "1", "--override", json.dumps(override), expected=1))
        report, = data["reports"]
        self.assertFalse(data["passed"])
        self.assertEqual([r["status"] for r in report["results"]], ["reference", "passed", "not_applicable"])
        self.assertTrue(all(r["median_speedup"] is None for r in report["results"]))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_unavailable_performance_candidate_cannot_be_hidden_by_a_reference(self):
        for baseline in ("liger_rms_norm", "rms_norm"):
            override = {"parameters": {"performance_baseline": baseline}, "candidates": ["liger_rms_norm"]}
            body = json.loads(self.invoke("run", "--builtin", "--name", "rms_norm_training",
                                          "--mode", "performance", "--override", json.dumps(override),
                                          "--warmup", "0", "--repeats", "1", expected=1))
            results = body["reports"][0]["results"]
            self.assertFalse(body["passed"])
            self.assertEqual({r["candidate"] for r in results}, {baseline, "liger_rms_norm"})
            self.assertEqual(results[-1]["status"], "not_applicable")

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
