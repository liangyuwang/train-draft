"""Local LM head projections with distinct hidden and vocabulary dimensions."""
import importlib.util
import unittest
from unittest.mock import patch

from examples.benchmarking.workloads.lm_head import lm_head_candidates, lm_head_case
from tierweave.benchmarking import run_benchmark


class LMHeadBenchmarkTests(unittest.TestCase):
    def test_direct_projection_excludes_prepared_and_quantized_backends(self):
        names = lm_head_candidates()
        self.assertIn("linear", names)
        self.assertNotIn("flashinfer_fp8", names)
        self.assertNotIn("flashinfer_nvfp4_quantized", names)
        for options in ({"vocab_size": -1}, {"vocab_size": True}, {"mode": "decode", "shape": (2, 3, 8)}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                lm_head_case(**options)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_logits_and_cotangent_use_the_full_vocabulary(self):
        import torch

        rng = torch.get_rng_state()
        for mode, query in (("training", 3), ("prefill", 3), ("decode", 1)):
            with self.subTest(mode=mode):
                case = lm_head_case(shape=(2, query, 7), vocab_size=13, mode=mode)
                report = run_benchmark(case, ["linear"], warmup=1, repeats=2, verify_timed=True)
                self.assertEqual([r.status for r in report.results], ["reference", "passed"])
                shapes = {"output": [2, query, 13]}
                if mode == "training":
                    shapes.update(input_gradient=[2, query, 7], weight_gradient=[13, 7])
                self.assertEqual({c.name: c.metrics["actual_shape"] for c in report.results[1].checks}, shapes)
                for result in report.results:
                    sizes = result.metadata["tensor_bytes"]
                    self.assertEqual(sizes["input"], 2 * query * 7 * 4)
                    self.assertEqual(sizes["output"], 2 * query * 13 * 4)
                    self.assertEqual(sizes["cotangent"], sizes["output"] if mode == "training" else 0)
        torch.testing.assert_close(torch.get_rng_state(), rng)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_only_a_missing_factory_dependency_becomes_an_exclusion(self):
        from tierweave.modeling.gpt import GPTBuilder

        case = lm_head_case(shape=(1, 2, 4), vocab_size=7)
        with patch.object(GPTBuilder, "component", side_effect=ImportError("missing kernel")):
            report = run_benchmark(case, ["linear"], warmup=0, repeats=1, verify_timed=True)
        self.assertEqual(report.results[1].status, "unavailable")
        self.assertEqual(report.results[1].reason, "missing kernel")
        with patch("torch.nn.Module.to", side_effect=ImportError("failed placement")):
            with self.assertRaisesRegex(ImportError, "failed placement"):
                run_benchmark(case, ["linear"], warmup=0, repeats=1, verify_timed=True)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_wrong_projection_formula_blocks_candidate(self):
        import torch

        case = lm_head_case(shape=(2, 3, 7), vocab_size=13)
        linear = torch.nn.functional.linear
        with patch("torch.nn.functional.linear", side_effect=lambda *args: -linear(*args)):
            report = run_benchmark(case, ["linear"], warmup=0, repeats=1, verify_timed=True)
        self.assertEqual([r.status for r in report.results], ["mismatch", "not_run"])
        self.assertIn("formula.weight_gradient", {c.name for c in report.results[0].checks if not c.passed})
        self.assertIsNone(report.to_dict()["results"][1]["median_speedup"])
