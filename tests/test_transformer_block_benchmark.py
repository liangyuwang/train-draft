"""Complete pre-norm GPT training blocks with one varied attention backend."""
from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

from examples.benchmarking.workloads.transformer_block import transformer_block_case
from tierweave.benchmarking import get_benchmark, run_benchmark
from tierweave.modeling import gpt
from tierweave.modeling.gpt import GPTBuilder


class TransformerBlockBenchmarkTests(unittest.TestCase):
    def test_invalid_compositions_are_rejected_before_allocation(self):
        for options in ({"activation": "moe"}, {"num_heads": 3}, {"intermediate_size": 0}, {"bias": 1}):
            with self.subTest(options=options), self.assertRaises((TypeError, ValueError)):
                transformer_block_case(**options)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_verified_block_covers_both_residual_stages_and_every_gradient(self):
        import torch

        rng = torch.get_rng_state()
        candidates = get_benchmark(gpt, "attention.causal.training").candidates
        for activation, bias in (("gelu", True), ("swiglu", False)):
            with self.subTest(activation=activation, bias=bias):
                case = transformer_block_case(shape=(2, 4, 12), num_heads=3, intermediate_size=17,
                                              activation=activation, bias=bias)
                report = run_benchmark(case, candidates, warmup=1, repeats=2, verify_timed=True)
                self.assertEqual(report.variable, "attention")
                self.assertEqual(report.conditions["activation"], activation)
                self.assertEqual(report.conditions["intermediate_size"], 17)
                results = {r.candidate: r for r in report.results}
                reference, candidate = results["eager"], results["sdpa"]
                self.assertEqual((reference.status, candidate.status), ("reference", "passed"))
                self.assertEqual(len(candidate.seconds), 2)
                projections = {"attention.qkv": [36, 12], "attention.projection": [12, 12],
                               "mlp.up": [17, 12], "mlp.down": [12, 17]}
                if activation == "swiglu":
                    projections["mlp.gate"] = [17, 12]
                shapes = {"output": [2, 4, 12], "input_gradient": [2, 4, 12],
                          "attention_norm.weight_gradient": [12], "mlp_norm.weight_gradient": [12]}
                for name, shape in projections.items():
                    shapes[f"{name}.weight_gradient"] = shape
                    if bias:
                        shapes[f"{name}.bias_gradient"] = shape[:1]
                self.assertEqual({c.name: c.metrics["actual_shape"] for c in candidate.checks}, shapes)
                self.assertEqual({c.name.removeprefix("formula.") for c in reference.checks
                                  if c.name.startswith("formula.")}, set(shapes))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_bfloat16_counts_observed_errors_without_assuming_sdpa_rounding(self):
        import torch

        for activation in ("gelu", "swiglu"):
            with self.subTest(activation=activation):
                case = transformer_block_case(activation=activation, dtype="bfloat16")
                counts = []

                def compare(expected, actual):
                    # Different CPU kernels can round differently. Check the actual
                    # samples against the declared budget, including every gradient.
                    for left, right in zip(expected, actual, strict=True):
                        self.assertEqual((left.dtype, right.dtype), (torch.bfloat16, torch.bfloat16))
                        # isclose scales its relative tolerance by its second argument.
                        close = torch.isclose(right.double(), left.double(), rtol=0.03, atol=0.03)
                        counts.append(int((~close).sum()))
                    return case.compare(expected, actual)

                report = run_benchmark(replace(case, compare=compare), ["sdpa"],
                                       warmup=0, repeats=1, verify_timed=True)
                baseline, candidate = report.results
                self.assertEqual(baseline.status, "reference")
                self.assertEqual([c.metrics["mismatched"] for c in candidate.checks], counts)
                self.assertEqual(candidate.status, "mismatch" if any(counts) else "passed")
                if any(counts):
                    self.assertIsNone(report.to_dict()["results"][1]["median_speedup"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_shared_residual_error_fails_the_independent_baseline(self):
        build = GPTBuilder.block

        def omit_residual(builder, layer_index):
            block = build(builder, layer_index)
            forward = block.forward
            block.forward = lambda hidden: forward(hidden) - hidden
            return block

        case = transformer_block_case(shape=(1, 3, 8), num_heads=2)
        with patch.object(GPTBuilder, "block", omit_residual):
            report = run_benchmark(case, ["sdpa"], warmup=0, repeats=1, verify_timed=True)
        baseline, candidate = report.results
        self.assertEqual((baseline.status, candidate.status), ("mismatch", "not_run"))
        failed = {c.name for c in baseline.checks if not c.passed}
        self.assertIn("formula.output", failed)
        self.assertIn("formula.input_gradient", failed)
        self.assertIsNone(report.to_dict()["results"][1]["median_speedup"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_candidate_ffn_gradient_error_is_visible_with_matching_output(self):
        build = GPTBuilder.block

        def wrong_gradient(builder, layer_index):
            block = build(builder, layer_index)
            if builder.components.attention == "sdpa":
                block.mlp.gate.weight.register_hook(lambda grad: -grad)
            return block

        case = transformer_block_case(shape=(1, 3, 8), num_heads=2, activation="swiglu")
        with patch.object(GPTBuilder, "block", wrong_gradient):
            report = run_benchmark(case, ["sdpa"], warmup=0, repeats=1, verify_timed=True)
        baseline, candidate = report.results
        self.assertEqual((baseline.status, candidate.status), ("reference", "mismatch"))
        self.assertEqual([c.name for c in candidate.checks if not c.passed], ["mlp.gate.weight_gradient"])
        self.assertIsNone(report.to_dict()["results"][1]["median_speedup"])
