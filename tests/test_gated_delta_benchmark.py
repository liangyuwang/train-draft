"""Full-sequence Gated DeltaNet comparisons and gradient checks."""
import importlib.util
import unittest
from unittest.mock import patch

from examples.benchmarking.workloads.gated_delta import gated_delta_candidates, gated_delta_case
from tierweave.benchmarking import BenchmarkNotApplicable, run_benchmark
from tierweave.modeling.gpt.components import registry
from tierweave.modeling.gpt.components.attention.gated_delta import gated_delta_attention


class GatedDeltaDeclarationTests(unittest.TestCase):
    def test_discovery_and_invalid_configuration(self):
        names = gated_delta_candidates()
        self.assertTrue({"gated_delta", "fla_gated_delta"}.issubset(names))
        self.assertNotIn("sdpa", names)
        for settings in ({"num_heads": 3}, {"num_heads": True}, {"bias": 1}, {"shape": (1, 0, 8)},
                         {"mode": "decode", "shape": (1, 1, 8)}, {"mode": "unknown"}):
            with self.subTest(settings=settings), self.assertRaises((TypeError, ValueError)):
                gated_delta_case(**settings)

    def test_fla_precision_exclusion_precedes_device_and_kernel_setup(self):
        case = gated_delta_case(device="cuda", dtype="float32")
        with self.assertRaisesRegex(BenchmarkNotApplicable, "precision contract"):
            with case.prepare("fla_gated_delta"):
                self.fail("Unsupported precision reached execution")


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class GatedDeltaBenchmarkTests(unittest.TestCase):
    def test_training_checks_projections_decay_and_output_norm_with_fresh_state(self):
        import torch

        rng = torch.get_rng_state()
        for bias in (False, True):
            with self.subTest(bias=bias):
                case = gated_delta_case(shape=(2, 5, 15), num_heads=3, bias=bias)
                report = run_benchmark(case, ["gated_delta"], warmup=1, repeats=2, verify_timed=True)
                reference, candidate = report.results
                self.assertEqual(report.reference, "functional")
                self.assertEqual((reference.status, candidate.status), ("reference", "passed"))
                self.assertEqual(report.conditions["initial_state"], "zero")
                shapes = {"output": [2, 5, 15], "input_gradient": [2, 5, 15],
                          "A_log_gradient": [3], "dt_bias_gradient": [3], "o_norm.weight_gradient": [5]}
                for name, width in (("q", 15), ("k", 15), ("v", 15), ("a", 3), ("b", 3), ("g", 15), ("o", 15)):
                    shapes[f"{name}_proj.weight_gradient"] = [width, 15]
                    if bias:
                        shapes[f"{name}_proj.bias_gradient"] = [width]
                self.assertEqual({c.name: c.metrics["actual_shape"] for c in candidate.checks}, shapes)
                self.assertEqual({c.name for c in reference.checks if c.name.startswith("formula.")},
                                 {"formula." + name for name in shapes})
        torch.testing.assert_close(torch.get_rng_state(), rng)

    def test_projection_and_gate_rounding_before_recurrence(self):
        for dtype in ("float32", "float16", "bfloat16"):
            with self.subTest(dtype=dtype):
                case = gated_delta_case(shape=(2, 16, 32), seed=42, dtype=dtype)
                report = run_benchmark(case, ["gated_delta"], warmup=0, repeats=1, verify_timed=True)
                self.assertEqual([r.status for r in report.results], ["reference", "passed"])

    def test_prefill_only_checks_output_and_excludes_incompatible_implementations(self):
        case = gated_delta_case(mode="prefill", dtype="float64")
        report = run_benchmark(case, ["gated_delta", "fla_gated_delta", "eager"], warmup=0, repeats=1,
                               verify_timed=True)
        self.assertEqual([r.status for r in report.results],
                         ["reference", "passed", "not_applicable", "not_applicable"])
        self.assertEqual([c.name for c in report.results[1].checks], ["output"])
        self.assertIn("cpu", report.results[2].reason)

    def test_formula_rejects_an_incorrect_decay_in_the_baseline(self):
        case = gated_delta_case(shape=(1, 4, 8), num_heads=2)
        with patch("torch.nn.functional.softplus", side_effect=lambda value: value * 0):
            report = run_benchmark(case, ["gated_delta"], warmup=0, repeats=1, verify_timed=True)
        self.assertEqual([r.status for r in report.results], ["mismatch", "not_run"])
        self.assertIn("formula.output", [c.name for c in report.results[0].checks if not c.passed])

    def test_registered_candidate_with_wrong_decay_gradient_cannot_win(self):
        info = registry.get_component_info("attention", "gated_delta")
        with patch.dict(registry._REGISTRY["attention"]):
            @registry.register_component("attention", "test_decay_gradient", operation=info.operation,
                                         modes=info.modes, devices=info.devices, contracts=info.contracts,
                                         parameter_schema=info.parameter_schema,
                                         parameter_layout_kind=info.parameter_layout_kind,
                                         parameter_layout_recipe=info.parameter_layout_recipe)
            def bad_gradient(config):
                module = gated_delta_attention(config)
                module.A_log.register_hook(lambda grad: -grad)
                return module

            self.assertIn("test_decay_gradient", gated_delta_candidates())
            case = gated_delta_case(shape=(1, 4, 8), num_heads=2)
            report = run_benchmark(case, ["test_decay_gradient"], warmup=0, repeats=1, verify_timed=True)
            candidate = report.results[-1]
            self.assertEqual(candidate.status, "mismatch")
            self.assertEqual([c.name for c in candidate.checks if not c.passed], ["A_log_gradient"])
            self.assertIsNone(report.to_dict()["results"][-1]["median_speedup"])
