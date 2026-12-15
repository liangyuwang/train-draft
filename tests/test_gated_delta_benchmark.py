"""Full-sequence Gated DeltaNet comparisons and gradient checks."""
from dataclasses import replace
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.benchmarking import BenchmarkNotApplicable, get_benchmark, run_benchmark
from tierweave.modeling import gpt
from tierweave.modeling.gpt.components import registry
from tierweave.modeling.gpt.components.attention.gated_delta import gated_delta_attention


class GatedDeltaDeclarationTests(unittest.TestCase):
    def test_discovery_and_invalid_configuration(self):
        benchmark = get_benchmark(gpt, "attention.gated_delta")
        names = benchmark.candidates
        self.assertTrue({"gated_delta", "fla_gated_delta"}.issubset(names))
        self.assertNotIn("sdpa", names)
        self.assertNotIn("functional", names)
        for settings in ({"num_heads": 3}, {"num_heads": True}, {"bias": 1}, {"shape": (1, 0, 8)},
                         {"head_dim": False}, {"value_head_dim": 0}, {"qk_norm_eps": -1},
                         {"scale": float("inf")}, {"norm_eps": float("nan")},
                         {"mode": "decode", "shape": (1, 1, 8)}, {"mode": "unknown"}):
            with self.subTest(settings=settings), self.assertRaises((TypeError, ValueError)):
                benchmark.case(**settings)

    def test_fla_precision_exclusion_precedes_device_and_kernel_setup(self):
        case = get_benchmark(gpt, "attention.gated_delta").case(device="cuda", dtype="float32")
        with self.assertRaisesRegex(BenchmarkNotApplicable, "precision contract"):
            with case.prepare("fla_gated_delta"):
                self.fail("Unsupported precision reached execution")

    def test_fla_geometry_and_device_checks_do_not_restrict_the_local_recurrence(self):
        inputs = get_benchmark(gpt, "attention.gated_delta").declaration.inputs
        check = inputs((1, 4, 8), num_heads=2, bias=False)["check_candidate"]
        self.assertIsNone(check("gated_delta", None))
        self.assertEqual(check("fla_gated_delta", None)[0], "not_applicable")
        check = inputs((1, 4, 32), num_heads=2, bias=False, value_head_dim=7)["check_candidate"]
        self.assertIsNone(check("gated_delta", None))
        self.assertEqual(check("fla_gated_delta", None)[0], "not_applicable")
        check = inputs((1, 4, 32), num_heads=2, bias=False, value_head_dim=32)["check_candidate"]
        torch = SimpleNamespace(version=SimpleNamespace(hip="6.0"))
        self.assertEqual(check("fla_gated_delta", torch)[0], "unavailable")
        torch.version.hip = None
        torch.cuda = SimpleNamespace(get_device_capability=lambda: (7, 5))
        self.assertEqual(check("fla_gated_delta", torch)[0], "unavailable")
        torch.cuda.get_device_capability = lambda: (8, 0)
        self.assertIsNone(check("fla_gated_delta", torch))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class GatedDeltaBenchmarkTests(unittest.TestCase):
    def test_rectangular_state_and_custom_normalization_match_module_and_gradients(self):
        import torch

        benchmark = get_benchmark(gpt, "attention.gated_delta")
        factory = dict(head_dim=2, value_head_dim=7, scale=0.31, qk_norm_eps=0.025)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(13)
            for bias in (True, False):
                with self.subTest(bias=bias):
                    settings = dict(num_heads=3, bias=bias, norm_eps=0.04)
                    config = gpt.GPTConfig(vocab_size=1, hidden_size=12, **settings)
                    module = gated_delta_attention(config, **factory).double()
                    hidden = torch.randn(2, 5, 12, dtype=torch.float64, requires_grad=True)
                    upstream = torch.randn_like(hidden)
                    output = module(hidden)
                    output.backward(upstream)
                    result = benchmark.reference_outputs(hidden, module.state_dict(), output_gradient=upstream,
                                                         dtype="float64", **settings, **factory)
                    expected = {"output": output, "input_gradient": hidden.grad}
                    expected.update((f"{name}_gradient", param.grad) for name, param in module.named_parameters())
                    self.assertEqual(result.keys(), expected.keys())
                    for name, tensor in expected.items():
                        torch.testing.assert_close(result[name], tensor)

                    case = benchmark.case(shape=(2, 5, 12), **settings, **factory)
                    report = run_benchmark(case, ["gated_delta"], warmup=0, repeats=1, verify_timed=True)
                    self.assertEqual([r.status for r in report.results], ["reference", "passed"])
                    for key, value in {**settings, **factory}.items():
                        self.assertEqual(report.conditions[key], value)
                    shapes = {c.name: c.metrics["actual_shape"] for c in report.results[1].checks}
                    self.assertEqual(shapes["q_proj.weight_gradient"], [6, 12])
                    self.assertEqual(shapes["o_proj.weight_gradient"], [12, 21])
                    self.assertEqual(shapes["o_norm.weight_gradient"], [7])

    def test_training_checks_projections_decay_and_output_norm_with_fresh_state(self):
        import torch

        rng = torch.get_rng_state()
        benchmark = get_benchmark(gpt, "attention.gated_delta")
        for bias in (False, True):
            with self.subTest(bias=bias):
                case = benchmark.case(shape=(2, 5, 15), num_heads=3, bias=bias)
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
        benchmark = get_benchmark(gpt, "attention.gated_delta")
        for dtype in ("float32", "float16", "bfloat16"):
            with self.subTest(dtype=dtype):
                case = benchmark.case(shape=(2, 16, 32), seed=42, dtype=dtype, reference_dtype=dtype)
                report = run_benchmark(case, ["gated_delta"], warmup=0, repeats=1, verify_timed=True)
                self.assertEqual([r.status for r in report.results], ["reference", "passed"])

    def test_bfloat16_gradient_counts_use_the_full_precision_recurrence(self):
        import torch

        benchmark = get_benchmark(gpt, "attention.gated_delta")
        case = benchmark.case(shape=(2, 16, 32), seed=42, dtype="bfloat16")
        counts = []

        def compare(expected, actual):
            for left, right in zip(expected, actual, strict=True):
                self.assertEqual((left.dtype, right.dtype), (torch.float32, torch.bfloat16))
                close = torch.isclose(right.double(), left.double(), rtol=0.03, atol=0.03)
                counts.append(int((~close).sum()))
            return case.compare(expected, actual)

        report = run_benchmark(replace(case, compare=compare), ["gated_delta"], warmup=0, repeats=1, verify_timed=True)
        reference, candidate = report.results
        self.assertEqual((reference.status, reference.seconds), ("reference", ()))
        self.assertEqual(len(counts), 19)
        self.assertEqual([check.metrics["mismatched"] for check in candidate.checks], counts)
        self.assertEqual(candidate.status, "mismatch" if any(counts) else "passed")
        self.assertIsNone(report.to_dict()["results"][1]["median_speedup"])

    def test_prefill_only_checks_output_and_excludes_incompatible_implementations(self):
        case = get_benchmark(gpt, "attention.gated_delta").case(mode="prefill", dtype="float64")
        report = run_benchmark(case, ["gated_delta", "fla_gated_delta", "eager"], warmup=0, repeats=1,
                               verify_timed=True)
        self.assertEqual([r.status for r in report.results],
                         ["reference", "passed", "not_applicable", "not_applicable"])
        self.assertEqual([c.name for c in report.results[1].checks], ["output"])
        self.assertIn("cpu", report.results[2].reason)

    def test_formula_rejects_an_incorrect_decay_in_the_baseline(self):
        case = get_benchmark(gpt, "attention.gated_delta").case(shape=(1, 4, 8), num_heads=2)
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

            benchmark = get_benchmark(gpt, "attention.gated_delta")
            self.assertIn("test_decay_gradient", benchmark.candidates)
            case = benchmark.case(shape=(1, 4, 8), num_heads=2)
            report = run_benchmark(case, ["test_decay_gradient"], warmup=0, repeats=1, verify_timed=True)
            candidate = report.results[-1]
            self.assertEqual(candidate.status, "mismatch")
            self.assertEqual([c.name for c in candidate.checks if not c.passed], ["A_log_gradient"])
            self.assertIsNone(report.to_dict()["results"][-1]["median_speedup"])
