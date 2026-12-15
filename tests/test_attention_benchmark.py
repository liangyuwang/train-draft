"""Full-sequence local causal attention comparisons with real forward and backward."""
from dataclasses import replace
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.benchmarking import BenchmarkNotApplicable, get_benchmark, run_benchmark
from tierweave.core.parameter_layout import declare_parameter_layout
from tierweave.modeling import gpt
from tierweave.modeling.gpt import GPTBuilder
from tierweave.modeling.gpt.components import registry
from tierweave.modeling.gpt.components.attention.softmax import eager_attention


class AttentionDeclarationTests(unittest.TestCase):
    def test_flash_attention_requires_a_local_cuda_half_precision_contract(self):
        benchmark = get_benchmark(gpt, "attention.causal.training")
        for name in ("flash_attn", "flash_attn4"):
            self.assertIn(name, benchmark.candidates)
            for device, reason in (("cpu", "cpu"), ("cuda", "precision contract")):
                case = benchmark.case(device=device, dtype="float32")
                with self.subTest(name=name, device=device), self.assertRaisesRegex(BenchmarkNotApplicable, reason):
                    with case.prepare(name):
                        self.fail("Incompatible implementation reached execution")

    def test_flash_attention_checks_geometry_and_target_before_loading_the_kernel(self):
        inputs = get_benchmark(gpt, "attention.causal.training").declaration.inputs
        check = inputs((1, 8, 64), num_heads=4)["check_candidate"]
        self.assertIsNone(check("sdpa", None))
        self.assertIsNone(check("eager", None))
        for name, width, supported, unsupported in (("flash_attn", 257, 8, 10), ("flash_attn4", 12, 10, 8)):
            with self.subTest(name=name):
                invalid = inputs((1, 8, width), num_heads=1)["check_candidate"]
                self.assertEqual(invalid(name, None)[0], "not_applicable")
                torch = SimpleNamespace(version=SimpleNamespace(hip="6.0"))
                self.assertEqual(check(name, torch)[0], "unavailable")
                torch.version.hip = None
                torch.cuda = SimpleNamespace(get_device_capability=lambda: (unsupported, 0))
                self.assertEqual(check(name, torch)[0], "unavailable")
                torch.cuda.get_device_capability = lambda: (supported, 0)
                self.assertIsNone(check(name, torch))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class AttentionBenchmarkTests(unittest.TestCase):
    def test_cpu_sdpa_matches_eager_outputs_input_and_each_parameter_gradient(self):
        import torch

        rng = torch.get_rng_state()
        benchmark = get_benchmark(gpt, "attention.causal.training")
        for bias in (False, True):
            with self.subTest(bias=bias):
                case = benchmark.case(shape=(2, 4, 8), num_heads=2, bias=bias, seed=31)
                report = run_benchmark(case, ["sdpa"], warmup=1, repeats=2)
                reference, candidate = report.results
                self.assertEqual((reference.candidate, reference.status), ("eager", "reference"))
                self.assertEqual((candidate.candidate, candidate.status), ("sdpa", "passed"))
                for result in report.results:
                    self.assertEqual(len(result.seconds), 2)
                    self.assertTrue(all(duration > 0 for duration in result.seconds))
                    self.assertEqual(result.metadata["device"], "cpu")
                    payload = result.metadata["tensor_bytes"]
                    self.assertEqual(payload["parameters"], (4 * 8 * 8 + (4 * 8 if bias else 0)) * 4)
                    for key in ("input", "cotangent", "output", "input_gradient"):
                        self.assertEqual(payload[key], 2 * 4 * 8 * 4)
                    self.assertIsNone(result.peak_bytes)
                self.assertEqual(candidate.metadata["contract"]["forward"]["recipe"],
                                 "tierweave.attention.sdpa.forward.v1")
                for field, value in dict(shape=[2, 4, 8], num_heads=2, bias=bias, dropout=0.0,
                                         causal=True, cache=False, mode="training", seed=31).items():
                    self.assertEqual(report.conditions[field], value)
                shapes = {"output": [2, 4, 8], "input_gradient": [2, 4, 8],
                          "qkv.weight_gradient": [24, 8], "projection.weight_gradient": [8, 8]}
                if bias:
                    shapes.update({"qkv.bias_gradient": [24], "projection.bias_gradient": [8]})
                checks = {check.name: check for check in candidate.checks}
                self.assertEqual(set(checks), set(shapes))
                for name, shape in shapes.items():
                    self.assertTrue(checks[name].passed)
                    self.assertEqual(checks[name].metrics["reference_shape"], shape)
                    self.assertEqual(checks[name].metrics["actual_shape"], shape)
                    self.assertEqual(checks[name].metrics["mismatched"], 0)
        torch.testing.assert_close(torch.get_rng_state(), rng)

    def test_verified_baseline_rejects_shared_projection_gradient_fault(self):
        component = GPTBuilder.component

        def wrong_gradient(builder, kind):
            module = component(builder, kind)
            module.projection.weight.register_hook(lambda gradient: -gradient)
            return module

        case = get_benchmark(gpt, "attention.causal.training").case(shape=(2, 4, 8), num_heads=2)
        with patch.object(GPTBuilder, "component", wrong_gradient):
            dev = run_benchmark(case, ["sdpa"], warmup=0, repeats=1)
            self.assertEqual(dev.results[-1].status, "passed")
            report = run_benchmark(case, ["sdpa"], warmup=0, repeats=2, verify_timed=True)
        baseline, candidate = report.results
        self.assertEqual((baseline.status, candidate.status), ("mismatch", "not_run"))
        self.assertEqual({c.name for c in baseline.checks if not c.passed},
                         {"anchor.projection.weight_gradient", "formula.projection.weight_gradient"})
        self.assertEqual(len(baseline.seconds), 2)
        self.assertIsNone(report.to_dict()["results"][-1]["median_speedup"])

    def test_verified_formula_checks_input_and_every_parameter_with_and_without_bias(self):
        benchmark = get_benchmark(gpt, "attention.causal.training")
        for bias in (False, True):
            with self.subTest(bias=bias):
                case = benchmark.case(shape=(2, 4, 12), num_heads=3, bias=bias)
                report = run_benchmark(case, ["sdpa"], warmup=0, repeats=1, verify_timed=True)
                self.assertEqual([item.status for item in report.results], ["reference", "passed"])
                expected = {"formula.output", "formula.input_gradient",
                            "formula.qkv.weight_gradient", "formula.projection.weight_gradient"}
                if bias:
                    expected.update({"formula.qkv.bias_gradient", "formula.projection.bias_gradient"})
                self.assertEqual({c.name for c in report.results[0].checks if c.name.startswith("formula.")},
                                 expected)

    def test_incomplete_timed_backward_disqualifies_an_otherwise_correct_reference(self):
        import torch

        case = get_benchmark(gpt, "attention.causal.training").case(shape=(2, 4, 8), num_heads=2)
        grad = torch.autograd.grad
        calls = 0

        def incomplete(*args, **kwargs):
            nonlocal calls
            values = grad(*args, **kwargs)
            calls += 1
            if calls == 1:
                return values[:-1]
            if calls == 2:
                return (*values[:-1], values[-1] * float("nan"))
            return values

        with patch.object(torch.autograd, "grad", side_effect=incomplete):
            reference, candidate = run_benchmark(case, ["sdpa"], warmup=0, repeats=2).results
        self.assertEqual((reference.status, candidate.status), ("mismatch", "not_run"))
        self.assertEqual(len(reference.seconds), 2)
        self.assertIn("Expected 6 tensors", reference.reason)
        self.assertIn("projection.bias_gradient contains nonfinite", reference.reason)
        self.assertEqual(calls, 3)  # Two timed runs and the clean accuracy observation.

    def test_new_registration_is_discovered_and_a_wrong_projection_gradient_is_identified(self):
        info = registry.get_component_info("attention", "eager")
        declaration = dict(operation=info.operation, modes=info.modes, devices=info.devices,
                           contracts=info.contracts, parameter_schema=info.parameter_schema,
                           parameter_layout_kind=info.parameter_layout_kind,
                           parameter_layout_recipe=info.parameter_layout_recipe)
        with patch.dict(registry._REGISTRY["attention"]):
            registry.register_component("attention", "test_registered_eager", **declaration)(eager_attention)

            @registry.register_component("attention", "test_projection_gradient", **declaration)
            def wrong_gradient(config):
                module = eager_attention(config)
                module.projection.weight.register_hook(lambda grad: -grad)
                return module

            benchmark = get_benchmark(gpt, "attention.causal.training")
            names = benchmark.candidates
            self.assertTrue({"test_registered_eager", "test_projection_gradient", "eager", "sdpa"}.issubset(names))
            self.assertNotIn("flashinfer", names)
            case = benchmark.case(shape=(2, 4, 8), num_heads=2, bias=True)
            report = run_benchmark(case, ["test_registered_eager", "test_projection_gradient"], warmup=0, repeats=1)
            _, registered, result = report.results
            self.assertEqual(registered.status, "passed")
            self.assertEqual(result.status, "mismatch")
            self.assertEqual([c.name for c in result.checks if not c.passed], ["projection.weight_gradient"])
            self.assertEqual(len(result.seconds), 1)

    def test_case_excludes_incompatible_contracts_and_layouts(self):
        info = registry.get_component_info("attention", "eager")
        recipe = info.get_contract("float32", mode="training")
        backward = replace(recipe.backward, inputs={**recipe.backward.inputs, "output_gradient": "float64"})
        with patch.dict(registry._REGISTRY["attention"]):
            declaration = dict(operation=info.operation, modes=recipe.modes, devices=info.devices,
                               contracts=(recipe,), parameter_schema=info.parameter_schema,
                               parameter_layout_kind="direct", parameter_layout_recipe=info.parameter_layout_recipe)

            def incompatible_factory(config):
                raise AssertionError("An incompatible implementation was constructed")

            for name, change in (
                ("test_wrong_cotangent", {"contracts": (replace(recipe, backward=backward),)}),
                ("test_packed", {"parameter_layout_kind": "packed", "parameter_layout_recipe": "test.packed.v1"}),
            ):
                registry.register_component("attention", name, **(declaration | change))(incompatible_factory)

            @registry.register_component("attention", "test_unknown_layout", **declaration)
            def unknown_layout(config):
                return declare_parameter_layout(eager_attention(config), None)

            case = get_benchmark(gpt, "attention.causal.training").case(shape=(2, 4, 8), num_heads=2)
            names = ["test_wrong_cotangent", "test_packed", "test_unknown_layout"]
            for result in run_benchmark(case, names, warmup=0, repeats=1).results[1:]:
                with self.subTest(candidate=result.candidate):
                    self.assertEqual(result.status, "not_applicable")
                    self.assertTrue(result.reason)
                    self.assertFalse(result.seconds)


if __name__ == "__main__":
    unittest.main()
