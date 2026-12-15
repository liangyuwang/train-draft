"""Registry-driven RMSNorm comparisons exercise real forwards and gradients."""
from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.benchmarking import get_benchmark, run_benchmark
from tierweave.modeling import gpt
from tierweave.modeling.gpt import GPTBuilder
from tierweave.modeling.gpt.components import registry
from tierweave.modeling.gpt.components.norm.rms import rms_norm


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class RMSNormBenchmarkTests(unittest.TestCase):
    def test_training_compares_outputs_and_both_gradients_at_same_scale(self):
        import torch

        benchmark = get_benchmark(gpt, "norm.rms")
        case = benchmark.case(shape=(2, 5, 13), seed=31)
        rng = torch.get_rng_state()
        report = run_benchmark(case, benchmark.candidates, warmup=1, repeats=2)
        results = {item.candidate: item for item in report.results}
        self.assertEqual(results["rms_norm"].status, "reference")
        native = results["torch_rms_norm"]
        self.assertEqual(native.status, "passed")
        self.assertEqual({check.name for check in native.checks}, {"output", "input_gradient", "weight_gradient"})
        self.assertEqual(len(native.seconds), 2)
        self.assertEqual(native.metadata["contract"]["forward"]["recipe"], "tierweave.norm.torch_rms.forward.v1")
        self.assertEqual(results["liger_rms_norm"].status, "not_applicable")
        torch.testing.assert_close(torch.get_rng_state(), rng)

    def test_verified_baseline_rejects_shared_missing_normalization(self):
        component = GPTBuilder.component

        def unnormalized(builder, kind):
            module = component(builder, kind)
            module.forward = lambda hidden: hidden * module.weight
            return module

        case = get_benchmark(gpt, "norm.rms").case(shape=(2, 3, 11), eps=0.01)
        with patch.object(GPTBuilder, "component", unnormalized):
            # Two identical faulty modules still agree with each other.
            dev = run_benchmark(case, ["torch_rms_norm"], warmup=0, repeats=1)
            self.assertEqual(dev.results[-1].status, "passed")
            report = run_benchmark(case, ["torch_rms_norm"], warmup=0, repeats=2, verify_timed=True)
        baseline, candidate = report.results
        self.assertEqual((baseline.status, candidate.status), ("mismatch", "not_run"))
        failed = {c.name for c in baseline.checks if not c.passed}
        self.assertTrue({"anchor.output", "formula.output", "formula.input_gradient",
                         "formula.weight_gradient"}.issubset(failed))
        self.assertEqual(len(baseline.seconds), 2)
        self.assertIsNone(report.to_dict()["results"][-1]["median_speedup"])

    def test_verified_formula_covers_training_and_forward_only(self):
        for mode, query in (("training", 3), ("prefill", 3), ("decode", 1)):
            with self.subTest(mode=mode):
                case = get_benchmark(gpt, "norm.rms").case(shape=(2, query, 7), mode=mode, eps=0.01)
                report = run_benchmark(case, ["torch_rms_norm"], warmup=0, repeats=1, verify_timed=True)
                self.assertEqual([item.status for item in report.results], ["reference", "passed"])
                self.assertIn("formula.output", {check.name for check in report.results[0].checks})

    def test_inference_cases_measure_forward_and_validate_query_shape(self):
        for mode, query in (("prefill", 3), ("decode", 1)):
            with self.subTest(mode=mode):
                case = get_benchmark(gpt, "norm.rms").case(shape=(2, query, 7), mode=mode)
                result = run_benchmark(case, ["torch_rms_norm"], warmup=0, repeats=1).results[-1]
                self.assertEqual(result.status, "passed")
                self.assertEqual([check.name for check in result.checks], ["output"])
        with self.assertRaisesRegex(ValueError, "query length one"):
            get_benchmark(gpt, "norm.rms").case(shape=(1, 3, 7), mode="decode")

    def test_inference_can_load_a_frozen_scale_from_a_buffer(self):
        import torch

        info = registry.get_component_info("norm", "rms_norm")
        modes = ("prefill", "decode")
        contract = replace(info.get_contract("float32"), modes=modes, backward=None, native_graph_backends=())
        with patch.dict(registry._REGISTRY["norm"]):
            @registry.register_component("norm", "frozen_scale", operation=info.operation, modes=modes,
                                         devices=("cpu",), parameter_schema=info.parameter_schema,
                                         contracts=(contract,))
            class FrozenScale(torch.nn.Module):
                def __init__(self, config):
                    super().__init__()
                    self.register_buffer("weight", torch.zeros(config.hidden_size))
                    self.eps = config.norm_eps

                def forward(self, x):
                    return x * (x.square().mean(-1, keepdim=True) + self.eps).rsqrt() * self.weight

            for mode, length in (("prefill", 3), ("decode", 1)):
                with self.subTest(mode=mode):
                    case = get_benchmark(gpt, "norm.rms").case(shape=(2, length, 7), mode=mode)
                    report = run_benchmark(case, ["frozen_scale"], warmup=0, repeats=1, verify_timed=True)
                    self.assertEqual(report.results[1].status, "passed")
                    self.assertEqual(report.results[1].metadata["tensor_bytes"]["parameters"], 0)

    def test_forward_sample_requires_finite_output_with_the_declared_shape_and_dtype(self):
        case = get_benchmark(gpt, "norm.rms").case(shape=(1, 1, 8), mode="decode")
        with case.prepare("rms_norm") as prepared:
            output, = prepared.run()
            prepared.validate_sample((output,))
            for invalid in (output.flatten(), output.double(), output * float("nan")):
                with self.subTest(shape=invalid.shape, dtype=invalid.dtype), self.assertRaisesRegex(ValueError, "output"):
                    prepared.validate_sample((invalid,))

    def test_new_family_member_is_discovered_and_a_wrong_backward_is_detected(self):
        import torch

        baseline = registry.get_component_info("norm", "rms_norm")
        declaration = dict(modes=baseline.modes, devices=baseline.devices, contracts=baseline.contracts,
                           parameter_schema=baseline.parameter_schema, parameter_layout_kind=baseline.parameter_layout_kind,
                           parameter_layout_recipe=baseline.parameter_layout_recipe)
        with patch.dict(registry._REGISTRY["norm"]):
            registry.register_component("norm", "test_other_operation", **declaration)(rms_norm)

            @registry.register_component("norm", "test_bad_gradient", operation=baseline.operation, **declaration)
            def bad_gradient(config):
                module = rms_norm(config)
                with torch.no_grad():
                    module.weight.normal_()
                module.weight.register_hook(lambda grad: -grad)
                return module

            rng = torch.get_rng_state()
            benchmark = get_benchmark(gpt, "norm.rms")
            self.assertIn("test_bad_gradient", benchmark.candidates)
            self.assertNotIn("test_other_operation", benchmark.candidates)
            case = benchmark.case(shape=(2, 3, 11))
            report = run_benchmark(case, ["test_bad_gradient", "test_other_operation"], warmup=0, repeats=1)
            results = {item.candidate: item for item in report.results}
            self.assertEqual(results["test_other_operation"].status, "not_applicable")
            result = results["test_bad_gradient"]
            self.assertEqual(result.status, "mismatch")
            self.assertEqual({check.name for check in result.checks if not check.passed}, {"weight_gradient"})
            torch.testing.assert_close(torch.get_rng_state(), rng)

    def test_training_requires_matching_backward_precision_before_building_a_candidate(self):
        info = registry.get_component_info("norm", "rms_norm")
        recipe = info.get_contract("float32", mode="training")
        backward = replace(recipe.backward, inputs={**recipe.backward.inputs, "output_gradient": "float64"})
        with patch.dict(registry._REGISTRY["norm"]):
            @registry.register_component("norm", "test_fp64_grad", operation=info.operation, modes=info.modes,
                                         devices=info.devices, parameter_schema=info.parameter_schema,
                                         contracts=(replace(recipe, backward=backward),))
            def wrong_dtype(config):
                raise AssertionError("An inapplicable implementation was constructed")

            case = get_benchmark(gpt, "norm.rms").case()
            result = run_benchmark(case, ["test_fp64_grad"], warmup=0, repeats=1).results[-1]
            self.assertEqual(result.status, "not_applicable")

    def test_large_cuda_ordinal_cannot_alias_a_different_device(self):
        import torch

        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "device_count", return_value=1), \
                patch.object(torch.cuda, "device", side_effect=AssertionError("Entered a different GPU")):
            for device in ("cuda:255", "cuda:256"):
                with self.subTest(device=device):
                    case = get_benchmark(gpt, "norm.rms").case(device=device)
                    report = run_benchmark(case, [], warmup=0, repeats=1)
                    self.assertEqual(report.results[0].status, "unavailable")
                    self.assertIn(device, report.results[0].reason)


if __name__ == "__main__":
    unittest.main()
