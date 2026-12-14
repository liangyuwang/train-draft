"""Registry-driven RMSNorm comparisons exercise real forwards and gradients."""
from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.benchmarking import run_benchmark
from tierweave.modeling.gpt.components import registry
from tierweave.modeling.gpt.components.norm.benchmark import rms_norm_candidates, rms_norm_case
from tierweave.modeling.gpt.components.norm.rms import rms_norm


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class RMSNormBenchmarkTests(unittest.TestCase):
    def test_training_compares_outputs_and_both_gradients_at_same_scale(self):
        import torch

        case = rms_norm_case(shape=(2, 5, 13), seed=31)
        rng = torch.get_rng_state()
        report = run_benchmark(case, rms_norm_candidates(), warmup=1, repeats=2)
        results = {item.candidate: item for item in report.results}
        self.assertEqual(results["rms_norm"].status, "reference")
        native = results["torch_rms_norm"]
        self.assertEqual(native.status, "passed")
        self.assertEqual({check.name for check in native.checks}, {"output", "input_gradient", "weight_gradient"})
        self.assertEqual(len(native.seconds), 2)
        self.assertEqual(native.metadata["contract"]["forward"]["recipe"], "tierweave.norm.torch_rms.forward.v1")
        self.assertEqual(results["liger_rms_norm"].status, "not_applicable")
        torch.testing.assert_close(torch.get_rng_state(), rng)

    def test_inference_cases_measure_forward_and_validate_query_shape(self):
        for mode, query in (("prefill", 3), ("decode", 1)):
            with self.subTest(mode=mode):
                case = rms_norm_case(shape=(2, query, 7), mode=mode)
                result = run_benchmark(case, ["torch_rms_norm"], warmup=0, repeats=1).results[-1]
                self.assertEqual(result.status, "passed")
                self.assertEqual([check.name for check in result.checks], ["output"])
        with self.assertRaisesRegex(ValueError, "query length one"):
            rms_norm_case(shape=(1, 3, 7), mode="decode")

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
            self.assertIn("test_bad_gradient", rms_norm_candidates())
            self.assertNotIn("test_other_operation", rms_norm_candidates())
            case = rms_norm_case(shape=(2, 3, 11))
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

            result = run_benchmark(rms_norm_case(), ["test_fp64_grad"], warmup=0, repeats=1).results[-1]
            self.assertEqual(result.status, "not_applicable")

    def test_large_cuda_ordinal_cannot_alias_a_different_device(self):
        import torch

        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "device_count", return_value=1), \
                patch.object(torch.cuda, "device", side_effect=AssertionError("Entered a different GPU")):
            for device in ("cuda:255", "cuda:256"):
                with self.subTest(device=device):
                    report = run_benchmark(rms_norm_case(device=device), [], warmup=0, repeats=1)
                    self.assertEqual(report.results[0].status, "unavailable")
                    self.assertIn(device, report.results[0].reason)


if __name__ == "__main__":
    unittest.main()
