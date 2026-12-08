"""Region-local compiler choices do not alter model or global execution policy."""
from copy import deepcopy
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.runtime.backends.compilation import compile_environment, prepare_compile_options


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class CompileChoicesTests(unittest.TestCase):
    def test_fixed_inductor_choices_override_ambient_tuning_without_mutation(self):
        import torch
        from torch._inductor import config

        supplied = {"options": {"max_autotune": False}}
        original = deepcopy(supplied)
        before = torch.are_deterministic_algorithms_enabled()
        with config.patch({"max_autotune": True, "shape_padding": True,
                           "triton.autotune_pointwise": True}), \
                patch("torch.use_deterministic_algorithms", side_effect=AssertionError("global mutation")):
            settings = prepare_compile_options(supplied, fixed_choices=True)
            self.assertTrue(config.max_autotune)
            self.assertTrue(config.shape_padding)
            self.assertTrue(config.triton.autotune_pointwise)
        self.assertEqual(supplied, original)
        self.assertEqual(torch.are_deterministic_algorithms_enabled(), before)
        self.assertEqual(settings["backend"], "inductor")
        self.assertTrue(settings["fullgraph"])
        self.assertFalse(settings["dynamic"])
        native = settings["options"]
        for name in ("max_autotune", "max_autotune_gemm", "max_autotune_pointwise",
                     "shape_padding", "benchmark_fusion", "coordinate_descent_tuning",
                     "triton.autotune_pointwise", "cpp.enable_unsafe_math_opt_flag"):
            self.assertIs(native[name], False, name)
        self.assertEqual(native["cpp.enable_floating_point_contract_flag"],
                         "off" if isinstance(config.cpp.enable_floating_point_contract_flag, str) else False)
        self.assertEqual(native["triton.multi_kernel"], 0)
        self.assertEqual(native["cpp.threads"], -1)
        self.assertEqual(prepare_compile_options(settings, fixed_choices=True), settings)

    def test_conflicting_or_unverifiable_choices_fail_before_compilation(self):
        cases = (
            {"backend": lambda graph, inputs: graph.forward}, {"backend": "onnxrt"},
            {"fullgraph": False}, {"dynamic": True},
            {"options": {"max_autotune": True}}, {"options": {"shape_padding": True}},
            {"options": {"triton.autotune_pointwise": True}},
            {"options": {"cpp.enable_floating_point_contract_flag": True}},
            {"options": {"triton.multi_kernel": False}},
            {"options": {"post_grad_custom_post_pass": lambda graph: graph}},
            {"options": {"pre_grad_fusion_options": {}}},
            {"options": {"max_fusion_size": float("nan")}},
            {"options": {"missing_configuration_option": False}},
            {"backend": "aot_eager", "options": {"max_autotune": False}},
        )
        for settings in cases:
            with self.subTest(settings=settings), patch("torch.compile") as compile_call:
                with self.assertRaises((TypeError, ValueError)):
                    prepare_compile_options(settings, fixed_choices=True)
                compile_call.assert_not_called()
        with self.assertRaises(TypeError):
            prepare_compile_options({}, fixed_choices=1)

    def test_missing_native_capability_is_not_silently_ignored(self):
        from torch._inductor import list_options

        available = [name for name in list_options() if name != "triton.autotune_pointwise"]
        with patch("torch._inductor.list_options", return_value=available):
            with self.assertRaisesRegex(RuntimeError, "cannot fix compilation choices"):
                prepare_compile_options({}, fixed_choices=True)

    def test_native_deterministic_switch_is_selected_when_available(self):
        from torch._inductor import config, list_options

        available = list(set(list_options()) | {"deterministic", "triton.enable_fp_fusion",
                                               "benchmark_template_fusion", "max_autotune_reduction",
                                               "incremental_autotune"})
        with patch("torch._inductor.list_options", return_value=available), \
                config.patch({"cpp.enable_floating_point_contract_flag": "fast"}):
            native = prepare_compile_options({}, fixed_choices=True)["options"]
            with self.assertRaisesRegex(ValueError, "benchmark_epilogue_fusion"):
                prepare_compile_options({"options": {"benchmark_epilogue_fusion": True}}, fixed_choices=True)
            with self.assertRaisesRegex(ValueError, "floating_point_contract_flag"):
                prepare_compile_options({"options": {"cpp.enable_floating_point_contract_flag": False}},
                                        fixed_choices=True)
        self.assertIs(native["deterministic"], True)
        self.assertIs(native["triton.enable_fp_fusion"], False)
        self.assertIs(native["max_autotune_reduction"], False)
        self.assertIs(native["incremental_autotune"], False)
        self.assertEqual(native["cpp.enable_floating_point_contract_flag"], "off")

    def test_ordinary_region_preserves_its_options(self):
        supplied = {"fullgraph": False, "dynamic": True, "options": {"max_autotune": True}}
        settings = prepare_compile_options(supplied)
        self.assertFalse(settings["fullgraph"])
        self.assertTrue(settings["dynamic"])
        self.assertTrue(settings["options"]["max_autotune"])
        self.assertNotIn("shape_padding", settings["options"])

    def test_cpu_environment_is_metadata_and_does_not_initialize_cuda(self):
        import torch

        with patch("torch.cuda.get_device_properties", side_effect=AssertionError("CUDA inspection")):
            first = compile_environment("cpu")
            second = compile_environment(torch.device("cpu"))
        self.assertEqual(first, second)
        self.assertEqual(first["device"], "cpu")
        self.assertEqual(first["cpu_threads"], torch.get_num_threads())
        self.assertEqual(first["float32_matmul_precision"], torch.get_float32_matmul_precision())
        self.assertNotIn("cuda", first)

    def test_cpu_environment_exposes_unfixed_native_layout_choices(self):
        from torch._inductor import config

        first = compile_environment("cpu")
        with config.patch({"cpp.simdlen": 1}):
            changed = compile_environment("cpu")
        self.assertEqual(changed["inductor_layout"]["cpp.simdlen"], 1)
        self.assertNotEqual(first, changed)
        self.assertEqual(compile_environment("cpu"), first)
        with config.patch({"post_grad_custom_post_pass": lambda graph: graph}):
            with self.assertRaisesRegex(ValueError, "cannot certify"):
                compile_environment("cpu")
            self.assertNotIn("inductor_layout", compile_environment("cpu", backend="aot_eager"))

    def test_environment_compares_effective_region_options(self):
        from torch._inductor import config

        options = {"cpp.min_chunk_size": 8192}
        with config.patch({"cpp.min_chunk_size": 4096}):
            first = compile_environment("cpu", options=options)
            ambient = compile_environment("cpu")
            self.assertEqual(config.cpp.min_chunk_size, 4096)
        with config.patch({"cpp.min_chunk_size": 16384}):
            second = compile_environment("cpu", options=options)
            self.assertNotEqual(ambient, compile_environment("cpu"))
            self.assertEqual(config.cpp.min_chunk_size, 16384)
        self.assertEqual(first, second)
        self.assertEqual(first["inductor_layout"]["cpp.min_chunk_size"], 8192)
        # Native option admission can depend on the ambient type even when the
        # effective nullable override agrees. Do not mask that disagreement.
        with config.patch({"cpp.simdlen": None}):
            first = compile_environment("cpu", options={"cpp.simdlen": None})
        with config.patch({"cpp.simdlen": 1}):
            second = compile_environment("cpu", options={"cpp.simdlen": None})
        self.assertEqual(first["inductor_layout"], second["inductor_layout"])
        self.assertNotEqual(first["inductor_option_types"], second["inductor_option_types"])

    def test_fixed_aot_eager_optimizer_keeps_current_controls_and_state(self):
        import torch
        from dataclasses import replace
        from tierweave.training.optimizers.adamw import AdamWOptimizer
        from tierweave.training.optimizers.compiled import CompiledOptimizerMath
        from tierweave.training.optimizers.config import OptimizerConfig

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        algorithm, config = AdamWOptimizer(), OptimizerConfig(kind="adamw")
        gradient = torch.tensor([0.5, -0.25, 0.125])
        state = algorithm.initial_state(gradient, config)
        settings = prepare_compile_options({"backend": "aot_eager"}, fixed_choices=True)
        call = CompiledOptimizerMath(((algorithm, algorithm.plan(gradient.shape, config), config),),
                                    mode="update", compile_options=settings)
        for step in (1, 2, 3):
            current = replace(config, beta1=0.9 - step * 0.02)
            expected, expected_state = algorithm.update_direction(gradient * 0.75, state, current, step)
            ((actual, actual_state),) = call((gradient,), (state,), (current,), (step,), coefficient=0.75)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for name in state:
                torch.testing.assert_close(actual_state[name], expected_state[name], rtol=0, atol=0)
            state = actual_state


if __name__ == "__main__":
    unittest.main()
