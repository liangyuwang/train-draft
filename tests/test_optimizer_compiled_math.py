"""Prepared numerical groups preserve live controls, state and matrix units."""
from dataclasses import replace
import gc
import unittest
import weakref

try:
    import torch
except ImportError:
    torch = None

from tierweave.training.optimizers.adamw import AdamWOptimizer
from tierweave.training.optimizers.compiled import CompiledOptimizerMath, optimizer_math_signature
from tierweave.training.optimizers.config import OptimizerConfig
from tierweave.training.optimizers.muon import MuonOptimizer
from tierweave.training.optimizers.runtime import RuntimeOptimizerConfig


@unittest.skipIf(torch is None, "PyTorch is not installed")
class CompiledOptimizerMathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)

    def assert_result(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for (direction, states), (wanted, wanted_states) in zip(actual, expected):
            torch.testing.assert_close(direction, wanted)
            self.assertEqual(states.keys(), wanted_states.keys())
            for name in states:
                torch.testing.assert_close(states[name], wanted_states[name])

    def test_aot_eager_group_preserves_independent_muon_matrices_and_adam_state(self):
        algorithms = (MuonOptimizer(), AdamWOptimizer(), MuonOptimizer())
        configs = (OptimizerConfig(kind="muon"), OptimizerConfig(kind="adamw"),
                   OptimizerConfig(kind="muon", orthogonal_dtype="bfloat16"))
        shapes = ((2, 3, 4), (7,), (5, 2))
        gradients = tuple(torch.randn(shape) for shape in shapes)
        states = tuple(algorithm.initial_state(value, config)
                       for algorithm, value, config in zip(algorithms, gradients, configs))
        specs = tuple((algorithm, algorithm.plan(shape, config), config)
                      for algorithm, shape, config in zip(algorithms, shapes, configs))
        call = CompiledOptimizerMath(specs, mode="update", compile_options={"backend": "aot_eager"})
        saved = tuple({name: value.clone() for name, value in state.items()} for state in states)
        actual = call(gradients, states, configs, (2, 4, 7), coefficient=0.65)
        expected = tuple(algorithm.update_direction(value * 0.65, state, config, step)
                         for algorithm, value, state, config, step in zip(
                             algorithms, gradients, states, configs, (2, 4, 7)))
        self.assert_result(actual, expected)
        for before, state in zip(saved, states):
            for name in state:
                torch.testing.assert_close(state[name], before[name], rtol=0, atol=0)
        # The leading dimension is an independent batch, never one tall matrix.
        matrix_results = tuple(algorithms[0].update_direction(value * 0.65,
            {"momentum": states[0]["momentum"][index]}, configs[0], 2)[0]
            for index, value in enumerate(gradients[0]))
        torch.testing.assert_close(actual[0][0], torch.stack(matrix_results))

    def test_group_is_one_graph_with_fresh_controls_steps_and_destination_buffers(self):
        graphs, executions = [], []

        def backend(graph, inputs):
            graphs.append(graph)

            def run(*args):
                executions.append(1)
                return graph.forward(*args)

            return run

        algorithms = (AdamWOptimizer(), MuonOptimizer())
        configs = tuple(RuntimeOptimizerConfig(kind=algorithm.kind, bindings={"lr": "lr"})
                        for algorithm in algorithms)
        gradients = (torch.randn(3, 4), torch.randn(2, 4, 3))
        states = tuple(algorithm.initial_state(value, config)
                       for algorithm, value, config in zip(algorithms, gradients, configs))
        plans = tuple(algorithm.plan(value.shape, config)
                      for algorithm, value, config in zip(algorithms, gradients, configs))
        call = CompiledOptimizerMath(tuple(zip(algorithms, plans, configs)), mode="update",
                                     compile_options={"backend": backend})
        for step in range(1, 4):
            configs = tuple(replace(config, lr=0.001 * step, weight_decay=0.01 * step,
                                    beta1=0.9 - step * 0.03, beta2=0.99 - step * 0.01,
                                    momentum=0.95 - step * 0.04, eps=1e-7 * step)
                            for config in configs)
            coefficient = torch.tensor(0.8 / step)
            expected = tuple(algorithm.update_direction(gradient * coefficient, state, config, step)
                             for algorithm, gradient, state, config in zip(algorithms, gradients, states, configs))
            targets = tuple((torch.empty_like(gradient),
                             {name: torch.empty_like(value) for name, value in state.items()})
                            for gradient, state in zip(gradients, states))
            actual = call(gradients, states, configs, (step, step), coefficient, destinations=targets)
            self.assert_result(actual, expected)
            for wanted, returned in zip(targets, actual):
                self.assertIs(wanted[0], returned[0])
                self.assertIs(wanted[1], returned[1])
            states = tuple(state for _, state in actual)
            gradients = tuple(value + 0.1 for value in gradients)
        self.assertEqual(len(graphs), 1)
        self.assertEqual(len(executions), 3)

    def test_prepare_and_finish_keep_offload_boundary_and_do_not_clip_twice(self):
        algorithm = MuonOptimizer()
        for dtype in ("float32", "bfloat16"):
            with self.subTest(dtype=dtype):
                config = OptimizerConfig(kind="muon", orthogonal_dtype=dtype)
                gradients = (torch.randn(2, 3, 4), torch.randn(5, 2))
                states = tuple(algorithm.initial_state(value, config) for value in gradients)
                specifications = tuple((algorithm, algorithm.plan(value.shape, config), config)
                                       for value in gradients)
                prepare = CompiledOptimizerMath(specifications, mode="prepare", compile_options={"backend": "aot_eager"})
                finish = CompiledOptimizerMath(specifications, mode="finish", compile_options={"backend": "aot_eager"})
                actual = prepare(gradients, states, (config, config), (2, 2), 0.4)
                expected = tuple(algorithm.prepare(value * 0.4, state, config, 2)
                                 for value, state in zip(gradients, states))
                self.assert_result(actual, expected)
                targets = tuple((torch.empty_like(value, dtype=torch.float32), {}) for value in gradients)
                directions = finish(tuple(value for value, _ in actual), ({}, {}),
                                    (config, config), (2, 2), 0.01, destinations=targets)
                full = tuple(algorithm.update_direction(value * 0.4, state, config, 2)
                             for value, state in zip(gradients, states))
                self.assert_result(tuple((direction, state) for (direction, _), (_, state)
                                         in zip(directions, actual)), full)

    def test_structural_change_rebuilds_without_specializing_on_float_controls(self):
        algorithm = MuonOptimizer()
        config = OptimizerConfig(kind="muon")
        plan = algorithm.plan((3, 4), config)
        signature = optimizer_math_signature(((algorithm, plan, config),), mode="update")
        changed = replace(config, momentum=0.7, eps=1e-5, lr=0.001)
        self.assertEqual(signature, optimizer_math_signature(((algorithm, plan, changed),), mode="update"))
        gradient = torch.randn(3, 4)
        state = algorithm.initial_state(gradient, config)
        call = CompiledOptimizerMath(((algorithm, plan, config),), mode="update", compile_options={"backend": "eager"})
        for changed in (replace(config, ns_steps=3), replace(config, nesterov=False)):
            with self.assertRaisesRegex(RuntimeError, "structure changed"):
                call((gradient,), (state,), (changed,), (1,))
            rebuilt = CompiledOptimizerMath(((algorithm, plan, changed),), mode="update",
                                             compile_options={"backend": "eager"})
            self.assert_result(rebuilt((gradient,), (state,), (changed,), (1,)),
                               (algorithm.update_direction(gradient, state, changed, 1),))

    def test_custom_algorithms_must_opt_in_and_cannot_bypass_lifecycle_overrides(self):
        class CustomAdam(AdamWOptimizer):
            pass

        config = OptimizerConfig(kind="adamw")
        algorithm = CustomAdam()
        with self.assertRaisesRegex(ValueError, "has not opted"):
            CompiledOptimizerMath(((algorithm, algorithm.plan((3,), config), config),),
                                  mode="update", compile_options={"backend": "eager"})

        class ExplicitAdam(CustomAdam):
            def compile_dynamic_fields(self, config):
                return ("lr", "beta1", "beta2", "eps")

            def update_direction(self, *args):
                return super().update_direction(*args)

        algorithm = ExplicitAdam()
        with self.assertRaisesRegex(ValueError, "custom update_direction"):
            CompiledOptimizerMath(((algorithm, algorithm.plan((3,), config), config),),
                                  mode="update", compile_options={"backend": "eager"})

        class ExplicitPhase(CustomAdam):
            def compile_dynamic_fields(self, config):
                return ("lr", "beta1", "beta2", "eps")

            def execute_phase(self, name, value, state, config, step):
                return super().execute_phase(name, value * 2 if name == "moments" else value,
                                             state, config, step)

        algorithm, gradient = ExplicitPhase(), torch.randn(3)
        state = algorithm.initial_state(gradient, config)
        call = CompiledOptimizerMath(((algorithm, algorithm.plan((3,), config), config),),
                                    mode="update", compile_options={"backend": "aot_eager"})
        self.assert_result(call((gradient,), (state,), (config,), (1,)),
                           (algorithm.update_direction(gradient, state, config, 1),))

    def test_destinations_cannot_alias_inputs_or_each_other_and_unchanged_slots_reuse_proof(self):
        algorithm, config = AdamWOptimizer(), OptimizerConfig(kind="adamw")
        gradient = torch.randn(3, 4)
        state = algorithm.initial_state(gradient, config)
        call = CompiledOptimizerMath(((algorithm, algorithm.plan(gradient.shape, config), config),),
                                    mode="update", compile_options={"backend": "eager"})
        for targets in ((gradient, {name: torch.empty_like(value) for name, value in state.items()}),
                        (torch.empty_like(gradient), state)):
            with self.assertRaisesRegex(ValueError, "must not overlap"):
                call((gradient,), (state,), (config,), (1,), destinations=(targets,))
        slab = torch.empty(36)
        target = (slab[:12].view(3, 4), {"first_moment": slab[12:24].view(3, 4),
                                       "second_moment": slab[24:].view(3, 4)})
        actual = call((gradient,), (state,), (config,), (1,), destinations=(target,))
        self.assert_result(actual, (algorithm.update_direction(gradient, state, config, 1),))
        proof = call._intervals
        call((gradient,), (state,), (config,), (2,), destinations=(target,))
        self.assertIs(call._intervals, proof)
        target[1]["second_moment"] = target[0]
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            call((gradient,), (state,), (config,), (2,), destinations=(target,))

    def test_destination_cannot_overwrite_later_group_member_clipping_coefficient(self):
        algorithm, config = MuonOptimizer(), OptimizerConfig(kind="muon")
        gradients = (torch.randn(2, 3), torch.randn(2, 3))
        states = tuple(algorithm.initial_state(value, config) for value in gradients)
        plan = algorithm.plan((2, 3), config)
        call = CompiledOptimizerMath(((algorithm, plan, config),) * 2, mode="update",
                                    compile_options={"backend": "aot_eager"})
        targets = tuple((torch.full_like(value, 0.5), {"momentum": torch.empty_like(value)})
                        for value in gradients)
        coefficient = targets[0][0][0, 0]
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            call(gradients, states, (config, config), (1, 1), coefficient, destinations=targets)
        torch.testing.assert_close(targets[0][0], torch.full_like(gradients[0], 0.5))

    def test_host_controls_ignore_default_tensor_device(self):
        algorithm, config = AdamWOptimizer(), OptimizerConfig(kind="adamw")
        gradient = torch.randn(3, 4)
        state = algorithm.initial_state(gradient, config)
        call = CompiledOptimizerMath(((algorithm, algorithm.plan(gradient.shape, config), config),),
                                    mode="update", compile_options={"backend": "eager"})
        expected = algorithm.update_direction(gradient * 0.5, state, config, 2)
        with torch.device("meta"):
            result = call((gradient,), (state,), (config,), (2,), coefficient=0.5)
        self.assert_result(result, (expected,))

    def test_scalar_adamw_keeps_fp32_with_tensor_controls(self):
        algorithm, config = AdamWOptimizer(), OptimizerConfig(kind="adamw", beta2=0.999999)
        gradient = torch.tensor(0.75)
        state = algorithm.initial_state(gradient, config)
        call = CompiledOptimizerMath(((algorithm, algorithm.plan((), config), config),),
                                    mode="update", compile_options={"backend": "aot_eager"})
        for step in (1, 2):
            target = (torch.empty_like(gradient), {name: torch.empty_like(value) for name, value in state.items()})
            result = call((gradient,), (state,), (config,), (step,), coefficient=0.5, destinations=(target,))
            expected = algorithm.update_direction(gradient * 0.5, state, config, step)
            self.assert_result(result, (expected,))
            self.assertEqual(result[0][0].shape, torch.Size())
            self.assertEqual(result[0][0].dtype, torch.float32)
            state = result[0][1]

    def test_current_state_validation_and_prepared_cache_do_not_retain_tensors(self):
        algorithm, config = AdamWOptimizer(), OptimizerConfig(kind="adamw")
        gradient = torch.randn(3, 4)
        state = algorithm.initial_state(gradient, config)
        call = CompiledOptimizerMath(((algorithm, algorithm.plan(gradient.shape, config), config),),
                                    mode="update", compile_options={"backend": "aot_eager"})
        result = call((gradient,), (state,), (config,), (1,))
        with self.assertRaisesRegex(ValueError, "fields differ"):
            call((gradient,), ({"first_moment": state["first_moment"]},), (config,), (2,))
        bad = dict(state, second_moment=torch.zeros(2, 3))
        with self.assertRaisesRegex(ValueError, "shape/dtype"):
            call((gradient,), (bad,), (config,), (2,))
        references = tuple(weakref.ref(value) for value in (gradient, *state.values(), result[0][0], *result[0][1].values()))
        del gradient, state, result, bad
        gc.collect()
        self.assertTrue(all(reference() is None for reference in references))

    def test_compiler_failure_preserves_authoritative_inputs(self):
        def backend(graph, inputs):
            raise RuntimeError("test compile failure")

        algorithm, config = AdamWOptimizer(), OptimizerConfig(kind="adamw")
        gradient = torch.randn(3, 4)
        state = algorithm.initial_state(gradient, config)
        before = (gradient.clone(), {name: value.clone() for name, value in state.items()})
        call = CompiledOptimizerMath(((algorithm, algorithm.plan(gradient.shape, config), config),),
                                    mode="update", compile_options={"backend": backend})
        targets = (torch.empty_like(gradient), {name: torch.empty_like(value) for name, value in state.items()})
        with self.assertRaisesRegex(RuntimeError, "test compile failure"):
            call((gradient,), (state,), (config,), (1,), destinations=(targets,))
        self.assert_result(((gradient, state),), (before,))

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires NVIDIA GPU")
    def test_native_inductor_cuda_group_with_current_scalar_inputs(self):
        algorithms = (AdamWOptimizer(), MuonOptimizer(), AdamWOptimizer())
        configs = tuple(OptimizerConfig(kind=algorithm.kind) for algorithm in algorithms)
        gradients = tuple(torch.randn(shape, device="cuda") for shape in ((2, 4, 3), (2, 4, 3), ()))
        states = tuple(algorithm.initial_state(value, config)
                       for algorithm, value, config in zip(algorithms, gradients, configs))
        plans = tuple(algorithm.plan(value.shape, config)
                      for algorithm, value, config in zip(algorithms, gradients, configs))
        call = CompiledOptimizerMath(tuple(zip(algorithms, plans, configs)), mode="update", compile_options={})
        for step in (1, 2):
            configs = tuple(replace(config, beta1=0.9 - step * 0.05, momentum=0.95 - step * 0.05)
                            for config in configs)
            targets = tuple((torch.empty_like(value), {name: torch.empty_like(item) for name, item in state.items()})
                            for value, state in zip(gradients, states))
            coefficient = torch.tensor(0.8 / step, device="cuda")
            result = call(gradients, states, configs, (step,) * len(algorithms), coefficient, destinations=targets)
            expected = tuple(algorithm.update_direction(value * coefficient, state, config, step)
                             for algorithm, value, state, config in zip(algorithms, gradients, states, configs))
            torch.cuda.synchronize()
            self.assert_result(result, expected)
            states = tuple(state for _, state in result)


if __name__ == "__main__":
    unittest.main()
