"""Prepared numerical groups preserve live controls, state and matrix units."""
from dataclasses import replace
from contextlib import ExitStack
import gc
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

try:
    import torch
except ImportError:
    torch = None

from tierweave.training.optimizers import adamw, muon
from tierweave.training.optimizers.adamw import AdamWOptimizer
from tierweave.training.optimizers.compiled import CompiledOptimizerMath, optimizer_math_signature
from tierweave.training.optimizers.config import OptimizerConfig
from tierweave.training.optimizers.muon import MuonOptimizer
from tierweave.training.optimizers.matrix_batch import matrix_batch_chunks
from tierweave.training.optimizers.registry import get_optimizer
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

    def test_batched_graphs_use_bmm_and_reuse_current_scalar_inputs(self):
        compiled, executed = [], []

        def backend(graph, inputs):
            stacks = sum(node.target is torch.stack for node in graph.graph.nodes)
            compiled.append(stacks)

            def run(*args):
                executed.append(stacks)
                return graph.forward(*args)
            return run

        muon = OptimizerConfig(ns_steps=2)
        adam = OptimizerConfig(kind="adamw")
        configs = (muon, adam, muon, muon, muon)
        gradients = tuple(torch.randn((4, 3) if cfg is muon else (4,)) for cfg in configs)
        algorithms = tuple(map(get_optimizer, configs))
        states = tuple(alg.initial_state(g, cfg) for alg, g, cfg in zip(algorithms, gradients, configs))
        targets = tuple((torch.empty_like(g), {name: torch.empty_like(t) for name, t in st.items()})
                        for g, st in zip(gradients, states))
        specs = tuple((alg, alg.plan(g.shape, cfg), cfg) for alg, g, cfg in zip(algorithms, gradients, configs))
        budget = 2 * 4 * 3 * 64
        requests = tuple(zip(gradients, states, configs, (1,) * 5))
        chunks = matrix_batch_chunks(requests, "update", .5, targets, budget)
        self.assertEqual(chunks, ((0, 2), (3, 4)))
        call = CompiledOptimizerMath(specs, mode="update", compile_options={"backend": backend}, matrix_batches=chunks)
        for step in range(1, 4):
            current = tuple(replace(cfg, momentum=.7 + .02 * step, beta1=.9 - .01 * step) for cfg in configs)
            coefficient = .4 / step
            expected = tuple(alg.update_direction(g * coefficient, st, cfg, step)
                             for alg, g, st, cfg in zip(algorithms, gradients, states, current))
            actual = call(gradients, states, current, (step,) * 5, coefficient, destinations=targets)
            self.assert_result(actual, expected)
            self.assertEqual([id(pair[0]) for pair in actual], [id(pair[0]) for pair in targets])
        self.assertEqual(compiled, [2, 0])  # One native graph reused by both bounded chunks.
        self.assertEqual(executed, [2, 0, 2] * 3)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            call(gradients, states, configs, (3,) * 5, coefficient, destinations=targets)
        counts = {event.key: event.count for event in profile.key_averages()}
        self.assertEqual(counts.get("aten::bmm"), 2 * 3 * muon.ns_steps)
        # Direct reuse must check every member before taking the leader's controls.
        changed = (*configs[:2], replace(muon, momentum=.333), *configs[3:])
        for config_values, step_values in ((changed, (3,) * 5), (configs, (1, 1, 2, 1, 1))):
            with self.assertRaisesRegex(RuntimeError, "matrix batch operands changed"):
                call(gradients, states, config_values, step_values, destinations=targets)

    def test_private_strided_matrix_batch_outputs_own_storage_and_offload_finish(self):
        config = OptimizerConfig(ns_steps=2)
        algorithm = get_optimizer(config)
        gradients = tuple(torch.randn(5, 2, 3).movedim(1, 0) for _ in range(2))
        states = tuple({"momentum": torch.randn(*value.shape)} for value in gradients)
        plan = algorithm.plan(gradients[0].shape, config)
        for mode in ("update", "finish"):
            coefficient = .7
            if mode == "finish":
                values = tuple(algorithm.prepare(v * coefficient, st, config, 2)[0]
                               for v, st in zip(gradients, states))
                state_inputs = ({}, {})
                wanted = tuple((algorithm.finish(v, config, 2), {}) for v in values)
            else:
                values, state_inputs = gradients, states
                wanted = tuple(algorithm.update_direction(v * coefficient, st, config, 2)
                               for v, st in zip(gradients, states))
            call = CompiledOptimizerMath(((algorithm, plan, config),) * 2, mode=mode,
                                         compile_options={"backend": "aot_eager"}, matrix_batches=((0, 1),))
            owned = [None, None]
            actual = call(values, state_inputs, (config, config), (2, 2), coefficient, destinations=owned)
            self.assert_result(actual, wanted)
            tensors = [v for d, st in owned for v in (d, *st.values())]
            self.assertEqual(len({v.untyped_storage().data_ptr() for v in tensors}), len(tensors))
            self.assertEqual(owned[0][0].stride(), values[0].stride())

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

    def test_rebinding_a_phase_kernel_invalidates_prepared_math(self):
        for kind, module, name in (("adamw", adamw, "adamw_moments"), ("adamw", adamw, "adamw_direction"),
                                   ("muon", muon, "muon_orthogonalize")):
            with self.subTest(kernel=name):
                config = OptimizerConfig(kind=kind)
                algorithm = get_optimizer(config)
                gradient = torch.randn(3, 4)
                specs = ((algorithm, algorithm.plan(gradient.shape, config), config),)
                state = algorithm.initial_state(gradient, config)
                call = CompiledOptimizerMath(specs, mode="update", compile_options={"backend": "eager"})
                kernel = getattr(module, name)
                with patch.object(module, name, wraps=kernel):
                    with self.assertRaisesRegex(RuntimeError, "structure changed"):
                        call((gradient,), (state,), (config,), (1,))
                defaults = kernel.__defaults__
                try:
                    kernel.__defaults__ = (1,)
                    self.assertNotEqual(optimizer_math_signature(specs, mode="update"), call.signature)
                finally:
                    kernel.__defaults__ = defaults
                self.assertEqual(optimizer_math_signature(specs, mode="update"), call.signature)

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

    def test_owner_artifact_is_portable_and_followers_keep_current_controls(self):
        # This transport double validates our pure callable and input contract;
        # native AOT serialization/guards are covered by the backend tests.
        exported = []

        def compile_artifact(call, arguments, options):
            exported.append((tuple(arguments[0][0].stride()), arguments[0][0].storage_offset()))
            self.assertIsInstance(arguments[2][0], dict)
            self.assertIsInstance(arguments[2][0]["momentum"], torch.Tensor)
            self.assertIsInstance(arguments[3][0], torch.Tensor)
            return pickle.dumps(call)

        for mode in ("update", "prepare", "finish"):
            with self.subTest(mode=mode):
                algorithm = MuonOptimizer()
                config = RuntimeOptimizerConfig(kind="muon", bindings={"momentum": "momentum"})
                gradient = torch.arange(24, dtype=torch.float32)[6:18].view(3, 4).div_(24)
                state = algorithm.initial_state(gradient, config)
                plan = algorithm.plan(gradient.shape, config)
                inputs = gradient if mode != "finish" else algorithm.prepare(gradient, state, config, 1)[0]
                states = state if mode != "finish" else {}
                destinations = (torch.full_like(gradient, -3),
                                {name: torch.full_like(value, -4) for name, value in states.items()})
                before = (inputs.clone(), {name: value.clone() for name, value in states.items()})
                targets_before = (destinations[0].clone(),
                                  {name: value.clone() for name, value in destinations[1].items()})
                with patch("tierweave.training.optimizers.compiled.compile_callable",
                           side_effect=AssertionError("follower must not compile")), \
                        patch("tierweave.runtime.backends.compilation.compile_artifact", side_effect=compile_artifact), \
                        patch("tierweave.runtime.backends.compilation.load_compile_artifact", side_effect=pickle.loads):
                    owner = CompiledOptimizerMath(((algorithm, plan, config),), mode=mode,
                                                   compile_options={}, shared_artifact=True)
                    peer_algorithm = MuonOptimizer()
                    follower = CompiledOptimizerMath(((peer_algorithm, peer_algorithm.plan(gradient.shape, config), config),), mode=mode,
                                                      compile_options={}, shared_artifact=True)
                    self.assertNotEqual(owner.signature, follower.signature)
                    self.assertEqual(owner.artifact_signature, follower.artifact_signature)
                    self.assertEqual(pickle.loads(pickle.dumps(owner.artifact_signature)), owner.artifact_signature)
                    with self.assertRaisesRegex(RuntimeError, "no loaded owner artifact"):
                        follower((inputs,), (states,), (config,), (1,), destinations=(destinations,))
                    payload = owner.export_artifact((inputs,), (states,), (config,), (1,),
                                                    coefficient=.7, destinations=(destinations,))
                    self.assertEqual(exported[-1], (tuple(inputs.stride()), inputs.storage_offset()))
                    self.assert_result(((inputs, states),), (before,))
                    self.assert_result((destinations,), (targets_before,))
                    follower.load_artifact(payload)
                    for step in (2, 4):
                        current = replace(config, momentum=.8 - .03 * step, lr=.002 * step)
                        coefficient = .8 / step
                        actual = follower((inputs,), (states,), (current,), (step,),
                                          coefficient=coefficient, destinations=(destinations,))
                        if mode == "finish":
                            expected = algorithm.finish(inputs, current, step), {}
                        else:
                            calculate = algorithm.prepare if mode == "prepare" else algorithm.update_direction
                            expected = calculate(inputs * coefficient, states, current, step)
                        self.assert_result(actual, (expected,))
                        self.assert_result(((inputs, states),), (before,))
        self.assertEqual(len(exported), 3)

    def test_owner_export_does_not_retain_invocation_tensors(self):
        from torch.utils._pytree import tree_leaves

        references = []

        def compile_artifact(call, arguments, options):
            references.extend(weakref.ref(value) for value in tree_leaves(arguments) if isinstance(value, torch.Tensor))
            return pickle.dumps(call)

        algorithm, config = AdamWOptimizer(), OptimizerConfig(kind="adamw")
        gradient = torch.randn(3, 4)
        state = algorithm.initial_state(gradient, config)
        destinations = (torch.empty_like(gradient), {name: torch.empty_like(value) for name, value in state.items()})
        call = CompiledOptimizerMath(((algorithm, algorithm.plan(gradient.shape, config), config),),
                                    mode="update", compile_options={}, shared_artifact=True)
        with patch("tierweave.runtime.backends.compilation.compile_artifact", new=compile_artifact):
            call.export_artifact((gradient,), (state,), (config,), (1,), destinations=(destinations,))
        del gradient, state, destinations
        gc.collect()
        self.assertTrue(references)
        self.assertTrue(all(reference() is None for reference in references))

    def test_shared_artifact_guard_or_load_failure_never_compiles_locally(self):
        algorithm, config = AdamWOptimizer(), OptimizerConfig(kind="adamw")
        gradient = torch.randn(3, 4)
        state = algorithm.initial_state(gradient, config)
        before = (gradient.clone(), {name: value.clone() for name, value in state.items()})

        def guard_failure(*arguments):
            raise RuntimeError("native artifact guard mismatch")

        with patch("tierweave.training.optimizers.compiled.compile_callable",
                   side_effect=AssertionError("local compile is forbidden")):
            call = CompiledOptimizerMath(((algorithm, algorithm.plan(gradient.shape, config), config),),
                                        mode="update", compile_options={}, shared_artifact=True)
            with patch("tierweave.runtime.backends.compilation.load_compile_artifact",
                       side_effect=RuntimeError("artifact load failed")):
                with self.assertRaisesRegex(RuntimeError, "artifact load failed"):
                    call.load_artifact(b"bad")
            with self.assertRaisesRegex(RuntimeError, "no loaded owner artifact"):
                call((gradient,), (state,), (config,), (1,))
            with patch("tierweave.runtime.backends.compilation.load_compile_artifact", return_value=guard_failure):
                call.load_artifact(b"guarded")
            with self.assertRaisesRegex(RuntimeError, "native artifact guard mismatch"):
                call((gradient,), (state,), (config,), (1,))
        self.assert_result(((gradient, state),), (before,))

    def test_managed_task_sample_preserves_strided_aliases_without_reading_state(self):
        from tierweave.training.optimizers.registry import get_optimizer
        from tierweave.training.state.optimizer_compilation import _OptimizerCompilation

        config = OptimizerConfig(kind="adamw")
        algorithm = get_optimizer(config)
        task = SimpleNamespace(optimizer=config, shape=(3, 4), unit_layout=None,
                               math_plan=algorithm.plan((3, 4), config))
        for duplicate in (False, True):
            with self.subTest(duplicate=duplicate):
                backing = torch.arange(64, dtype=torch.float32)
                first = backing.as_strided((3, 4), (1, 6), 5)
                second = first if duplicate else backing.as_strided((3, 4), (1, 6), 35)
                authoritative = {"first_moment": first, "second_moment": second}
                owner = SimpleNamespace(device=torch.device("cpu"), optimizer_tasks={"task": task},
                    optimizer_unit_states={"task": SimpleNamespace(states=authoritative)},
                    _replicated_optimizer_compile_options={"backend": "aot_eager"})
                before, rng = backing.clone(), torch.get_rng_state().clone()
                with ExitStack() as scratch, patch.object(algorithm, "initial_state_for_shape",
                        side_effect=AssertionError("preparation must not rerun the initializer")):
                    prepared, arguments, kwargs = _OptimizerCompilation._optimizer_sample(
                        owner, ("task", "task"), "update", None, scratch)
                    samples = arguments[1][0]
                    for name, actual in samples.items():
                        expected = authoritative[name]
                        self.assertEqual((actual.shape, actual.dtype, actual.stride()),
                                         (expected.shape, expected.dtype, expected.stride()))
                        self.assertNotEqual(actual.untyped_storage()._cdata, backing.untyped_storage()._cdata)
                        torch.testing.assert_close(actual, torch.full_like(actual, .25))
                    left, right = samples.values()
                    self.assertEqual(left.untyped_storage()._cdata, right.untyped_storage()._cdata)
                    self.assertEqual(right.storage_offset() - left.storage_offset(),
                                     second.storage_offset() - first.storage_offset())
                    self.assertEqual(left is right, duplicate)
                    left.fill_(.75)
                    torch.testing.assert_close(backing, before, rtol=0, atol=0)
                    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
                    references = tuple(weakref.ref(value) for value in (arguments[0][0], *samples.values()))
                del arguments, kwargs, samples, actual, left, right
                gc.collect()
                self.assertTrue(all(reference() is None for reference in references))
                self.assertIsNone(prepared._call)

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
