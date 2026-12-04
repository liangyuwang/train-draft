"""Optimizer contracts, extension dispatch and optional independent math checks."""
from contextlib import nullcontext
from dataclasses import replace
import importlib.util
import math
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.training.optimizers.contracts import OptimizerPhaseSpec, OptimizerPlan, OptimizerStateSpec
from tierweave.training.optimizers import (
    AdamWOptimizer, MuonOptimizer, Optimizer, OptimizerConfig, get_optimizer,
    register_optimizer,
)


class _ScalarTensor:
    """One repeated scalar for phase dispatch tests, not a matrix emulator."""
    def __init__(self, value, device=None):
        self.value = value
        self.shape = (2, 3)
        self.dtype = "float32"
        self.device = SimpleNamespace(type="cpu") if device is None else device

    def float(self):
        return _ScalarTensor(float(self.value), self.device)

    def __mul__(self, scalar):
        return _ScalarTensor(self.value * scalar, self.device)


class _ComposedOptimizer(Optimizer):
    kind = "test.protocol.composed"
    recipe = "test.protocol.composed.v1"

    def state_specs(self, shape, config):
        return (OptimizerStateSpec("history", shape),)

    def phases(self, config):
        return (OptimizerPhaseSpec("prepare", "elementwise", reads_state=True, writes_state=True),
                OptimizerPhaseSpec("transform", "elementwise"))

    def cpu_offload_boundary(self, config):
        return 1

    def execute_phase(self, name, value, state, config, step):
        if name == "prepare":
            return _ScalarTensor(value.value + state["history"].value), {"history": _ScalarTensor(step)}
        if name == "transform":
            if state:
                raise AssertionError("State-free continuation received state")
            return value * 3, {}
        raise AssertionError(name)


class _MomentumElementwise(AdamWOptimizer):
    kind = "test.protocol.momentum_elementwise"
    recipe = "test.protocol.momentum_elementwise.v1"

    def state_specs(self, shape, config):
        return (OptimizerStateSpec("momentum", shape),)

    def phases(self, config):
        return (OptimizerPhaseSpec("update", "elementwise", reads_state=True, writes_state=True),)


register_optimizer(_ComposedOptimizer())
register_optimizer(_MomentumElementwise())


class OptimizerProtocolTests(unittest.TestCase):
    def test_mixed_phase_muon_and_elementwise_adamw_are_distinct_from_parameter_shape(self):
        adam = OptimizerConfig(kind="adamw")
        muon = OptimizerConfig(kind="muon", orthogonal_dtype="bfloat16")
        self.assertIsInstance(get_optimizer(adam), AdamWOptimizer)
        self.assertIsInstance(get_optimizer(muon), MuonOptimizer)
        left, right = get_optimizer(adam).plan((4, 7), adam), get_optimizer(muon).plan((2, 4, 7), muon)
        self.assertEqual([phase.kind for phase in left.phases], ["elementwise", "elementwise"])
        self.assertEqual([phase.kind for phase in right.phases], ["elementwise", "reduction", "matrix", "elementwise"])
        self.assertFalse(left.has_cpu_transform)
        self.assertEqual(right.cpu_offload_boundary, 2)
        self.assertEqual(right.parameter_shape, (2, 4, 7))
        self.assertEqual(right.transform_input_dtype, "bfloat16")
        self.assertEqual(right.transform_output_dtype, "float32")
        self.assertTrue(all(not p.reads_state and not p.writes_state for p in right.phases[2:]))
        self.assertEqual(get_optimizer(adam).plan((), adam).parameter_shape, ())
        with self.assertRaisesRegex(ValueError, "complete matrices"):
            get_optimizer(muon).plan((8,), muon)

    def test_plan_signatures_include_precision_and_shape_but_not_learning_rate(self):
        config = OptimizerConfig()
        algorithm = get_optimizer(config)
        plan = algorithm.plan((3, 4), config)
        self.assertEqual(plan.signature, algorithm.plan((3, 4), replace(config, lr=.5)).signature)
        self.assertNotEqual(plan.signature, algorithm.plan((4, 3), config).signature)
        self.assertNotEqual(plan.signature, algorithm.plan((3, 4), replace(config, orthogonal_dtype="bfloat16")).signature)
        self.assertEqual(pickle.loads(pickle.dumps(plan)), plan)

    def test_offload_cut_and_dtype_chain_reject_incompatible_declarations(self):
        config = OptimizerConfig()
        plan = get_optimizer(config).plan((2, 3), config)
        with self.assertRaisesRegex(ValueError, "state-free"):
            replace(plan, cpu_offload_boundary=0)
        with self.assertRaisesRegex(ValueError, "agree"):
            replace(plan, phases=(plan.phases[0], replace(plan.phases[1], output_dtype="bfloat16"), *plan.phases[2:]))
        with self.assertRaisesRegex(ValueError, "FP32 directions"):
            replace(plan, phases=(*plan.phases[:-1], replace(plan.phases[-1], output_dtype="bfloat16")))
        with self.assertRaisesRegex(ValueError, "unique"):
            replace(plan, states=(*plan.states, plan.states[0]))
        with self.assertRaisesRegex(ValueError, "nonnegative dimensions"):
            replace(plan, parameter_shape=(2, -4))

    def test_execution_placement_is_independent_of_phase_kind(self):
        config = OptimizerConfig()
        plan = get_optimizer(config).plan((2, 3), config)
        for cpu_offload in (False, True):
            for device in ("cpu", "cuda"):
                plan.validate_execution(device, cpu_offload=cpu_offload)
        limited = replace(plan, phases=(replace(plan.phases[0], supported_devices=("cuda",)), *plan.phases[1:]))
        limited.validate_execution("cuda")
        with self.assertRaisesRegex(ValueError, "cpu"):
            limited.validate_execution("cuda", cpu_offload=True)
        with self.assertRaisesRegex(ValueError, "mps"):
            plan.validate_execution("mps")
        plain = OptimizerConfig(kind="test.protocol.momentum_elementwise")
        self.assertFalse(get_optimizer(plain).plan((2, 3), plain).has_cpu_transform)

    def test_state_shapes_are_independent_of_parameter_shape(self):
        class Factored(_MomentumElementwise):
            def state_specs(self, shape, config):
                return (OptimizerStateSpec("momentum", shape[-1:]),)
        plan = Factored().plan((2, 3), OptimizerConfig(kind=Factored.kind))
        self.assertEqual(plan.parameter_shape, (2, 3))
        self.assertEqual(plan.state_spec("momentum").shape, (3,))

    def test_registration_cannot_replace_algorithm_or_select_unknown_kind(self):
        with self.assertRaisesRegex(ValueError, "already registered"):
            register_optimizer(AdamWOptimizer())
        with self.assertRaises(ValueError):
            OptimizerConfig(kind="unknown.protocol.algorithm")

    def test_custom_algorithm_full_and_split_dispatch_have_identical_state(self):
        config = OptimizerConfig(kind="test.protocol.composed")
        algorithm = get_optimizer(config)
        grad, old_state = _ScalarTensor(2), {"history": _ScalarTensor(5)}
        with patch.dict("sys.modules", {"torch": SimpleNamespace(no_grad=nullcontext)}):
            full, full_state = get_optimizer(config).update_direction(grad, old_state, config, 4)
            prepared, split_state = algorithm.prepare(grad, old_state, config, 4)
            split = algorithm.finish(prepared, config, 4)
        self.assertEqual(full.value, 21)
        self.assertEqual(split.value, full.value)
        self.assertEqual(full_state["history"].value, split_state["history"].value)
        self.assertEqual(old_state["history"].value, 5)
        self.assertEqual(grad.value, 2)

    def test_phase_state_access_and_return_dtype_are_enforced(self):
        class BadWrites(_ComposedOptimizer):
            def execute_phase(self, name, value, state, config, step):
                if name == "transform":
                    return value, {"history": value}
                return super().execute_phase(name, value, state, config, step)
        config = OptimizerConfig(kind=_ComposedOptimizer.kind)
        with patch.dict("sys.modules", {"torch": SimpleNamespace(no_grad=nullcontext)}):
            with self.assertRaisesRegex(ValueError, "undeclared state"):
                BadWrites().update_direction(_ScalarTensor(2), {"history": _ScalarTensor(5)}, config, 1)
            with self.assertRaisesRegex(ValueError, "starts at one"):
                get_optimizer(config).update_direction(_ScalarTensor(2), {"history": _ScalarTensor(5)}, config, 0)

    def test_phase_cannot_transfer_payload_or_state_between_devices(self):
        class MovedPayload(_ComposedOptimizer):
            def execute_phase(self, name, value, state, config, step):
                result, changes = super().execute_phase(name, value, state, config, step)
                result.device = SimpleNamespace(type="cuda", index=0)
                return result, changes

        class MovedState(_ComposedOptimizer):
            def execute_phase(self, name, value, state, config, step):
                return value, {"history": _ScalarTensor(step, SimpleNamespace(type="cuda", index=1))}

        config = OptimizerConfig(kind=_ComposedOptimizer.kind)
        device = SimpleNamespace(type="cuda", index=0)
        with patch.dict("sys.modules", {"torch": SimpleNamespace(no_grad=nullcontext)}):
            with self.assertRaisesRegex(ValueError, "payload device"):
                MovedPayload().update_direction(_ScalarTensor(2), {"history": _ScalarTensor(5)}, config, 1)
            with self.assertRaisesRegex(ValueError, "another device"):
                MovedState().update_direction(_ScalarTensor(2, device),
                    {"history": _ScalarTensor(5, device)}, config, 1)
            with self.assertRaisesRegex(ValueError, "state is on another device"):
                get_optimizer(config).update_direction(_ScalarTensor(2, device),
                    {"history": _ScalarTensor(5)}, config, 1)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed; no dependencies are downloaded")
class OptimizerPhaseNumericalTests(unittest.TestCase):
    def test_adamw_direction_and_master_commit_match_independent_formula(self):
        import torch
        config = OptimizerConfig(kind="adamw", lr=.03, weight_decay=.2, beta1=.8, beta2=.95)
        gradient = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 7 - .4
        state = {"first_moment": torch.full_like(gradient, .1), "second_moment": torch.full_like(gradient, .2)}
        saved = {name: value.clone() for name, value in state.items()}
        first = state["first_moment"] * .8 + gradient * .2
        second = state["second_moment"] * .95 + gradient.square() * .05
        expected = (first / (1 - .8 ** 3)) / ((second / (1 - .95 ** 3)).sqrt() + config.eps)
        actual, changed = get_optimizer(config).update_direction(gradient, state, config, 3)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(changed["first_moment"], first)
        torch.testing.assert_close(changed["second_moment"], second)
        for name in state:
            torch.testing.assert_close(state[name], saved[name])
        master = torch.ones_like(gradient)
        get_optimizer(config).apply_master_(master, actual, config)
        torch.testing.assert_close(master, torch.ones_like(gradient) * (1 - .03 * .2) - expected * .03)

    def test_muon_phase_composition_matches_original_math_and_split_execution(self):
        import torch
        for shape in ((5, 3), (3, 5), (2, 5, 3)):
            for dtype in ("float32", "bfloat16"):
                for nesterov in (False, True):
                    with self.subTest(shape=shape, dtype=dtype, nesterov=nesterov):
                        config = OptimizerConfig(momentum=.7, ns_steps=2, nesterov=nesterov, orthogonal_dtype=dtype)
                        gradient = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape) / 13 - .8
                        state = torch.full(shape, .125)
                        expected_state = state * .7 + gradient * .3
                        expected = gradient * .3 + expected_state * .7 if nesterov else expected_state
                        transpose = shape[-2] > shape[-1]
                        expected = expected.transpose(-2, -1) if transpose else expected
                        scale = expected.abs().amax(dim=(-2, -1), keepdim=True)
                        expected = expected / torch.where(scale > 0, scale, torch.ones_like(scale))
                        expected = (expected / expected.norm(dim=(-2, -1), keepdim=True).clamp_min(config.eps)).to(getattr(torch, dtype))
                        for _ in range(config.ns_steps):
                            gram = expected @ expected.transpose(-2, -1)
                            expected = 3.4445 * expected + (-4.775 * gram + 2.0315 * (gram @ gram)) @ expected
                        expected = expected.transpose(-2, -1) if transpose else expected
                        expected = expected.float() * math.sqrt(max(1., shape[-2] / shape[-1]))
                        actual, new_state = get_optimizer(config).update_direction(gradient, {"momentum": state}, config, 1)
                        algorithm = get_optimizer(config)
                        prepared, split_state = algorithm.prepare(gradient, {"momentum": state}, config, 1)
                        torch.testing.assert_close(actual, expected)
                        torch.testing.assert_close(actual, algorithm.finish(prepared, config, 1))
                        torch.testing.assert_close(new_state["momentum"], expected_state)
                        torch.testing.assert_close(split_state["momentum"], expected_state)

    def test_preallocated_state_initialization_uses_algorithm_hook(self):
        import torch
        class Nonzero(AdamWOptimizer):
            def initialize_state_(self, master, state, config):
                super().initialize_state_(master, state, config)
                state["first_moment"].fill_(2)
        config = OptimizerConfig(kind="adamw")
        master = torch.zeros((2, 3))
        allocated = Nonzero().initial_state(master, config)
        views = {name: torch.empty_like(master) for name in allocated}
        Nonzero().initialize_state_(master, views, config)
        for name in allocated:
            torch.testing.assert_close(allocated[name], views[name])


if __name__ == "__main__":
    unittest.main()
