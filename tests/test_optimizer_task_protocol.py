"""Optimizer hosts use declared state geometry without inventing weight values."""
from dataclasses import replace
import importlib.util
import pickle
import unittest
from unittest.mock import patch

from tierweave.training.optimizers import Optimizer, OptimizerConfig, register_optimizer
from tierweave.training.optimizers.contracts import OptimizerPhaseSpec, OptimizerStateSpec


class _FactoredOptimizer(Optimizer):
    """Small independent update rule exercising vectors, a Gram matrix and scalar."""
    kind = "test.factored_task_protocol"
    recipe = "test.factored_task_protocol.v1"

    def plan_cache_key(self, config):
        return ()

    def validate_shape(self, shape, config):
        super().validate_shape(shape, config)
        if len(shape) != 2 or not all(shape):
            raise ValueError("Factored test optimizer requires a nonempty matrix")

    def state_specs(self, shape, config):
        rows, columns = shape
        return (OptimizerStateSpec("rows", (rows,)),
                OptimizerStateSpec("columns", (columns,)),
                OptimizerStateSpec("gram", (rows, rows)),
                OptimizerStateSpec("count", ()))

    def phases(self, config):
        return (OptimizerPhaseSpec("statistics", "reduction", reads_state=True, writes_state=True),
                OptimizerPhaseSpec("direction", "matrix", reads_state=True),
                OptimizerPhaseSpec("scale", "elementwise"))

    def cpu_offload_boundary(self, config):
        return 2

    def execute_phase(self, name, value, state, config, step):
        if name == "statistics":
            return value, {
                "rows": .8 * state["rows"] + .2 * value.square().mean(dim=1),
                "columns": .8 * state["columns"] + .2 * value.square().mean(dim=0),
                "gram": .8 * state["gram"] + .2 * (value @ value.T),
                "count": state["count"] + 1,
            }
        if name == "direction":
            denominator = (state["rows"][:, None] + state["columns"][None, :]).sqrt() + config.eps
            return (value / denominator + .01 * (state["gram"] @ value)
                    + .001 * state["count"] * value), {}
        if name == "scale":
            return .5 * value, {}
        raise ValueError(name)


register_optimizer(_FactoredOptimizer())


class OptimizerTaskContractTests(unittest.TestCase):
    def test_independent_state_geometry_is_serialized_and_part_of_plan_identity(self):
        config = OptimizerConfig(kind=_FactoredOptimizer.kind)
        plan = _FactoredOptimizer().plan((5, 3), config)
        self.assertEqual(plan.parameter_shape, (5, 3))
        self.assertEqual(tuple(spec.shape for spec in plan.states), ((5,), (3,), (5, 5), ()))
        self.assertEqual(plan.state_spec("count"), OptimizerStateSpec("count", ()))
        self.assertEqual(pickle.loads(pickle.dumps(plan)), plan)
        self.assertEqual(pickle.loads(pickle.dumps(plan)).state_spec("gram").shape, (5, 5))
        changed = replace(plan, states=(*plan.states[:-1], OptimizerStateSpec("count", (1,))))
        self.assertNotEqual(changed.signature, plan.signature)
        # An absent parameter shape is unknown; a state field cannot infer it.
        self.assertIsNone(replace(plan, parameter_shape=None).parameter_shape)
        with self.assertRaisesRegex(ValueError, "float32"):
            OptimizerStateSpec("rows", (5,), "bfloat16")


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch; no dependencies are installed")
class OptimizerTaskNumericalTests(unittest.TestCase):
    def setUp(self):
        self.config = OptimizerConfig(kind=_FactoredOptimizer.kind, lr=.02, weight_decay=.1)
        self.algorithm = _FactoredOptimizer()

    def test_shape_initialization_matches_weight_initialization_without_weight_allocation(self):
        import torch

        master = torch.ones((5, 3), dtype=torch.bfloat16)
        expected = self.algorithm.initial_state(master, self.config)
        with patch.object(torch, "empty_like", side_effect=AssertionError("No weight-shaped allocation")):
            actual = self.algorithm.initial_state_for_shape((5, 3), self.config, device="cpu")
        self.assertEqual(sum(tensor.numel() for tensor in actual.values()), 34)
        for name in actual:
            self.assertEqual(actual[name].dtype, torch.float32)
            torch.testing.assert_close(actual[name], expected[name])

    def test_three_updates_match_independent_formula_and_offloaded_continuation(self):
        import torch

        master = torch.linspace(-.5, .7, 15).view(5, 3)
        state = self.algorithm.initial_state(master, self.config)
        reference_state = {name: tensor.clone() for name, tensor in state.items()}
        reference_master = master.clone()
        for step in (1, 2, 3):
            gradient = torch.arange(15, dtype=torch.float32).view(5, 3) / 13 - .8 + step * .1
            saved = {name: tensor.clone() for name, tensor in state.items()}
            saved_gradient = gradient.clone()
            reference_state = {
                "rows": .8 * reference_state["rows"] + .2 * gradient.square().mean(dim=1),
                "columns": .8 * reference_state["columns"] + .2 * gradient.square().mean(dim=0),
                "gram": .8 * reference_state["gram"] + .2 * (gradient @ gradient.T),
                "count": reference_state["count"] + 1,
            }
            denominator = (reference_state["rows"][:, None]
                           + reference_state["columns"][None, :]).sqrt() + self.config.eps
            expected = .5 * (gradient / denominator + .01 * (reference_state["gram"] @ gradient)
                             + .001 * reference_state["count"] * gradient)
            direction, updated = self.algorithm.update_direction(gradient, state, self.config, step)
            prepared, offloaded = self.algorithm.prepare(gradient, state, self.config, step)
            torch.testing.assert_close(self.algorithm.finish(prepared, self.config, step), expected)
            torch.testing.assert_close(direction, expected)
            for name in state:
                torch.testing.assert_close(state[name], saved[name])
                torch.testing.assert_close(updated[name], reference_state[name])
                torch.testing.assert_close(offloaded[name], reference_state[name])
            torch.testing.assert_close(gradient, saved_gradient)
            reference_master = reference_master * (1 - self.config.lr * self.config.weight_decay) - self.config.lr * expected
            self.algorithm.apply_master_(master, direction, self.config)
            torch.testing.assert_close(master, reference_master)
            state = updated

    def test_state_replacements_use_each_fields_shape_and_dtype(self):
        import torch

        class BadReplacement(_FactoredOptimizer):
            def execute_phase(self, name, value, state, config, step):
                output, changes = super().execute_phase(name, value, state, config, step)
                if name == "statistics":
                    changes["count"] = torch.zeros(1) if bad_shape else torch.zeros((), dtype=torch.bfloat16)
                return output, changes

        gradient = torch.ones((5, 3))
        state = self.algorithm.initial_state(gradient, self.config)
        for bad_shape in (True, False):
            with self.subTest(shape=bad_shape), self.assertRaisesRegex(ValueError, "state count.*shape/dtype"):
                BadReplacement().update_direction(gradient, state, self.config, 1)
        invalid = dict(state, rows=torch.zeros((5, 3)))
        with self.assertRaisesRegex(ValueError, "state rows.*shape/dtype"):
            self.algorithm.update_direction(gradient, invalid, self.config, 1)

    def test_weight_dependent_initializer_requires_explicit_shape_initialization(self):
        import torch

        class WeightDependent(_FactoredOptimizer):
            def initialize_state_(self, master, state, config):
                super().initialize_state_(master, state, config)
                state["count"].copy_(master.float().mean())

        class ExplicitShapeInitialization(WeightDependent):
            def initial_state_for_shape(self, shape, config, *, device):
                state = {spec.name: torch.zeros(spec.shape, dtype=torch.float32, device=device)
                         for spec in self.plan(shape, config).states}
                state["count"].fill_(7)
                return state

        algorithm = WeightDependent()
        state = algorithm.initial_state(torch.full((5, 3), 2.5), self.config)
        self.assertEqual(state["count"].item(), 2.5)
        with patch.object(torch, "zeros", side_effect=AssertionError("Rejected before allocation")):
            with self.assertRaisesRegex(ValueError, "initial_state_for_shape.*complete parameter values"):
                algorithm.initial_state_for_shape((5, 3), self.config, device="cpu")
        self.assertEqual(ExplicitShapeInitialization().initial_state_for_shape(
            (5, 3), self.config, device="cpu")["count"].item(), 7)

    def test_warm_plan_lookup_does_not_reconstruct_state_metadata(self):
        from types import MethodType

        calls = 0
        original = self.algorithm.state_specs

        def counted(instance, shape, config):
            nonlocal calls
            calls += 1
            return original(shape, config)

        self.algorithm.state_specs = MethodType(counted, self.algorithm)
        first = self.algorithm.plan((5, 3), self.config)
        second = self.algorithm.plan((5, 3), self.config)
        self.assertIs(first, second)
        self.assertEqual(calls, 1)
        self.algorithm.plan_generation += 1
        self.assertIsNot(first, self.algorithm.plan((5, 3), self.config))
        self.assertEqual(calls, 2)


if __name__ == "__main__":
    unittest.main()
