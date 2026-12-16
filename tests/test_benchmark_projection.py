"""Rank-local checks from complete logical tensor observations, without communication."""
import importlib.util
from types import SimpleNamespace
import unittest

from tierweave.benchmarking import ModuleBenchmark, project_parameters, project_reference
from tierweave.core import GroupSpec
from tierweave.core.parameter_sharding import ParameterShard, ParameterShardingContract, declare_parameter_sharding


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class ReferenceProjectionTests(unittest.TestCase):
    def test_logical_matrix_uses_the_owners_dimensions_and_mode(self):
        import torch

        def inputs(shape):
            return dict(config=None, parameter_schema="empty", state_shapes={}, timing_scope="square",
                        conditions={}, functional=lambda torch, x, weights: torch.square(x),
                        formula=lambda x, weights: x * x)

        source = SimpleNamespace(COMPONENT_MODES=("evaluate",), list_components=lambda kind: ())
        declaration = SimpleNamespace(
            name="square", workload="matrix.square", reference="functional", reference_kind="functional",
            modes=("evaluate",), reference_modes=("evaluate",), local_candidates=(), inputs=inputs,
            shape_fields=("rows", "columns"), defaults={"rows": 2, "columns": 3, "dtype": "float32"},
        )
        item = ModuleBenchmark(source, "matrix", "square", declaration, ())
        matrix = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        result = item.reference_outputs(matrix, {})
        torch.testing.assert_close(result["output"], matrix.square())
        self.assertEqual(item.case().conditions["shape"], [2, 3])
        with self.assertRaises(ValueError):
            item.case(shape=(1, 2, 3))

    def test_disjoint_shards_and_token_order_preserve_global_gradients_and_storage(self):
        import torch

        layer = torch.nn.Linear(2, 3, bias=False)
        shard = ParameterShard("weight", (6, 2), 0, ((0, 1), (2, 3), (4, 5)))
        declare_parameter_sharding(layer, ParameterShardingContract(GroupSpec("tp", "tensor", (0, 1)), 0, (shard,)))
        weight = torch.arange(12, dtype=torch.float64).reshape(6, 2).requires_grad_()
        projected = project_parameters(layer, {"weight": weight})
        torch.testing.assert_close(projected["weight"], weight[::2])
        output = torch.randn(2, 4, 6, dtype=torch.float64)
        inputs = torch.randn(2, 4, 2, dtype=torch.float64)
        full = {"output": output, "input_gradient": inputs, "weight_gradient": weight}
        for selection, positions in ((slice(1, 4, 2), [1, 3]), ((3, 0), [3, 0]), ((), [])):
            local = project_reference(layer, full, tokens=selection)
            torch.testing.assert_close(local["output"], output[:, positions])
            torch.testing.assert_close(local["input_gradient"], inputs[:, positions])
            torch.testing.assert_close(local["weight_gradient"], weight[::2])
            self.assertFalse(local["weight_gradient"].requires_grad)
            local["weight_gradient"].zero_()
        torch.testing.assert_close(projected["weight"], weight[::2])
        inference = project_reference(layer, {"output": output})
        self.assertEqual(inference.keys(), {"output"})
        self.assertNotEqual(output.data_ptr(), inference["output"].data_ptr())

    def test_malformed_token_layout_and_incomplete_gradients_are_rejected(self):
        import torch

        layer = torch.nn.Linear(2, 3, bias=False)
        output = torch.ones(1, 4, 3)
        for tokens in (slice(-1, 2), slice(1, 5), slice(2, 1), slice(0, 4, 0), (False,), (4,), (0, 0), [1]):
            with self.subTest(tokens=tokens), self.assertRaises((ValueError, TypeError)):
                project_reference(layer, {"output": output}, tokens=tokens)
        for fields in ({}, {"output": output[0]}, {"output": output, "other": output},
                       {"output": output, "input_gradient": torch.ones(1, 3, 2)},
                       {"output": output, "input_gradient": torch.ones(1, 4, 2)},
                       {"output": output, "weight_gradient": torch.ones(3, 4)}):
            with self.subTest(keys=tuple(fields)), self.assertRaises(ValueError):
                project_reference(layer, fields)
        for weights in ({}, {"weight": torch.ones(3, 2, dtype=torch.long)}, {"weight": torch.ones(2, 3)}):
            with self.assertRaises(ValueError):
                project_parameters(layer, weights)


if __name__ == "__main__":
    unittest.main()
