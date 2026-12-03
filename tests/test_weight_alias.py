"""Escaping activation views must survive reuse of injected weight storage.

Definitions for a provisioned PyTorch environment; not run in source-only work.
"""
import importlib.util
from types import SimpleNamespace
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch installation")
class WeightAliasTests(unittest.TestCase):
    def test_forward_weight_view_survives_slot_overwrite(self):
        import torch
        from tierweave.training.adapters.functional import FunctionalBlock

        class WeightViewModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.empty(2, 2))

            def forward(self, value):
                return self.weight.transpose(0, 1)

        module = WeightViewModule()
        block = FunctionalBlock(module, {"weight": "w"})
        weight = torch.arange(4, dtype=torch.float32).view(2, 2)
        expected = weight.T.clone()
        lease = SimpleNamespace(tensors={"w": weight}, released=False, version=0)
        record = block.forward(torch.ones(2, 2), lease, 0)
        weight.fill_(-123)  # Simulate retirement and reuse by a later invocation.
        torch.testing.assert_close(record.output, expected)

    def test_independent_activation_keeps_its_storage(self):
        import torch
        from tierweave.training.adapters.functional import FunctionalBlock

        class IdentityModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.empty(2, 2))

            def forward(self, value):
                return value

        block = FunctionalBlock(IdentityModule(), {"weight": "w"})
        value = torch.ones(2, 2)
        lease = SimpleNamespace(tensors={"w": torch.zeros(2, 2)}, released=False, version=0)
        record = block.forward(value, lease, 0)
        self.assertEqual(record.output.data_ptr(), value.data_ptr())

    def test_custom_backward_weight_view_survives_slot_overwrite(self):
        import torch
        from tierweave.training.adapters.functional import FunctionalBlock

        class WeightGradient(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value, weight):
                ctx.save_for_backward(weight)
                return value * weight

            @staticmethod
            def backward(ctx, gradient):
                weight, = ctx.saved_tensors
                # The regression uses unit upstream gradient. This is the
                # exact input derivative and deliberately aliases the weight.
                return weight, None

        class Module(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.empty(2, 2))

            def forward(self, value):
                return WeightGradient.apply(value, self.weight)

        block = FunctionalBlock(Module(), {"weight": "w"})
        weight = torch.full((2, 2), 3.0)
        lease = SimpleNamespace(tensors={"w": weight}, released=False, version=0)
        sink = SimpleNamespace(parameter_version=lambda key: 0, accumulate=lambda key, value: None)
        record = block.forward(torch.ones(2, 2), lease, 0)
        gradient = block.backward(record, torch.ones(2, 2), lease, sink)
        weight.fill_(-123)
        torch.testing.assert_close(gradient, torch.full((2, 2), 3.0))
