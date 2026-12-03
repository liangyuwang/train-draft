"""Numerical checks run only when an existing PyTorch environment is available."""
import importlib.util
import unittest

from tierweave.core import TaskContext
from tierweave.training import OptimizerConfig


class OptimizerConfigurationTests(unittest.TestCase):
    def test_rejects_invalid_settings(self):
        for settings in ({"kind": "unknown"}, {"lr": float("nan")}, {"momentum": 1}, {"ns_steps": 0}, {"ns_steps": 1.5}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                OptimizerConfig(**settings)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed; no dependencies are downloaded")
class ParameterStoreTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.training import ParameterStore, ParameterSpec
        from tierweave.runtime import Residency

        self.torch = torch
        self.ParameterStore = ParameterStore
        self.ParameterSpec = ParameterSpec
        self.Residency = Residency
        self.ctx = TaskContext("test", {}, None)

    def make_store(self, weight, *, residency=None, config=None, rank=0, capacity=4096):
        store = self.ParameterStore("cpu", rank=rank, max_pinned_bytes=capacity)
        store.register(self.ParameterSpec(
            "weight", residency=residency or self.Residency.STREAMED,
            optimizer=config or OptimizerConfig(kind="adamw"), dtype="float32",
        ), weight)
        return store

    def lease(self, store, version=0):
        staging = store.stage_weights(["weight"], version)
        lease = store.load_weights(staging, self.ctx)
        staging.release()  # CPU copies are complete synchronously in these tests.
        return lease

    def tentative_update(self, store):
        staging = store.stage_optimizer("weight")
        loaded = store.load_optimizer(staging, self.ctx)
        staging.release()
        update = store.compute_update("weight", loaded, self.ctx)
        loaded.release()
        host = store.copy_update_to_cpu(update, self.ctx)
        update.release()
        return host

    def publish(self, store, version):
        staged = store.publication_stage("weight", version)
        tensor = store.load_publication(staged, self.ctx)
        staged.release()
        host = store.copy_publication_to_cpu("weight", version, tensor, self.ctx)
        store.commit_publication(host)

    def test_streaming_recompute_matches_autograd(self):
        from tierweave.training.adapters.functional import FunctionalBlock

        torch = self.torch
        torch.manual_seed(14)
        module = torch.nn.Linear(3, 2, bias=False)
        x = torch.randn(5, 3, requires_grad=True)
        store = self.make_store(module.weight.detach())
        block = FunctionalBlock(module, {"weight": "weight"})
        forward_lease = self.lease(store)
        record = block.forward(x, forward_lease, 0)
        self.assertFalse(record.output.requires_grad)
        store.release_weights(forward_lease)
        self.assertEqual(forward_lease.tensors, {})
        backward_lease = self.lease(store)
        input_gradient = block.backward(record, torch.ones_like(record.output), backward_lease, store)
        store.release_weights(backward_lease)
        module(x).sum().backward()
        torch.testing.assert_close(store.gradient("weight"), module.weight.grad)
        torch.testing.assert_close(input_gradient, x.grad)
        record.release()
        self.assertIsNone(record.input)
        self.assertEqual(store.pool.used_bytes, 0)

    def test_shared_parameter_accumulates_multiple_invocations(self):
        from tierweave.training.adapters.functional import FunctionalBlock

        torch = self.torch
        module = torch.nn.Linear(2, 2, bias=False)
        store = self.make_store(module.weight.detach())
        block = FunctionalBlock(module, {"weight": "weight"})
        inputs = [torch.randn(3, 2), torch.randn(3, 2)]
        records = []
        for input in inputs:
            lease = self.lease(store)
            records.append(block.forward(input, lease, 0))
            store.release_weights(lease)
        for record in records:
            lease = self.lease(store)
            block.backward(record, torch.ones_like(record.output), lease, store)
            store.release_weights(lease)
        sum(module(input).sum() for input in inputs).backward()
        torch.testing.assert_close(store.gradient("weight"), module.weight.grad)

    def test_dropout_replay_preserves_rng(self):
        from tierweave.training.adapters.functional import FunctionalBlock

        torch = self.torch
        module = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False), torch.nn.Dropout(0.5))
        store = self.make_store(module[0].weight.detach())
        block = FunctionalBlock(module, {"0.weight": "weight"})
        lease = self.lease(store)
        record = block.forward(torch.randn(3, 2), lease, 0)
        rng_after_forward = torch.get_rng_state().clone()
        block.backward(record, torch.ones_like(record.output), lease, store)
        self.assertTrue(torch.equal(rng_after_forward, torch.get_rng_state()))
        store.release_weights(lease)

    def test_adamw_matches_pytorch_and_checkpoint_roundtrip(self):
        torch = self.torch
        config = OptimizerConfig(kind="adamw", lr=0.03, weight_decay=0.1, beta1=0.8, beta2=0.95)
        initial = torch.tensor([[1., -2.], [3., -4.]])
        gradient = torch.tensor([[0.3, 0.2], [-0.2, 0.1]])
        reference = torch.nn.Parameter(initial.clone())
        optimizer = torch.optim.AdamW([reference], lr=config.lr, weight_decay=config.weight_decay,
                                     betas=(config.beta1, config.beta2), eps=config.eps)
        reference.grad = gradient.clone()
        optimizer.step()
        store = self.make_store(initial, config=config, residency=self.Residency.RESIDENT)
        store.gradient("weight").copy_(gradient)
        host = self.tentative_update(store)
        store.apply_update(host)
        with self.assertRaises(RuntimeError):
            store.stage_weights(["weight"], 0)
        self.publish(store, 1)
        torch.testing.assert_close(store.entries["weight"].master, reference)
        checkpoint = store.state_dict()
        restored = self.make_store(initial, config=config, residency=self.Residency.RESIDENT)
        restored.load_state_dict(checkpoint)
        torch.testing.assert_close(restored.entries["weight"].master, reference)
        self.assertEqual(restored.entries["weight"].version, 1)
        self.assertEqual(restored.pool.used_bytes, 0)

    def test_rejected_update_does_not_advance_state(self):
        torch = self.torch
        store = self.make_store(torch.ones(2, 2))
        before = store.state_dict()
        store.gradient("weight").fill_(2)
        store.apply_update(self.tentative_update(store), commit=False)
        after = store.state_dict()
        torch.testing.assert_close(before["parameters"]["weight"]["master"], after["parameters"]["weight"]["master"])
        self.assertEqual(after["parameters"]["weight"]["version"], 0)
        self.assertEqual(after["parameters"]["weight"]["optimizer_step"], 0)

    def test_owner_and_staging_bounds(self):
        torch = self.torch
        replica = self.make_store(torch.ones(2, 2), rank=1)
        self.assertIsNone(replica.entries["weight"].master)
        with self.assertRaises(RuntimeError):
            replica.stage_optimizer("weight")
        store = self.make_store(torch.ones(4, 4), capacity=16)
        with self.assertRaises(MemoryError):
            store.stage_weights(["weight"], 0)
        self.assertEqual(store.pool.used_bytes, 0)

    def test_active_lease_blocks_commit(self):
        torch = self.torch
        store = self.make_store(torch.ones(2, 2))
        lease = self.lease(store)
        host = self.tentative_update(store)
        with self.assertRaises(RuntimeError):
            store.apply_update(host)
        store.release_weights(lease)
        store.apply_update(host, commit=False)

    def test_muon_preserves_inputs_and_independent_matrix_units(self):
        from tierweave.training.optimizers import get_optimizer

        torch = self.torch
        config = OptimizerConfig(kind="muon")
        algorithm = get_optimizer(config)
        gradient = torch.randn(3, 4, 2)
        original = gradient.clone()
        state = algorithm.initial_state(gradient, config)
        batched, _ = algorithm.update_direction(gradient, state, config, 1)
        singles = torch.stack([
            algorithm.update_direction(g, algorithm.initial_state(g, config), config, 1)[0] for g in gradient
        ])
        torch.testing.assert_close(batched, singles)
        torch.testing.assert_close(gradient, original)
        self.assertEqual(torch.count_nonzero(state["momentum"]).item(), 0)

    def test_buffered_module_requires_explicit_adapter(self):
        from tierweave.training.adapters.functional import FunctionalBlock

        module = self.torch.nn.BatchNorm1d(2)
        with self.assertRaises(ValueError):
            FunctionalBlock(module, {"weight": "weight", "bias": "bias"})

    def test_unused_differentiable_input_returns_zero_upstream_gradient(self):
        from tierweave.training.adapters.functional import FunctionalBlock

        torch = self.torch

        class ConstantInput(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(2, 2))

            def forward(self, input):
                return self.weight

        module = ConstantInput()
        store = self.make_store(module.weight.detach())
        block = FunctionalBlock(module, {"weight": "weight"})
        lease = self.lease(store)
        record = block.forward(torch.ones(2, 2), lease, 0)
        gradient = block.backward(record, torch.ones(2, 2), lease, store)
        self.assertTrue(torch.equal(gradient, torch.zeros(2, 2)))
        store.release_weights(lease)

    def test_muon_normalization_handles_large_small_and_zero_finite_gradients(self):
        from tierweave.training.optimizers import get_optimizer

        torch = self.torch
        config = OptimizerConfig(kind="muon")
        algorithm = get_optimizer(config)
        base = torch.tensor([[1., 0.5], [-0.25, 0.75], [0.1, -0.2]])
        reference, _ = algorithm.update_direction(base, algorithm.initial_state(base, config), config, 1)
        for scale in (1e30, 1e-30):
            gradient = base * scale
            direction, _ = algorithm.update_direction(gradient, algorithm.initial_state(gradient, config), config, 1)
            self.assertTrue(torch.isfinite(direction).all().item())
            torch.testing.assert_close(direction, reference, rtol=1e-4, atol=1e-5)
        zero = torch.zeros_like(base)
        direction, _ = algorithm.update_direction(zero, algorithm.initial_state(zero, config), config, 1)
        self.assertTrue(torch.equal(direction, zero))


if __name__ == "__main__":
    unittest.main()
