"""Activation-policy definitions for later validation; no dependency installation."""
import copy
from dataclasses import FrozenInstanceError
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.training.adapters.contracts import Invocation
from tierweave.core import TaskContext


class InvocationActivationTests(unittest.TestCase):
    def test_policy_snapshot_and_declared_activation_bound(self):
        legacy = Invocation("legacy", SimpleNamespace(parameter_keys=("w",)))
        self.assertEqual(legacy.activation_policy, "recompute")
        self.assertIsNone(legacy.activation_bytes)
        block = SimpleNamespace(parameter_keys=("w",), activation_policy="retain")
        call = Invocation("saved", block, activation_bytes=1024)
        block.activation_policy = "recompute"
        self.assertEqual(call.activation_policy, "retain")
        self.assertEqual(call.activation_bytes, 1024)
        with self.assertRaises(FrozenInstanceError):
            call.activation_policy = "recompute"

    def test_invalid_policy_and_activation_bound_are_rejected(self):
        for policy in ("offload", "", True, None):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                Invocation("invalid", SimpleNamespace(activation_policy=policy))
        for size in (-1, True, 1.5, "1024"):
            with self.subTest(size=size), self.assertRaises(ValueError):
                Invocation("invalid", SimpleNamespace(), activation_bytes=size)
        self.assertEqual(Invocation("empty", SimpleNamespace(), activation_bytes=0).activation_bytes, 0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch environment")
class FunctionalActivationTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.training.adapters.functional import FunctionalBlock
        from tierweave.runtime import Residency
        from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore

        self.torch = torch
        self.FunctionalBlock = FunctionalBlock
        self.Residency = Residency
        self.OptimizerConfig = OptimizerConfig
        self.ParameterSpec = ParameterSpec
        self.ParameterStore = ParameterStore
        self.ctx = TaskContext("activation-test", {}, None)

    def setup_block(self, module, policy, residency):
        store = self.ParameterStore("cpu", max_pinned_bytes=65536)
        names, identities = {}, {}
        for name, parameter in module.named_parameters(remove_duplicate=False):
            # Shared names refer to the same unique numerical key.
            key = identities.setdefault(id(parameter), name)
            names[name] = key
            if key not in store.entries:
                store.register(self.ParameterSpec(key, dtype="float32", residency=residency,
                    optimizer=self.OptimizerConfig(kind="adamw")), parameter.detach())
        return store, self.FunctionalBlock(module, names, activation_policy=policy)

    def lease(self, store, block):
        staged = store.stage_weights(block.parameter_keys, 0)
        lease = store.load_weights(staged, self.ctx)
        staged.release()  # CPU fallback copies have completed.
        return lease

    def test_both_policies_match_autograd_for_both_weight_residencies(self):
        torch = self.torch
        torch.manual_seed(123)
        base = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.GELU(), torch.nn.Linear(4, 2))
        value, upstream = torch.randn(5, 3), torch.randn(5, 2)
        for policy in ("recompute", "retain"):
            for residency in self.Residency:
                with self.subTest(policy=policy, residency=residency):
                    reference = copy.deepcopy(base)
                    reference_input = value.clone().requires_grad_(True)
                    expected = reference(reference_input)
                    expected.backward(upstream)
                    store, block = self.setup_block(copy.deepcopy(base), policy, residency)
                    forward_lease = self.lease(store, block)
                    with torch.no_grad():
                        record = block.forward(value, forward_lease, 0)
                    torch.testing.assert_close(record.output, expected.detach())
                    self.assertFalse(record.output.requires_grad)
                    if policy == "recompute":
                        store.release_weights(forward_lease)
                        backward_lease = self.lease(store, block)
                    else:
                        backward_lease = forward_lease
                        self.assertIs(record.weight_lease, forward_lease)
                        self.assertIsNone(record.cpu_rng)
                        self.assertTrue(record.graph_output.requires_grad)
                    input_grad = block.backward(record, upstream, backward_lease, store)
                    torch.testing.assert_close(input_grad, reference_input.grad)
                    for name, parameter in reference.named_parameters():
                        torch.testing.assert_close(store.gradient(name), parameter.grad)
                    record.release()
                    store.release_weights(backward_lease)
                    self.assertIsNone(record.graph_output)
                    self.assertIsNone(record.parameters)
                    self.assertIsNone(record.weight_lease)
                    store.weights.require_drained()

    def test_retain_runs_forward_once_and_preserves_rng_after_backward(self):
        torch = self.torch
        module = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Dropout(0.4))
        store, block = self.setup_block(module, "retain", self.Residency.STREAMED)
        lease = self.lease(store, block)
        value = torch.ones(4, 3)
        # Count mathematical forwards independently of the injection mechanism.
        with patch.object(module, "forward", wraps=module.forward) as invoke:
            record = block.forward(value, lease, 0)
            after_forward = torch.get_rng_state().clone()
            block.backward(record, torch.ones_like(record.output), lease, store)
            self.assertEqual(invoke.call_count, 1)
            self.assertTrue(torch.equal(torch.get_rng_state(), after_forward))
        record.release()
        store.release_weights(lease)

    def test_stochastic_backward_consumes_current_rng_after_replay(self):
        torch = self.torch

        class StochasticGradient(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                return value.clone()

            @staticmethod
            def backward(ctx, gradient):
                return gradient * torch.rand_like(gradient)

        class Module(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(2, 2))

            def forward(self, value):
                result = StochasticGradient.apply(value * self.weight)
                return torch.nn.functional.dropout(result, p=0.4, training=self.training)

        value = torch.ones(2, 2)
        reference = Module()
        reference_input = value.clone().requires_grad_(True)
        torch.manual_seed(317)
        expected_output = reference(reference_input)
        torch.rand(7)  # Other forward work may consume RNG before this backward.
        before_backward = torch.get_rng_state().clone()
        expected_weight, expected_input = torch.autograd.grad(
            expected_output, (reference.weight, reference_input), torch.ones_like(expected_output),
        )
        expected_rng = torch.get_rng_state().clone()
        self.assertFalse(torch.equal(before_backward, expected_rng))
        for policy in ("recompute", "retain"):
            with self.subTest(policy=policy):
                store, block = self.setup_block(Module(), policy, self.Residency.STREAMED)
                lease = self.lease(store, block)
                torch.manual_seed(317)
                record = block.forward(value, lease, 0)
                torch.rand(7)
                if policy == "recompute":
                    store.release_weights(lease)
                    lease = self.lease(store, block)
                actual_input = block.backward(record, torch.ones_like(record.output), lease, store)
                torch.testing.assert_close(record.output, expected_output.detach())
                torch.testing.assert_close(store.gradient("weight"), expected_weight)
                torch.testing.assert_close(actual_input, expected_input)
                self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
                record.release()
                store.release_weights(lease)

    def test_recompute_exception_restores_callers_rng(self):
        torch = self.torch

        class FailingReplay(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(2, 2))

            def forward(self, value):
                output = value * self.weight * torch.rand_like(value)
                if torch.is_grad_enabled():
                    raise RuntimeError("replay failed")
                return output

        store, block = self.setup_block(FailingReplay(), "recompute", self.Residency.STREAMED)
        lease = self.lease(store, block)
        record = block.forward(torch.ones(2, 2), lease, 0)
        torch.rand(7)
        before_backward = torch.get_rng_state().clone()
        with self.assertRaisesRegex(RuntimeError, "replay failed"):
            block.backward(record, torch.ones_like(record.output), lease, store)
        self.assertTrue(torch.equal(torch.get_rng_state(), before_backward))
        self.assertFalse(record.consumed)
        store.release_weights(lease)

    def test_prepared_replay_preserves_snapshot_count_and_native_lease_binding(self):
        torch = self.torch
        from tierweave.runtime.backends.rng import prepare_rng

        module = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.4))
        store, block = self.setup_block(module, "recompute", self.Residency.STREAMED)
        lease = self.lease(store, block)
        with patch.object(torch, "get_rng_state", wraps=torch.get_rng_state) as capture, \
             patch.object(torch, "set_rng_state", wraps=torch.set_rng_state) as restore, \
             patch.object(torch.random, "fork_rng", wraps=torch.random.fork_rng) as fork:
            lease.device_operations = SimpleNamespace(
                device=torch.device("cpu"), rng=prepare_rng("cpu"),
            )
            with patch("tierweave.training.adapters.functional.prepare_rng",
                       side_effect=AssertionError("native lease must reuse prepared RNG")):
                record = block.forward(torch.ones(2, 2), lease, 0)
                self.assertEqual(capture.call_count, 1)
                block.backward(record, torch.ones_like(record.output), lease, store)
            # One forward snapshot and fork_rng's snapshot of the caller state;
            # one replay restore and fork_rng's restore of that caller state.
            self.assertEqual(capture.call_count, 2)
            self.assertEqual(restore.call_count, 2)
            fork.assert_called_once_with(devices=())
        record.release()
        store.release_weights(lease)

    def test_legacy_weight_view_binds_rng_from_actual_input_once(self):
        torch = self.torch
        from tierweave.runtime.backends.rng import prepare_rng

        # An adapter may own only a meta template; execution placement belongs
        # to the injected weights and input, not the template parameter device.
        template = torch.nn.Linear(2, 2, device="meta")
        block = self.FunctionalBlock(template, {"weight": "weight", "bias": "bias"})
        tensors = {"weight": torch.ones(2, 2), "bias": torch.zeros(2)}
        legacy = SimpleNamespace(tensors=tensors, version=0, released=False)
        with patch("tierweave.training.adapters.functional.prepare_rng", wraps=prepare_rng) as prepare:
            first = block.forward(torch.ones(2, 2), legacy, 0)
            second = block.forward(torch.ones(2, 2), legacy, 0)
            prepare.assert_called_once_with(torch.device("cpu"))
        torch.testing.assert_close(first.output, torch.full((2, 2), 2.0))
        torch.testing.assert_close(second.output, first.output)

    def test_saved_input_mutation_is_rejected_without_copying_input(self):
        torch = self.torch
        for policy in ("recompute", "retain"):
            with self.subTest(policy=policy):
                store, block = self.setup_block(torch.nn.Linear(2, 2), policy, self.Residency.RESIDENT)
                lease = self.lease(store, block)
                value = torch.ones(2, 2)
                record = block.forward(value, lease, 0)
                self.assertEqual(record.input.data_ptr(), value.data_ptr())
                with torch.no_grad():
                    value.add_(1)
                with self.assertRaisesRegex(RuntimeError, "modified in place between forward and backward"):
                    block.backward(record, torch.ones_like(record.output), lease, store)
                self.assertFalse(record.consumed)

    def test_mutation_during_original_forward_is_rejected_for_both_policies(self):
        torch = self.torch

        class MutatingModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(2, 2))

            def forward(self, value):
                with torch.no_grad():
                    value.add_(1)
                return value * self.weight

        for policy in ("recompute", "retain"):
            with self.subTest(policy=policy):
                store, block = self.setup_block(MutatingModule(), policy, self.Residency.STREAMED)
                lease = self.lease(store, block)
                with self.assertRaisesRegex(RuntimeError, "modified in place during forward"):
                    block.forward(torch.ones(2, 2), lease, 0)

    def test_mutation_only_during_replay_is_rejected(self):
        torch = self.torch

        class MutatingReplay(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(2, 2))

            def forward(self, value):
                if torch.is_grad_enabled():
                    with torch.no_grad():
                        value.add_(1)
                return value * self.weight

        store, block = self.setup_block(MutatingReplay(), "recompute", self.Residency.STREAMED)
        lease = self.lease(store, block)
        record = block.forward(torch.ones(2, 2), lease, 0)
        with self.assertRaisesRegex(RuntimeError, "modified in place during recomputation"):
            block.backward(record, torch.ones_like(record.output), lease, store)
        self.assertFalse(record.consumed)

    def test_training_rejects_inference_tensors_and_inference_mode(self):
        torch = self.torch
        with torch.inference_mode():
            inference_input = torch.ones(2, 2)
        for policy in ("recompute", "retain"):
            with self.subTest(policy=policy):
                store, block = self.setup_block(torch.nn.Linear(2, 2), policy, self.Residency.RESIDENT)
                lease = self.lease(store, block)
                with self.assertRaisesRegex(RuntimeError, "input version tracking"):
                    block.forward(inference_input, lease, 0)
                value = torch.ones(2, 2)
                with torch.inference_mode(), self.assertRaisesRegex(RuntimeError, "under inference_mode"):
                    block.forward(value, lease, 0)
                record = block.forward(value, lease, 0)
                with torch.inference_mode(), self.assertRaisesRegex(RuntimeError, "under inference_mode"):
                    block.backward(record, torch.ones_like(record.output), lease, store)
                block.backward(record, torch.ones_like(record.output), lease, store)
                record.release()
                store.release_weights(lease)

    def test_retain_rejects_replacement_or_released_forward_lease(self):
        torch = self.torch
        store, block = self.setup_block(torch.nn.Linear(2, 2), "retain", self.Residency.STREAMED)
        lease = self.lease(store, block)
        record = block.forward(torch.ones(2, 2), lease, 0)
        with self.assertRaises(RuntimeError):
            record.release()
        other = self.lease(store, block)
        with self.assertRaisesRegex(RuntimeError, "original forward weight lease"):
            block.backward(record, torch.ones_like(record.output), other, store)
        store.release_weights(other)
        store.release_weights(lease)
        with self.assertRaisesRegex(RuntimeError, "released weight lease"):
            block.backward(record, torch.ones_like(record.output), lease, store)

    def test_repeated_retained_calls_keep_independent_graphs_and_sum_shared_gradients(self):
        torch = self.torch
        module = torch.nn.Linear(2, 2, bias=False)
        reference = copy.deepcopy(module)
        store, block = self.setup_block(module, "retain", self.Residency.RESIDENT)
        values = [torch.randn(3, 2), torch.randn(3, 2)]
        records = []
        for value in values:
            lease = self.lease(store, block)
            records.append((block.forward(value, lease, 0), lease))
        self.assertIsNot(records[0][0].graph_output, records[1][0].graph_output)
        for record, lease in reversed(records):
            block.backward(record, torch.ones_like(record.output), lease, store)
            with self.assertRaisesRegex(RuntimeError, "only once"):
                block.backward(record, torch.ones_like(record.output), lease, store)
            record.release()
            store.release_weights(lease)
        sum(reference(value).sum() for value in values).backward()
        torch.testing.assert_close(store.gradient("weight"), reference.weight.grad)
        store.weights.require_drained()

    def test_retained_output_alias_is_detached_and_input_can_be_unused(self):
        torch = self.torch

        class WeightOutput(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(2, 2))

            def forward(self, value):
                return self.weight.T

        store, block = self.setup_block(WeightOutput(), "retain", self.Residency.STREAMED)
        lease = self.lease(store, block)
        record = block.forward(torch.ones(2, 2), lease, 0)
        self.assertNotEqual(record.output.untyped_storage().data_ptr(),
                            lease.tensors["weight"].untyped_storage().data_ptr())
        torch.testing.assert_close(block.backward(record, torch.ones(2, 2), lease, store),
                                   torch.zeros(2, 2))
        torch.testing.assert_close(store.gradient("weight"), torch.ones(2, 2))
        record.release()
        store.release_weights(lease)

    def test_functional_policy_is_validated_and_read_only(self):
        module = self.torch.nn.Linear(2, 2)
        names = {name: name for name, _ in module.named_parameters()}
        with self.assertRaises(ValueError):
            self.FunctionalBlock(module, names, activation_policy="offload")
        block = self.FunctionalBlock(module, names, activation_policy="retain")
        with self.assertRaises(AttributeError):
            block.activation_policy = "recompute"


if __name__ == "__main__":
    unittest.main()
