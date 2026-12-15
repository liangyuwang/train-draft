"""RNG fast paths require explicit effect evidence and observable invalidation."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Requires existing PyTorch')
class ForwardEffectTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.core.module_effects import declare_forward_rng
        from tierweave.runtime.weights import WeightLease
        from tierweave.training.adapters.functional import FunctionalBlock
        self.torch, self.declare, self.Lease, self.Block = torch, declare_forward_rng, WeightLease, FunctionalBlock

    def prepare(self, module):
        parameters = dict(module.named_parameters())
        block = self.Block(module, {name: name for name in parameters})
        lease = self.Lease({name: value.detach().clone() for name, value in parameters.items()}, tuple(parameters), 0)
        return block, lease

    @staticmethod
    def sink():
        class Sink:
            def parameter_version(self, key):
                return 0
            def accumulate(self, key, value):
                pass
        return Sink()

    def test_declared_rng_free_recompute_has_no_rng_snapshot_or_fork(self):
        torch = self.torch
        from tierweave.runtime.backends.rng import TorchRNGOperations

        module = self.declare(torch.nn.Linear(3, 2), False)
        block, lease = self.prepare(module)
        value = torch.randn(4, 3)
        fail_rng = Mock(side_effect=AssertionError('Prepared RNG callback used'))
        lease.device_operations = SimpleNamespace(
            device=value.device,
            rng=TorchRNGOperations(value.device, fail_rng, fail_rng, fail_rng, fail_rng, fail_rng),
        )
        with patch('torch.get_rng_state', side_effect=AssertionError('RNG snapshot')), \
             patch('torch.set_rng_state', side_effect=AssertionError('RNG restore')), \
             patch('torch.random.fork_rng', side_effect=AssertionError('RNG fork')), \
             patch.object(block, '_rng_operations', side_effect=AssertionError('RNG binding')):
            record = block.forward(value, lease, 0)
            actual = block.backward(record, torch.ones_like(record.output), lease, self.sink())
        fail_rng.assert_not_called()
        torch.testing.assert_close(actual, module.weight.sum(0).expand_as(value))
        self.assertIsNone(record.cpu_rng)

    def test_partial_device_capability_keeps_random_replay(self):
        torch = self.torch
        from tierweave.runtime.backends.rng import prepare_rng

        class Random(torch.nn.Module):
            def forward(self, value):
                return value * torch.rand_like(value)

        for capability in (SimpleNamespace(device=torch.device('cpu')),
                           SimpleNamespace(device=torch.device('cpu'), rng=None)):
            with self.subTest(capability=capability):
                block, lease = self.prepare(Random())
                lease.device_operations = capability
                value = torch.ones(2, 3)
                with patch('tierweave.training.adapters.functional.prepare_rng', wraps=prepare_rng) as prepare:
                    record = block.forward(value, lease, 0)
                    torch.rand(7)
                    rng = torch.get_rng_state().clone()
                    actual = block.backward(record, torch.ones_like(value), lease, self.sink())
                    prepare.assert_called_once_with(value.device)
                self.assertIsNotNone(record.cpu_rng)
                torch.testing.assert_close(actual, record.output)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_unknown_and_existing_hooks_replay_random_forward(self):
        torch = self.torch
        class Random(torch.nn.Module):
            def forward(self, value):
                return value * torch.rand_like(value)
        for kind in ('unknown', 'local_hook', 'global_hook'):
            with self.subTest(kind=kind):
                handle = None
                if kind == 'unknown':
                    module = Random()
                else:
                    module = self.declare(torch.nn.Identity(), False)
                    hook = lambda child, args, output: output * torch.rand_like(output)
                    if kind == 'local_hook':
                        handle = module.register_forward_hook(hook)
                    else:
                        handle = torch.nn.modules.module.register_module_forward_hook(hook)
                try:
                    block, lease = self.prepare(module)
                    value = torch.ones(2, 3)
                    record = block.forward(value, lease, 0)
                    rng = torch.get_rng_state().clone()
                    actual = block.backward(record, torch.ones_like(value), lease, self.sink())
                    torch.testing.assert_close(actual, record.output)
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                    self.assertIsNotNone(record.cpu_rng)
                finally:
                    if handle is not None:
                        handle.remove()

    def test_rng_declaration_hook_and_guarded_attribute_changes_invalidate(self):
        torch = self.torch
        mutations = (
            lambda module: self.declare(module, True),
            lambda module: module.register_forward_hook(lambda child, args, output: output),
            lambda module: setattr(module, 'p', 0.3),
            lambda module: setattr(module, 'forward', lambda value: value * torch.rand_like(value)),
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                module = self.declare(torch.nn.Dropout(0), False, guard_attributes=(('', 'p'),))
                block, lease = self.prepare(module)
                record = block.forward(torch.ones(2, 3), lease, 0)
                mutation(module)
                with self.assertRaisesRegex(RuntimeError, 'changed'):
                    block.backward(record, torch.ones_like(record.output), lease, self.sink())

    def test_equal_scalar_of_different_type_invalidates_rng_free_declaration(self):
        torch = self.torch

        class Scale(torch.nn.Module):
            noise = False

            def forward(self, value):
                return value if self.noise is False else value * torch.rand_like(value)

        module = self.declare(Scale(), False, guard_attributes=(('', 'noise'),))
        block, lease = self.prepare(module)
        value = torch.ones(8)
        module.noise = 0
        with self.assertRaisesRegex(RuntimeError, 'RNG attribute changed'):
            block.forward(value, lease, 0)
        # A newly built adapter must now retain random replay.
        block, lease = self.prepare(module)
        record = block.forward(value, lease, 0)
        rng = torch.get_rng_state().clone()
        actual = block.backward(record, value, lease, self.sink())
        torch.testing.assert_close(actual, record.output)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_recompute_after_rng_free_call_changes(self):
        torch = self.torch
        from tierweave.core.module_effects import declare_composed_forward_rng

        for when in ('before_adapter', 'before_forward', 'after_forward'):
            for mutation in ('call', 'forward_code'):
                with self.subTest(when=when, mutation=mutation):
                    class Scale(torch.nn.Module):
                        def __init__(self):
                            super().__init__()
                            self.weight = torch.nn.Parameter(torch.ones(32))

                        def forward(self, value):
                            return value * self.weight

                    def masked(self, value):
                        return value * self.weight * value.new_empty(value.shape).uniform_()

                    def mutate():
                        if mutation == 'call':
                            Scale.__call__ = masked
                        else:
                            Scale.forward.__code__ = masked.__code__

                    child = self.declare(Scale(), False)
                    module = declare_composed_forward_rng(torch.nn.Sequential(child), (child,))
                    if when == 'before_adapter':
                        mutate()
                    block, lease = self.prepare(module)
                    if when == 'before_forward':
                        mutate()
                    value = torch.ones(32)
                    record = block.forward(value, lease, 0)
                    torch.rand(5)
                    rng = torch.get_rng_state().clone()
                    sink = self.sink()
                    sink.accumulate = Mock()
                    if when == 'after_forward':
                        mutate()
                        with self.assertRaisesRegex(RuntimeError, 'changed'):
                            block.backward(record, value, lease, sink)
                        sink.accumulate.assert_not_called()
                    else:
                        gradient = block.backward(record, value, lease, sink)
                        torch.testing.assert_close(gradient, record.output)
                        sink.accumulate.assert_called_once()
                        key, gradient = sink.accumulate.call_args.args
                        self.assertEqual(key, '0.weight')
                        torch.testing.assert_close(gradient, record.output)
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_rng_free_forward_changed_to_opaque_callable_requires_rebuild(self):
        torch = self.torch

        class Identity(torch.nn.Identity):
            pass

        module = self.declare(Identity(), False)
        block, lease = self.prepare(module)

        class Random:
            def __call__(self, value):
                return value * torch.rand_like(value)

        Identity.__call__ = Random()
        with self.assertRaisesRegex(RuntimeError, 'opaque.*rebuild'):
            block.forward(torch.ones(8), lease, 0)
        block, lease = self.prepare(module)
        value = torch.ones(8)
        record = block.forward(value, lease, 0)
        actual = block.backward(record, value, lease, self.sink())
        torch.testing.assert_close(actual, record.output)

    def test_builtin_composition_requires_all_explicit_child_contracts(self):
        torch = self.torch
        from tierweave.core.module_effects import get_forward_rng_contract
        from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt
        config = GPTConfig(vocab_size=8, num_layers=1, hidden_size=4, num_heads=2)
        model = build_gpt(config)
        self.assertFalse(get_forward_rng_contract(model).uses_rng)
        for _, module in model.execution_blocks():
            block, _ = self.prepare(module)
            self.assertFalse(block._schema.replay_rng)
        custom = build_gpt(config, GPTComponents(mlp=lambda cfg: torch.nn.Linear(4, 4)))
        self.assertIsNone(get_forward_rng_contract(custom.blocks[0]))
        self.assertIsNone(get_forward_rng_contract(custom))
        stochastic = build_gpt(GPTConfig(vocab_size=8, num_layers=1, hidden_size=4, num_heads=2, dropout=0.2))
        self.assertTrue(get_forward_rng_contract(stochastic).uses_rng)

    def test_pre_adapter_changes_cannot_inherit_stale_rng_free_evidence(self):
        torch = self.torch
        from tierweave.core.module_effects import declare_composed_forward_rng, get_forward_rng_contract
        for mutation in ('composed_child', 'instance_forward', 'class_forward', 'dropout_attribute'):
            with self.subTest(mutation=mutation):
                if mutation == 'composed_child':
                    module = torch.nn.Sequential(self.declare(torch.nn.Identity(), False))
                    declare_composed_forward_rng(module, (module[0],))
                    module[0] = torch.nn.Dropout(0.5)
                elif mutation == 'dropout_attribute':
                    module = self.declare(torch.nn.Dropout(0), False, guard_attributes=(('', 'p'),))
                    module.p = 0.5
                else:
                    class Identity(torch.nn.Identity):
                        pass
                    module = self.declare(Identity(), False)
                    if mutation == 'instance_forward':
                        module.forward = lambda value: value * torch.rand_like(value)
                    else:
                        Identity.forward = lambda self, value: value * torch.rand_like(value)
                self.assertIsNone(get_forward_rng_contract(module))
                block, lease = self.prepare(module)
                self.assertTrue(block._schema.replay_rng)
                record = block.forward(torch.ones(128), lease, 0)
                rng = torch.get_rng_state().clone()
                actual = block.backward(record, torch.ones_like(record.output), lease, self.sink())
                torch.testing.assert_close(actual, record.output)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_composition_binds_child_declarations_and_does_not_retain_modules(self):
        import gc
        import weakref
        torch = self.torch
        from tierweave.core.module_effects import declare_composed_forward_rng, get_forward_rng_contract
        child = self.declare(torch.nn.Linear(3, 3), False)
        module = declare_composed_forward_rng(torch.nn.Sequential(child), (child,))
        contract = get_forward_rng_contract(module)
        self.assertIsNotNone(contract)
        self.declare(child, True)
        self.assertIsNone(get_forward_rng_contract(module))
        references = weakref.ref(module), weakref.ref(child), weakref.ref(child.weight)
        del module, child
        gc.collect()
        self.assertTrue(all(reference() is None for reference in references))
        self.assertIsNotNone(contract)  # Holding metadata does not hold model storage.

    def test_forward_hook_order_change_invalidates_recompute(self):
        torch = self.torch
        module = self.declare(torch.nn.Identity(), False)
        first = module.register_forward_hook(lambda child, args, output: output + 1)
        module.register_forward_hook(lambda child, args, output: output * 2)
        block, lease = self.prepare(module)
        record = block.forward(torch.ones(3), lease, 0)
        module._forward_hooks.move_to_end(first.id)
        with self.assertRaisesRegex(RuntimeError, 'hook inventory changed'):
            block.backward(record, torch.ones_like(record.output), lease, self.sink())


if __name__ == '__main__':
    unittest.main()
