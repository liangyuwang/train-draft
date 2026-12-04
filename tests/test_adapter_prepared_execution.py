"""Prepared adapter hot paths retain numerical, alias and mutation semantics."""
from copy import deepcopy
from contextlib import ExitStack
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Requires existing PyTorch')
class PreparedAdapterTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.core.parameter_layout import declare_parameter_layout
        from tierweave.runtime.weights import WeightLease
        from tierweave.training.adapters.functional import FunctionalBlock
        self.torch, self.declare, self.Lease, self.Block = torch, declare_parameter_layout, WeightLease, FunctionalBlock
        torch.manual_seed(721)

    def block(self, module, policy='retain', names=None):
        names = names or {name: name for name, _ in module.named_parameters(remove_duplicate=False)}
        return self.Block(module, names, activation_policy=policy)

    def lease(self, module):
        values = {name: value.detach().clone() for name, value in module.named_parameters()}
        return self.Lease(values, tuple(values), 0)

    @staticmethod
    def sink():
        class Sink:
            gradients = None
            def __init__(self):
                self.gradients = {}
            def parameter_version(self, key):
                return 0
            def accumulate(self, key, value):
                self.gradients[key] = value
        return Sink()

    def test_warm_execution_does_not_rediscover_or_use_strict_functional_call(self):
        torch = self.torch
        for policy in ('retain', 'recompute'):
            with self.subTest(policy=policy):
                module = self.declare(torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.SiLU(),
                                                          torch.nn.Linear(5, 3)), 'test.prepared.v1')
                reference = deepcopy(module)
                block, lease = self.block(module, policy), self.lease(module)
                module.to('meta')  # Prepared owner paths must not retain initial parameter tensors.
                value = torch.randn(4, 3, requires_grad=True)
                expected = reference(value)
                dy = torch.randn_like(expected)
                gradients = torch.autograd.grad(expected, (value, *reference.parameters()), dy)
                sink = self.sink()
                with patch.object(module, 'named_modules', side_effect=AssertionError('module discovery')), \
                     patch.object(module, 'named_parameters', side_effect=AssertionError('parameter discovery')), \
                     patch('torch.func.functional_call', side_effect=AssertionError('strict injection')), \
                     patch('tierweave.training.adapters.layouts.sha256', side_effect=AssertionError('hashing')):
                    block.check_execution_contracts()
                    record = block.forward(value.detach(), lease, 0)
                    dx = block.backward(record, dy, lease, sink)
                torch.testing.assert_close(record.output, expected)
                torch.testing.assert_close(dx, gradients[0])
                for (name, _), gradient in zip(reference.named_parameters(), gradients[1:]):
                    torch.testing.assert_close(sink.gradients[name], gradient)
                self.assertTrue(all(parameter.device.type == 'meta' for parameter in module.parameters()))
                record.release()

    def test_prepared_injection_preserves_tied_parameters_and_forward_hooks(self):
        torch = self.torch
        class Tied(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.left = torch.nn.Linear(3, 3, bias=False)
                self.right = self.left
            def forward(self, x):
                return self.left(x) + self.right(x)
        module = self.declare(Tied(), 'test.tied.v1')
        module.register_forward_pre_hook(lambda child, args: (args[0] + 1,))
        module.register_forward_hook(lambda child, args, output: output * 2)
        reference = deepcopy(module)
        original = module.left.weight
        block = self.block(module, names={'left.weight': 'shared', 'right.weight': 'shared'})
        value = torch.randn(2, 3, requires_grad=True)
        dy = torch.randn_like(value)
        expected = reference(value)
        dx, dw = torch.autograd.grad(expected, (value, reference.left.weight), dy)
        lease = self.Lease({'shared': original.detach().clone()}, ('shared',), 0)
        sink = self.sink()
        record = block.forward(value.detach(), lease, 0)
        actual = block.backward(record, dy, lease, sink)
        torch.testing.assert_close(record.output, expected)
        torch.testing.assert_close(actual, dx)
        torch.testing.assert_close(sink.gradients['shared'], dw)
        self.assertIs(module.left.weight, original)
        self.assertIs(module.right.weight, original)

    def test_parametrized_registered_weight_keeps_original_semantics(self):
        torch = self.torch
        class Double(torch.nn.Module):
            def forward(self, value):
                return value * 2
        module = torch.nn.Linear(3, 2, bias=False)
        torch.nn.utils.parametrize.register_parametrization(module, 'weight', Double())
        reference = deepcopy(module)
        block, lease = self.block(module), self.lease(module)
        value = torch.randn(4, 3, requires_grad=True)
        expected = reference(value)
        dx, dw = torch.autograd.grad(expected.sum(), (value, *reference.parameters()))
        sink = self.sink()
        record = block.forward(value.detach(), lease, 0)
        actual = block.backward(record, torch.ones_like(expected), lease, sink)
        torch.testing.assert_close(actual, dx)
        torch.testing.assert_close(sink.gradients['parametrizations.weight.original'], dw)

    def test_custom_attribute_semantics_keep_full_functional_call_fallback(self):
        torch = self.torch
        class Custom(torch.nn.Linear):
            def __getattr__(self, name):
                return super().__getattr__(name)
            def __setattr__(self, name, value):
                super().__setattr__(name, value)
        module = Custom(3, 2)
        block, lease = self.block(module), self.lease(module)
        value = torch.randn(4, 3)
        self.assertIsNone(block._injection.slots)
        with patch('torch.func.functional_call', wraps=torch.func.functional_call) as invoke:
            record = block.forward(value, lease, 0)
            block.backward(record, torch.ones_like(record.output), lease, self.sink())
        self.assertEqual(invoke.call_count, 1)
        torch.testing.assert_close(record.output, module(value))

    def test_failed_call_restores_parameters_and_call_scoped_validation_evidence(self):
        torch = self.torch
        from tierweave.core.parameter_execution import get_parameter_checks
        class Fails(torch.nn.Linear):
            def forward(self, value):
                if get_parameter_checks(self) is None:
                    raise AssertionError('missing call evidence')
                raise ValueError('planned failure')
        module = self.declare(Fails(3, 2), 'test.failure.v1')
        original = dict(module.named_parameters())
        block, lease = self.block(module), self.lease(module)
        with self.assertRaisesRegex(ValueError, 'planned failure'):
            block.forward(torch.randn(2, 3), lease, 0)
        self.assertIsNone(get_parameter_checks(module))
        for name, parameter in module.named_parameters():
            self.assertIs(parameter, original[name])

    def test_topology_parameter_and_buffer_mutations_are_rejected(self):
        torch = self.torch
        mutations = (
            lambda module: setattr(module, 'extra', torch.nn.Linear(3, 3)),
            lambda module: setattr(module, 'weight2', torch.nn.Parameter(torch.ones(3, 3))),
            lambda module: module.register_buffer('state', torch.zeros(1)),
            lambda module: setattr(module, 'weight', torch.nn.Parameter(torch.ones(4, 3))),
        )
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                module = torch.nn.Linear(3, 3)
                block = self.block(module)
                mutate(module)
                with self.assertRaisesRegex(RuntimeError, 'declarations changed'):
                    block.check_execution_contracts()

    def test_parameter_replacement_preserves_alias_partition(self):
        torch = self.torch
        module = torch.nn.Sequential(torch.nn.Linear(3, 3, bias=False), torch.nn.Linear(3, 3, bias=False))
        block = self.block(module)
        module[1].weight = module[0].weight
        with self.assertRaisesRegex(RuntimeError, 'aliases changed'):
            block.check_execution_contracts()

    def test_child_module_reordering_invalidates_cached_execution_schema(self):
        torch = self.torch
        for module in (torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.ReLU()),
                       torch.nn.ModuleDict({'first': torch.nn.Linear(3, 3),
                                            'second': torch.nn.Linear(3, 3)})):
            with self.subTest(module=type(module).__name__):
                block = self.block(module)
                first = next(iter(module._modules))
                module._modules[first] = module._modules.pop(first)
                with patch.object(module, 'named_modules', side_effect=AssertionError('tree walk')):
                    with self.assertRaisesRegex(RuntimeError, 'topology.*changed'):
                        block.check_execution_contracts()

    def test_each_packed_invocation_gets_fresh_autograd_leaves(self):
        torch = self.torch
        from tierweave.core.parameter_layout import ParameterPack
        from tierweave.runtime.parameter_layout import split_packed
        module = torch.nn.Linear(3, 3, bias=False)
        layout = ParameterPack.from_shapes('weight', (('weight', (3, 3)),), (3, 3))
        self.declare(module, 'test.fresh.v1', packs=(layout,))
        block = self.block(module)
        bound, = block.parameter_layouts
        lease = self.Lease(split_packed(module.weight.detach().clone(), bound), bound.keys, 0,
                           parameter_layouts=(bound,))
        first = block._parameters(lease, grad=True)[1][bound.name]
        second = block._parameters(lease, grad=True)[1][bound.name]
        self.assertIsNot(first, second)
        self.assertTrue(first.is_leaf and second.is_leaf)
        self.assertEqual(first.data_ptr(), second.data_ptr())
        first.sum().backward()
        self.assertIsNone(second.grad)

    def test_validation_evidence_falls_back_to_all_members_without_a_physical_lease(self):
        torch = self.torch
        from tierweave.core.parameter_execution import get_parameter_checks
        from tierweave.core.parameter_layout import ParameterPack
        class Local(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Parameter(torch.ones(3))
                self.b = torch.nn.Parameter(torch.ones(3))
            def forward(self, x):
                if len(get_parameter_checks(self)) != 2:
                    raise AssertionError('unpacked weights require complete checks')
                return x * self.a + self.b
        module = Local()
        layout = ParameterPack.from_shapes('ab', (('a', (3,)), ('b', (3,))), (2, 3))
        self.declare(module, 'test.unplanned.v1', packs=(layout,))
        block = self.block(module)
        block.forward(torch.ones(2, 3), self.lease(module), 0)

    def test_packed_backward_does_not_split_without_a_logical_consumer(self):
        torch = self.torch
        from tierweave.core.parameter_layout import ParameterPack, get_parameter_view
        from tierweave.core.parameter_execution import get_parameter_checks
        from tierweave.runtime.parameter_layout import split_packed
        class Packed(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Parameter(torch.randn(3, 3))
                self.b = torch.nn.Parameter(torch.randn(3, 3))
                self.layout = ParameterPack.from_shapes('weights', (('a', (3, 3)), ('b', (3, 3))), (2, 3, 3))
            def forward(self, value):
                checks = get_parameter_checks(self)
                if len(checks) != 1:
                    raise AssertionError('physical validation should use one representative')
                weight = get_parameter_view(self, 'weights')
                return value @ weight.sum(0)
        from tests.test_component_adapter_precision import recipe, select
        for precision in (False, True):
            with self.subTest(precision=precision):
                module = Packed()
                if precision:
                    select(module, recipe())
                self.declare(module, 'test.packed.v1', packs=(module.layout,))
                block = self.block(module)
                layout, = block.parameter_layouts
                storage = torch.stack((module.a, module.b)).detach()
                lease = self.Lease(split_packed(storage, layout), layout.keys, 0, parameter_layouts=(layout,))
                record = block.forward(torch.randn(2, 3), lease, 0)
                sink = self.sink()
                sink.accumulate_packed = lambda actual, gradient: sink.gradients.update({actual.name: gradient})
                with patch('tierweave.training.adapters.functional.split_packed', side_effect=AssertionError('redundant split')):
                    block.backward(record, torch.ones_like(record.output), lease, sink)
                self.assertEqual(tuple(sink.gradients), (layout.name,))

    def test_parallel_phase_reuses_protocol_and_backend_resource_discovery(self):
        torch = self.torch
        from types import SimpleNamespace
        from tierweave.core.communication import GroupSpec
        from tierweave.core.graph import Lane, TaskContext
        from tierweave.training.adapters.deep_ep import make_deep_ep_invocation_factory
        from tierweave.training.adapters.flash_comm import make_flash_comm_invocation_factory
        from tierweave.training.adapters.transformer_engine import make_transformer_engine_invocation_factory
        group, handle = GroupSpec('ep', 'ep', (0, 1)), object()
        class Stream:
            device = torch.device('cuda', 0)
        factories = (
            ('deep_ep', make_deep_ep_invocation_factory, '_buffers'),
            ('flash_comm', make_flash_comm_invocation_factory, '_bindings'),
            ('transformer_engine', make_transformer_engine_invocation_factory, '_streams'),
        )
        for adapter, factory, discover in factories:
            with self.subTest(adapter=adapter), ExitStack() as stack:
                for name, value in (('is_available', True), ('is_initialized', True),
                                    ('get_process_group_ranks', group.ranks), ('get_rank', 0),
                                    ('get_backend', 'nccl')):
                    stack.enter_context(patch.object(torch.distributed, name, return_value=value))
                stack.enter_context(patch.object(torch.distributed, 'group', SimpleNamespace(WORLD=handle)))
                stack.enter_context(patch.object(torch.cuda, 'current_device', return_value=0))
                stack.enter_context(patch.object(torch.cuda, 'Stream', Stream))
                module = torch.nn.Linear(3, 3)
                module.parallel_group, module.parallel_process_group = group, handle
                module.parallel_signature, module.parallel_adapter = 'test.v1', adapter
                module.parallel_buffer = SimpleNamespace(
                    dispatch=lambda: None, combine=lambda: None, runtime=object(), group=handle,
                    dispatch_group_gemm=lambda: None, group_gemm_combine=lambda: None,
                    overlap_context=object(), _finalized=False, ep_group=handle,
                )
                module.parallel_stream = Stream()
                call = factory()('block', module, {name: name for name, _ in module.named_parameters()},
                                 activation_policy='recompute')
                contract = call.plan.contract('forward')
                def context():
                    return TaskContext('phase', {}, SimpleNamespace(device=torch.device('cuda', 0)),
                                       lane=Lane.COMPUTE, communication_order=0, fused=contract)
                stack.enter_context(patch.object(self.Block, 'forward', return_value='ok'))
                call.block.forward(None, None, 0, context=context())
                stack.enter_context(patch.object(module, 'named_modules', side_effect=AssertionError('tree walk')))
                stack.enter_context(patch('tierweave.training.adapters.parallel.literal_eval',
                                          side_effect=AssertionError('protocol parsing')))
                stack.enter_context(patch(f'tierweave.training.adapters.{adapter}.{discover}',
                                          side_effect=AssertionError('resource discovery')))
                self.assertEqual(call.block.forward(None, None, 0, context=context()), 'ok')

    def test_builtin_layout_provider_reuses_immutable_descriptors(self):
        from tierweave.modeling.gpt import GPTConfig
        from tierweave.modeling.gpt.components.ffn.moe import build_sonicmoe
        from tests.test_sonic_moe import _cpu_sonic_spy
        with _cpu_sonic_spy():
            module = build_sonicmoe(GPTConfig(vocab_size=32, hidden_size=16, num_heads=2, intermediate_size=16), num_experts=16)
            block = self.block(module)
            original = module.parameter_layouts()
            with patch('tierweave.modeling.gpt.components.ffn.moe._swiglu_parameter_layouts',
                       side_effect=AssertionError('descriptor rebuild')), \
                 patch.object(module, 'named_modules', side_effect=AssertionError('module discovery')):
                block.check_execution_contracts()
                self.assertIs(module.parameter_layouts(), original)


if __name__ == '__main__':
    unittest.main()
