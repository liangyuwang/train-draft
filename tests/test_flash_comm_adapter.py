"""FlashComm lifetime and completion contracts, without the external runtime."""
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from tierweave.core.communication import GroupSpec
from tierweave.core.graph import Lane, Task, TaskContext
from tierweave.runtime.backends.torch import _run_action
from tierweave.training.adapters.flash_comm import (
    flash_comm_fused_implementations, make_flash_comm_invocation_factory,
)
from tierweave.training.adapters.functional import FunctionalBlock
from tierweave.training.adapters.parallel import make_parallel_invocation_factory
from tests.test_parallel_adapter import ModuleMetadata


class FlashCommAdapterTests(unittest.TestCase):
    def setUp(self):
        self.events, self.handle = [], object()
        self.group = GroupSpec('ep', 'ep', (0, 1))
        self.device = SimpleNamespace(type='cuda', index=0)
        torch, dist = ModuleType('torch'), ModuleType('torch.distributed')
        dist.group = SimpleNamespace(WORLD=self.handle)
        dist.GroupMember = SimpleNamespace(NON_GROUP_MEMBER=object())
        dist.is_available = dist.is_initialized = lambda: True
        dist.get_process_group_ranks = lambda handle: (0, 1)
        dist.get_rank = lambda: 0
        dist.get_backend = lambda handle: 'nccl'
        torch.distributed = dist
        torch.device = lambda kind, index: SimpleNamespace(type=kind, index=index)
        torch.cuda = SimpleNamespace(current_device=lambda: 0,
                                     synchronize=lambda device: self.events.append(('drain', device.index)))
        patches = patch.dict(sys.modules, {'torch': torch, 'torch.distributed': dist})
        patches.start()
        self.addCleanup(patches.stop)

    def module(self):
        module = ModuleMetadata()
        module.parallel_group, module.parallel_process_group = self.group, self.handle
        module.parallel_signature, module.parallel_adapter = 'flash_comm.v1;bf16', 'flash_comm'
        module.parallel_buffer = SimpleNamespace(
            dispatch_group_gemm=lambda: None, group_gemm_combine=lambda: None,
            overlap_context=object(), ep_group=self.handle, _finalized=False,
        )
        return module

    def call(self, module):
        return make_flash_comm_invocation_factory()('block', module, {'weight': 'weight'},
                                                   activation_policy='recompute')

    def context(self, call, phase):
        return TaskContext('block/' + phase, {}, SimpleNamespace(device=self.device), lane=Lane.COMPUTE,
                           communication_order=0, fused=call.plan.contract(phase))

    def test_native_adapter_rejects_undeclared_external_completion(self):
        with self.assertRaisesRegex(ValueError, 'dedicated adapter'):
            make_parallel_invocation_factory()('block', self.module(), {'weight': 'weight'},
                                               activation_policy='retain')
        pure = self.call(ModuleMetadata())
        self.assertIs(type(pure.block), FunctionalBlock)
        self.assertIsNone(pure.communication)

    def test_success_keeps_kernels_and_context_alive_without_device_barrier(self):
        module, phase = self.module(), 'forward'
        call = self.call(module)
        context = self.context(call, phase)
        with patch.object(FunctionalBlock, 'forward', return_value='out'):
            self.assertEqual(call.block.forward('x', 'weights', 0, context=context), 'out')
        flash_comm_fused_implementations()[0].finalize(context)
        self.assertEqual(self.events, [])
        retained = [v for v in context.retained if hasattr(v, 'bindings')]
        self.assertEqual(len(retained), 1)
        self.assertIs(retained[0].bindings[0][1], module.parallel_buffer)
        self.assertIs(retained[0].bindings[0][2], module.parallel_buffer.overlap_context)

    def test_failed_phase_drains_before_releasing_context(self):
        for phase, implementation in zip(('forward', 'backward'), flash_comm_fused_implementations()):
            with self.subTest(phase=phase):
                self.events.clear()
                call = self.call(self.module())
                context = self.context(call, phase)

                def action(ctx):
                    if phase == 'forward':
                        return call.block.forward('x', 'lease', 0, context=ctx)
                    return call.block.backward('record', 'dy', 'lease', 'sink', context=ctx)

                with patch.object(FunctionalBlock, phase, side_effect=RuntimeError('kernel failed')):
                    task = Task('failing', action=action, lane=Lane.COMPUTE, fused=context.fused,
                                communication_order=0)
                    result, error = _run_action(task, context, implementation)
                    self.assertIsNone(result)
                    self.assertIsInstance(error, RuntimeError)
                    self.assertEqual(str(error), 'kernel failed')
                self.assertEqual(self.events, [('drain', 0)])

    def test_context_cannot_be_replaced_finalized_or_rebound(self):
        for mutation, message in (
            (lambda m: setattr(m.parallel_buffer, 'overlap_context', object()), 'changed'),
            (lambda m: setattr(m.parallel_buffer, '_finalized', True), 'finalized'),
            (lambda m: setattr(m.parallel_buffer, 'ep_group', object()), 'group differs'),
        ):
            with self.subTest(message=message):
                module = self.module()
                call = self.call(module)
                mutation(module)
                with self.assertRaisesRegex((ValueError, RuntimeError), message):
                    call.block.forward('x', 'lease', 0, context=self.context(call, 'forward'))

    def test_device_protocol_and_completion_records_are_required(self):
        call = self.call(self.module())
        context = self.context(call, 'forward')
        context.backend.device = SimpleNamespace(type='cuda', index=1)
        with self.assertRaisesRegex(ValueError, 'device'):
            call.block.forward('x', 'lease', 0, context=context)
        context = self.context(call, 'forward')
        context.communication_order = None
        with self.assertRaisesRegex(ValueError, 'communication context'):
            call.block.forward('x', 'lease', 0, context=context)
        with self.assertRaisesRegex(RuntimeError, 'completion record'):
            flash_comm_fused_implementations()[0].finalize(context)

    def test_explicit_world_binding_is_normalized(self):
        module = self.module()
        module.parallel_process_group = None
        call = self.call(module)
        self.assertIs(call.block._process_group, self.handle)

    def test_device_selection_requires_nccl_and_matches_group_placement(self):
        torch = sys.modules['torch']
        with patch.object(torch.distributed, 'get_backend', return_value='gloo'), \
                patch.object(torch.cuda, 'current_device', side_effect=AssertionError('unexpected CUDA probe')):
            with self.assertRaisesRegex(ValueError, 'FlashComm invocations require an NCCL process group'):
                self.call(self.module())
        self.handle = SimpleNamespace(bound_device_id=SimpleNamespace(type='cuda', index=1))
        with self.assertRaisesRegex(ValueError, 'bound device'):
            self.call(self.module())


if __name__ == '__main__':
    unittest.main()
