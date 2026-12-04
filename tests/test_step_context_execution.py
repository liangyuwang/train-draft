"""Execution controls bind on actual workers and follow their forward records."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import threading
from types import SimpleNamespace
import unittest

from tierweave.core.execution_bindings import ExecutionAction
from tierweave.core.graph import Lane, Task, TaskContext, TaskGraph
from tierweave.core.step_context import StepContext, bind_step_context, current_step_context
from tierweave.runtime.executor import Executor, ThreadBackend
from tierweave.runtime.backends.torch import _run_action


class StepContextRuntimeTests(unittest.TestCase):
    def test_manual_bound_action_nests_and_restores_after_failure(self):
        outer, inner = StepContext(1, 'outer'), StepContext(2, 'inner')
        context = TaskContext('manual', {}, None)
        def fail(ctx):
            self.assertIs(current_step_context(), inner)
            raise ValueError('action failed')
        action = ExecutionAction(fail, SimpleNamespace(step_context=inner))
        with bind_step_context(outer):
            with self.assertRaisesRegex(ValueError, 'action failed'):
                action(context)
            self.assertIs(current_step_context(), outer)
        self.assertIsNone(current_step_context())

    def test_concurrent_native_workers_have_isolated_contexts_and_clean_reuse(self):
        rendezvous = threading.Barrier(2, timeout=5)
        contexts = (StepContext(3, 'left'), StepContext(4, 'right'))
        def action(ctx):
            before = current_step_context()
            rendezvous.wait()
            return before, current_step_context(), threading.get_ident()
        template = TaskGraph()
        template.add(Task('observe', Lane.CPU, action))
        with ThreadBackend(workers=1) as left, ThreadBackend(workers=1) as right:
            backends = (left, right)
            graphs = tuple(template.bind(SimpleNamespace(step_context=context)) for context in contexts)
            with ThreadPoolExecutor(max_workers=2) as submitters:
                futures = tuple(submitters.submit(Executor(backend).run, graph, outputs=('observe',))
                                for backend, graph in zip(backends, graphs))
                observations = tuple(future.result().outputs['observe'] for future in futures)
            for expected, (before, after, _) in zip(contexts, observations):
                self.assertIs(before, expected)
                self.assertIs(after, expected)
            self.assertNotEqual(observations[0][2], observations[1][2])
            for backend in backends:
                self.assertIsNone(backend._pool.submit(current_step_context).result())
        self.assertIsNone(template.execution_bindings)

    def test_launch_work_and_finalizer_share_context_even_after_failure(self):
        original, ambient = StepContext(5, 'original'), StepContext(6, 'ambient')
        events = []
        failure = ValueError('original launch error')
        class Work:
            def __init__(self, name):
                self.name = name
            def wait(self):
                events.append((self.name, current_step_context()))
        def action(ctx):
            events.append(('action', current_step_context()))
            ctx.track_work(Work('initial wait'))
            raise failure
        def finalize(ctx):
            events.append(('finalizer', current_step_context()))
            ctx.track_work(Work('final wait'))
        task = Task('bound', Lane.COMPUTE, ExecutionAction(action, SimpleNamespace(step_context=original)))
        with bind_step_context(ambient):
            result, error = _run_action(task, TaskContext('bound', {}, None), SimpleNamespace(finalize=finalize))
            self.assertIs(current_step_context(), ambient)
        self.assertIsNone(result)
        self.assertIs(error, failure)
        self.assertEqual([name for name, _ in events], ['action', 'initial wait', 'finalizer', 'final wait'])
        self.assertTrue(all(context is original for _, context in events))

    def test_unbound_runtime_action_does_not_inherit_submitter_controls(self):
        ambient = StepContext(7, 'ambient')
        task = Task('unbound', Lane.COMPUTE, lambda ctx: current_step_context())
        with bind_step_context(ambient):
            result, error = _run_action(task, TaskContext('unbound', {}, None), None)
            self.assertIs(current_step_context(), ambient)
        self.assertIsNone(result)
        self.assertIsNone(error)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Requires existing PyTorch')
class StepContextFunctionalTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.runtime.weights import WeightLease
        from tierweave.training.adapters.functional import FunctionalBlock
        self.torch, self.Lease, self.Block = torch, WeightLease, FunctionalBlock

    def prepare(self, module, policy):
        parameters = dict(module.named_parameters())
        block = self.Block(module, {name: name for name in parameters}, activation_policy=policy)
        lease = self.Lease({name: value.detach().clone() for name, value in parameters.items()}, tuple(parameters), 0)
        gradients, contexts = {}, []
        sink = SimpleNamespace(parameter_version=lambda key: 0,
                               accumulate=lambda key, value: (gradients.__setitem__(key, value),
                                                               contexts.append(current_step_context())))
        return block, lease, sink, gradients, contexts

    def test_original_context_controls_recompute_retain_and_actual_backward(self):
        torch = self.torch
        before = StepContext(0, 'warmup', {'scale': 2.0, 'dropout': 0.5})
        later = StepContext(1, 'main', {'scale': 9.0, 'dropout': 0.0})
        observed = []
        class ObserveBackward(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                return value.clone()
            @staticmethod
            def backward(ctx, gradient):
                observed.append(current_step_context())
                return gradient
        class Controlled(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(3.0))
            def forward(self, value):
                context = current_step_context()
                scale, probability = (1.0, 0.0) if context is None else (
                    context.values['scale'], context.values['dropout'])
                return ObserveBackward.apply(torch.nn.functional.dropout(
                    value * self.weight * scale, p=probability, training=True))
        for policy in ('retain', 'recompute'):
            for original in (None, before):
                with self.subTest(policy=policy, context=original):
                    reference = Controlled()
                    value = torch.ones(64, requires_grad=True)
                    torch.manual_seed(411)
                    with bind_step_context(original):
                        expected = reference(value)
                        dx, dw = torch.autograd.grad(expected.sum(), (value, reference.weight))
                    module = Controlled()
                    block, lease, sink, gradients, sink_contexts = self.prepare(module, policy)
                    torch.manual_seed(411)
                    observed.clear()
                    with bind_step_context(original):
                        record = block.forward(value.detach(), lease, 0)
                    self.assertIs(record.step_context, original)
                    torch.rand(11)  # Unrelated work may consume RNG before replay.
                    rng = torch.get_rng_state().clone()
                    with bind_step_context(later):
                        actual = block.backward(record, torch.ones_like(record.output), lease, sink)
                        self.assertIs(current_step_context(), later)
                    torch.testing.assert_close(record.output, expected)
                    torch.testing.assert_close(actual, dx)
                    torch.testing.assert_close(gradients['weight'], dw)
                    self.assertEqual(observed, [original])
                    self.assertEqual(sink_contexts, [original])
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                    record.release()
                    self.assertIsNone(record.step_context)

    def test_failed_recompute_restores_callers_context(self):
        torch = self.torch
        before, later = StepContext(0, 'first'), StepContext(1, 'second')
        class FailingReplay(torch.nn.Module):
            def forward(self, value):
                if torch.is_grad_enabled():
                    if current_step_context() is not before:
                        raise AssertionError('replay used current step instead of saved step')
                    raise ValueError('replay failed')
                return value * 2
        block, lease, sink, _, _ = self.prepare(FailingReplay(), 'recompute')
        with bind_step_context(before):
            record = block.forward(torch.ones(3), lease, 0)
        with bind_step_context(later):
            with self.assertRaisesRegex(ValueError, 'replay failed'):
                block.backward(record, torch.ones(3), lease, sink)
            self.assertIs(current_step_context(), later)
        self.assertIsNone(current_step_context())

    def test_torch_cpu_worker_binds_fresh_step_values_without_template_capture(self):
        from tierweave.runtime import TorchBackend
        graph = TaskGraph()
        graph.add(Task('read', Lane.COMPUTE, lambda ctx: current_step_context()))
        with TorchBackend('cpu', cpu_workers=1) as backend:
            executor = Executor(backend)
            for step in (StepContext(0, 'phase', {'value': 1}), StepContext(1, 'phase', {'value': 2})):
                bound = graph.bind(SimpleNamespace(step_context=step))
                self.assertIs(executor.run(bound, outputs=('read',)).outputs['read'], step)
                self.assertIsNone(backend._pool.submit(current_step_context).result())
        self.assertIsNone(graph.execution_bindings)

    def _saved_autograd_context_case(self, device):
        torch = self.torch
        original, later = StepContext(0, 'first', {'scale': 2}), StepContext(1, 'next', {'scale': 9})
        class SavedControl(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                ctx.step_context = current_step_context()
                return value * ctx.step_context.values['scale']
            @staticmethod
            def backward(ctx, gradient):
                # Portable to autograd engine threads: bind explicit saved state.
                with bind_step_context(ctx.step_context):
                    return gradient * current_step_context().values['scale']
        class Module(torch.nn.Module):
            def forward(self, value):
                return SavedControl.apply(value)
        for policy in ('retain', 'recompute'):
            block, lease, sink, _, _ = self.prepare(Module(), policy)
            value = torch.ones(8, device=device)
            with bind_step_context(original):
                record = block.forward(value, lease, 0)
            with bind_step_context(later):
                actual = block.backward(record, torch.ones_like(record.output), lease, sink)
                self.assertIs(current_step_context(), later)
            torch.testing.assert_close(actual, value * 2)

    def test_custom_autograd_can_save_explicit_context_for_backward(self):
        self._saved_autograd_context_case('cpu')

    def test_cuda_custom_autograd_saves_context_across_engine_threads(self):
        if not self.torch.cuda.is_available():
            self.skipTest('CUDA is unavailable')
        self._saved_autograd_context_case('cuda')


if __name__ == '__main__':
    unittest.main()
