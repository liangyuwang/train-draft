"""Resident retain readers follow one invocation from forward to CPU retirement."""
from dataclasses import replace
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call

from tierweave.core import TaskContext
from tierweave.runtime import Residency
from tierweave.runtime.backends.device import device_operations_for
from tierweave.training import TrainingEngine

from test_activation_schedule import ancestors, build_engine, compile_engine
from test_block_training_engine import compile_metadata, engine_metadata


class TrainingResidentAcquireTests(unittest.TestCase):
    def test_shared_key_keeps_its_per_invocation_reader_and_prefetch_boundary(self):
        engine = build_engine(residency=Residency.RESIDENT, policies=("retain", "recompute", "retain"))
        lease, value, gradient = object(), object(), object()
        engine.store.acquire_weights = Mock(return_value=lease)
        cleanup = Mock()
        engine.store.release_weights = cleanup.reader
        block = engine.invocations[0].block
        record = SimpleNamespace(output=value, release=cleanup.record)
        block.forward = Mock(return_value=record)
        block.backward = Mock(return_value=gradient)
        graph = compile_engine(engine, 2).graph
        prefix = "step0/mb0/"
        forward = graph.tasks[prefix + "f0"]
        self.assertNotIn(prefix + "f0/load", graph.tasks)
        self.assertIn(forward.id, graph.tasks[prefix + "f1/load"].dependencies)
        self.assertIn(prefix + "f1/release", graph.tasks[prefix + "f2"].dependencies)
        self.assertNotIn(prefix + "f2/load", graph.tasks)
        saved = forward.action(TaskContext(forward.id, {prefix + "input": value}, None))
        engine.store.acquire_weights.assert_called_once_with(block.parameter_keys, 0)
        block.forward.assert_called_once_with(value, lease, 0)
        self.assertIs(saved.output, value)
        backward = graph.tasks[prefix + "backward"]
        self.assertIs(backward.action(TaskContext(backward.id, {forward.id: saved, prefix + "b1": gradient}, None)),
                      gradient)
        block.backward.assert_called_once_with(record, gradient, lease, engine.store)
        self.assertEqual(cleanup.mock_calls, [])
        release = graph.tasks[prefix + "b0/release"]
        self.assertEqual(set(release.dependencies), {forward.id, backward.id})
        release.action(TaskContext(release.id, {forward.id: saved}, None))
        self.assertEqual(cleanup.mock_calls, [call.record(), call.reader(lease)])
        self.assertIn(release.id, ancestors(graph, "step0/mb1/f0"))
        self.assertIn(release.id, ancestors(graph, "step0/optimizer/stage0.b/apply"))

    def test_acquire_precedes_reading_custom_upstream_output(self):
        engine = build_engine(residency=Residency.RESIDENT, policies=("recompute", "retain", "retain"))
        calls, lease = Mock(), object()
        engine.store.acquire_weights = calls.acquire
        engine.store.release_weights = calls.release
        block = engine.invocations[1].block
        block.forward = calls.forward
        calls.acquire.return_value = lease
        class Upstream:
            @property
            def output(self):
                return calls.output()

        task = compile_engine(engine, 1).graph.tasks["step0/mb0/f1"]
        ctx = TaskContext(task.id, {"step0/mb0/f0": Upstream()}, None)
        acquire = call.acquire(block.parameter_keys, 0)
        calls.acquire.side_effect = RuntimeError("stale weights")
        with self.assertRaisesRegex(RuntimeError, "stale weights"):
            task.action(ctx)
        self.assertEqual(calls.mock_calls, [acquire])

        calls.reset_mock()
        calls.acquire.side_effect = None
        calls.output.side_effect = ArithmeticError("unavailable output")
        with self.assertRaisesRegex(ArithmeticError, "unavailable output"):
            task.action(ctx)
        self.assertEqual(calls.mock_calls, [acquire, call.output(), call.release(lease)])

    def test_partial_forward_drains_before_releasing_reader(self):
        for drain_fails in (False, True):
            with self.subTest(drain_fails=drain_fails):
                engine = build_engine(residency=Residency.RESIDENT)
                store = engine.store
                ops = device_operations_for(store)
                order, lease = [], object()
                def complete(*, resources):
                    self.assertEqual(resources, (store, lease))
                    order.append("drain")
                    if drain_fails:
                        raise RuntimeError("unconfirmed work")
                ops.complete_external_event = complete
                store.device_operations = ops
                store.acquire_weights = Mock(return_value=lease)
                store.release_weights = lambda reader: order.append(reader)
                engine.invocations[0].block.forward = Mock(side_effect=ArithmeticError("partial forward"))
                task = compile_engine(engine, 1).graph.tasks["step0/mb0/f0"]
                with self.assertRaisesRegex(RuntimeError if drain_fails else ArithmeticError,
                                            "unconfirmed work" if drain_fails else "partial forward"):
                    task.action(TaskContext(task.id, {"step0/mb0/input": object()}, None))
                self.assertEqual(order, ["drain"] if drain_fails else ["drain", lease])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_failed_cpu_forward_releases_its_reader_without_publication(self):
        import torch
        from tierweave.runtime import Executor, TorchBackend
        from tierweave.training import Microbatch, ParameterSpec, ParameterStore
        from tierweave.training.adapters.contracts import Invocation
        from tierweave.training.adapters.functional import FunctionalBlock

        module = torch.nn.Linear(2, 2, bias=False)
        store = ParameterStore("cpu", max_pinned_bytes=1 << 16)
        store.register(ParameterSpec("weight", residency=Residency.RESIDENT), module.weight.detach().clone())
        block = FunctionalBlock(module, {"weight": "weight"}, activation_policy="retain")
        block.forward = Mock(side_effect=ArithmeticError("failed forward"))
        with TorchBackend("cpu") as backend:
            engine = TrainingEngine(store, (Invocation("layer", block),), Executor(backend))
            batch = Microbatch(torch.ones(1, 2), torch.zeros(1, 2))
            with self.assertRaisesRegex(ArithmeticError, "failed forward"):
                engine.train_step((batch,), lambda output, target: (output - target).square().sum())
        self.assertEqual(store.entries["weight"].active_leases, 0)
        self.assertEqual(store.entries["weight"].version, 0)
        store.close()

    def test_fused_forward_keeps_its_standalone_reader_and_communication_contract(self):
        store, invocation, executor, kwargs = engine_metadata("retain")
        store.acquire_weights = Mock()
        store.entries["weight"].spec = replace(store.entries["weight"].spec, residency=Residency.RESIDENT)
        graph = compile_metadata(TrainingEngine(store, (invocation,), executor, **kwargs)).graph
        forward = graph.tasks["step0/mb0/f0"]
        reader = graph.tasks["step0/mb0/f0/load"]
        self.assertIn(reader.id, forward.dependencies)
        self.assertEqual(forward.fused, invocation.plan.contract("forward"))
        self.assertIsNotNone(forward.communication_order)
        self.assertEqual(forward.resources, {"nic": 1})
        self.assertIn(reader.id, graph.tasks["step0/mb0/b0/release"].dependencies)
