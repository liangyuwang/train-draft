"""Resident retain readers follow one invocation from forward to CPU retirement."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call

from tierweave.core import Lane, TaskContext
from tierweave.runtime import Residency
from tierweave.runtime.backends.device import IncompleteNativeCompletion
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
        reader = graph.tasks[prefix + "f0/load"]
        forward = graph.tasks[prefix + "f0"]
        self.assertIs(reader.lane, Lane.H2D)
        self.assertIn(reader.id, forward.dependencies)
        self.assertNotIn(prefix + "input", ancestors(graph, reader.id))
        self.assertIn(forward.id, graph.tasks[prefix + "f1/load"].dependencies)
        self.assertIn(prefix + "f1/release", graph.tasks[prefix + "f2/load"].dependencies)

        held = reader.action(TaskContext(reader.id, {}, None))
        self.assertIs(held, lease)
        saved = forward.action(TaskContext(forward.id, {prefix + "input": value, reader.id: held}, None))
        self.assertIs(saved, record)
        block.forward.assert_called_once_with(value, lease, 0)
        backward = graph.tasks[prefix + "backward"]
        self.assertIn(reader.id, backward.dependencies)
        inputs = {forward.id: saved, prefix + "b1": gradient, reader.id: held}
        self.assertIs(backward.action(TaskContext(backward.id, inputs, None)), gradient)
        block.backward.assert_called_once_with(record, gradient, lease, engine.store)
        engine.store.acquire_weights.assert_called_once_with(block.parameter_keys, 0)
        self.assertEqual(cleanup.mock_calls, [])
        release = graph.tasks[prefix + "b0/release"]
        self.assertIs(release.lane, Lane.CPU)
        self.assertEqual(set(release.dependencies), {forward.id, backward.id, reader.id})
        release.action(TaskContext(release.id, {forward.id: saved, reader.id: held}, None))
        self.assertEqual(cleanup.mock_calls, [call.record(), call.reader(lease)])
        self.assertIn(release.id, ancestors(graph, "step0/mb1/f0"))
        self.assertIn(release.id, ancestors(graph, "step0/optimizer/stage0.b/apply"))

    def test_failed_forward_does_not_release_a_reader_used_by_unfinished_work(self):
        engine = build_engine(residency=Residency.RESIDENT)
        store = engine.store
        store.acquire_weights = Mock()
        store.release_weights = Mock()
        block = engine.invocations[0].block
        block.forward = Mock(side_effect=IncompleteNativeCompletion("forward still pending"))
        tasks = compile_engine(engine, 1).graph.tasks
        reader = tasks["step0/mb0/f0/load"]
        lease = reader.action(TaskContext(reader.id, {}, None))
        forward = tasks["step0/mb0/f0"]
        inputs = {"step0/mb0/input": object(), reader.id: lease}
        with self.assertRaisesRegex(IncompleteNativeCompletion, "forward still pending"):
            forward.action(TaskContext(forward.id, inputs, None))
        store.release_weights.assert_not_called()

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
