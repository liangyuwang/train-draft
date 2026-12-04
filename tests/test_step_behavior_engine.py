"""Step controls are fresh run state; phases own the reusable structure."""
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.core.graph import TaskContext
from tierweave.runtime.executor import ExecutionResult
from tierweave.training.compilation.contracts import Microbatch
from tierweave.training.policy.step_behavior import StepBehavior, StepField

from test_training_plan_cache import TensorMetadata, metadata_engine


class StepBehaviorEngineTests(unittest.TestCase):
    def setUp(self):
        self.behavior = StepBehavior(
            runtime={"coefficient": StepField("float", 1.0)},
            structural={"algorithm": "ordinary"},
        )
        self.batches = (Microbatch(TensorMetadata()),)
        self.loss = lambda *_: None

    def test_fresh_values_reuse_template_without_retaining_context(self):
        engine, _, _ = metadata_engine(behavior=self.behavior)
        graphs, contexts = [], []

        def run(graph, *, outputs):
            graphs.append(graph)
            context = TaskContext("step/begin", {}, None)
            graph.tasks[context.task_id].action(context)
            contexts.append(context.bindings.step_context)
            return ExecutionResult({outputs[0]: 0.0}, (), 0.0)

        engine.executor.run.side_effect = run
        supplied = {"coefficient": 0.25}
        with patch.object(engine, "_compile_step", wraps=engine._compile_step) as compile_step:
            engine.train_step(self.batches, self.loss, controls=supplied)
            supplied["coefficient"] = 0.5
            engine.train_step(self.batches, self.loss, controls=supplied)
            engine.train_step(self.batches, self.loss)
        self.assertEqual(compile_step.call_count, 1)
        self.assertEqual([item.step_index for item in contexts], [0, 1, 2])
        self.assertEqual([item.values["coefficient"] for item in contexts], [0.25, 0.5, 1.0])
        self.assertTrue(all(item.values["algorithm"] == "ordinary" for item in contexts))
        self.assertIs(graphs[0].execution_plan(), graphs[1].execution_plan())
        self.assertIsNone(next(iter(engine._plan_cache.values())).template.graph.execution_bindings)

    def test_registered_phases_inherit_or_replace_behavior_and_cache_separately(self):
        engine, _, _ = metadata_engine(behavior=self.behavior)
        engine.register_phase("inherited")
        engine.register_phase("alternate", behavior=StepBehavior(
            runtime={"coefficient": StepField("float", 2.0)},
            structural={"algorithm": "alternate"}, update_parameters=False))
        engine.register_phase("empty", behavior=StepBehavior())
        self.assertIs(engine._phases["inherited"].behavior, engine._phases["default"].behavior)
        self.assertFalse(engine._phases["empty"].behavior.runtime)
        graphs = []
        engine.executor.run.side_effect = lambda graph, outputs: (
            graphs.append(graph) or ExecutionResult({outputs[0]: 0.0}, (), 0.0))
        with patch.object(engine, "_compile_step", wraps=engine._compile_step) as compile_step:
            for phase in ("default", "alternate", "default", "alternate"):
                engine.train_step(self.batches, self.loss, phase=phase)
        self.assertEqual(compile_step.call_count, 2)
        self.assertIs(graphs[0].execution_plan(), graphs[2].execution_plan())
        self.assertIs(graphs[1].execution_plan(), graphs[3].execution_plan())
        self.assertIsNot(graphs[0].execution_plan(), graphs[1].execution_plan())
        self.assertEqual([graph.execution_bindings.step_context.values["algorithm"] for graph in graphs],
                         ["ordinary", "alternate", "ordinary", "alternate"])
        self.assertIn("step/optimizer/weight/compute", graphs[0].tasks)
        self.assertNotIn("step/optimizer/weight/compute", graphs[1].tasks)
        self.assertIn("step/publish/weight/prepare_unchanged", graphs[1].tasks)

    def test_compile_step_binds_independent_context_and_does_not_populate_cache(self):
        engine, _, _ = metadata_engine(behavior=self.behavior)
        first = engine.compile_step(self.batches, self.loss, capture_external_stream=False,
                                    controls={"coefficient": 0.25})
        second = engine.compile_step(self.batches, self.loss, capture_external_stream=False,
                                     controls={"coefficient": 0.5})
        self.assertEqual(first.graph.execution_bindings.step_context.values["coefficient"], 0.25)
        self.assertEqual(second.graph.execution_bindings.step_context.values["coefficient"], 0.5)
        context = TaskContext("step0/begin", {}, None)
        first.graph.tasks[context.task_id].action(context)
        self.assertIs(context.bindings, first.graph.execution_bindings)
        self.assertFalse(engine._plan_cache)

    def test_invalid_controls_fail_before_compilation_or_execution(self):
        cases = (({"unknown": 1}, ValueError, "Undeclared"),
                 ({"coefficient": 1}, TypeError, "exact dtype"),
                 ({"algorithm": "changed"}, ValueError, "Structural"))
        for controls, error, message in cases:
            with self.subTest(controls=controls):
                engine, _, _ = metadata_engine(behavior=self.behavior)
                with patch.object(engine, "_cached_step", wraps=engine._cached_step) as cached:
                    with self.assertRaisesRegex(error, message):
                        engine.train_step(self.batches, self.loss, controls=controls)
                cached.assert_not_called()
                engine.executor.run.assert_not_called()
                self.assertTrue(engine._failed)

    def test_invalid_preview_does_not_fail_engine_and_behavior_replacement_is_rejected(self):
        engine, _, _ = metadata_engine(behavior=self.behavior)
        with self.assertRaisesRegex(ValueError, "Undeclared"):
            engine.compile_step(self.batches, self.loss, controls={"unknown": True})
        self.assertFalse(engine._failed)
        engine.behavior = StepBehavior()
        with self.assertRaisesRegex(ValueError, "setup changed"):
            engine.compile_step(self.batches, self.loss, capture_external_stream=False)

    def test_legacy_communicator_cannot_silently_skip_behavior_agreement(self):
        engine, _, _ = metadata_engine(behavior=self.behavior)
        engine.communicator = SimpleNamespace(groups=SimpleNamespace(preflight=Mock()))
        with self.assertRaisesRegex(ValueError, "explicit communicator mesh"):
            engine.train_step(self.batches, self.loss)
        engine.executor.run.assert_not_called()

    def test_behavior_guard_uses_exact_scalar_identity_not_python_numeric_equality(self):
        for initial, changed in ((False, 0), (0.0, -0.0)):
            with self.subTest(initial=initial, changed=changed):
                engine, _, _ = metadata_engine(behavior=StepBehavior(structural={"method": initial}))
                engine.behavior = StepBehavior(structural={"method": changed})
                with self.assertRaisesRegex(ValueError, "setup changed"):
                    engine.compile_step(self.batches, self.loss, capture_external_stream=False)
        engine, _, _ = metadata_engine()
        engine.behavior = {"method": 0}
        with self.assertRaisesRegex(TypeError, "behavior must be a StepBehavior"):
            engine.compile_step(self.batches, self.loss, capture_external_stream=False)


class DistributedBehaviorSelectionTests(unittest.TestCase):
    def setUp(self):
        self.behavior = StepBehavior(runtime={"coefficient": StepField("float", 1.0)})
        self.engine, _, _ = metadata_engine(behavior=self.behavior)
        self.batches = (Microbatch(TensorMetadata()),)
        self.loss = lambda *_: None
        self.cached = self.engine._cached_step(self.batches, self.loss, 1.0, "default")
        self.engine.communicator = SimpleNamespace(groups=SimpleNamespace(mesh=SimpleNamespace(world_size=2)))
        self.engine._mesh = self.engine.communicator.groups.mesh
        self.engine._certify_pipeline = Mock()
        self.control = object()
        self.packets = []

    def modules(self, alter=lambda peer: peer):
        torch, dist = ModuleType("torch"), ModuleType("torch.distributed")
        torch.distributed = dist
        dist.get_backend = lambda _: "gloo"
        dist.get_world_size = lambda _: 2

        def gather(output, packet, *, group):
            self.packets.append(packet)
            output[:] = [packet, alter((1, *packet[1:]))]

        dist.all_gather_object = gather
        return {"torch": torch, "torch.distributed": dist}

    def test_cold_and_warm_steps_agree_fresh_controls_without_recertifying(self):
        with patch.object(self.engine, "_cached_step", return_value=self.cached), \
                patch.dict("sys.modules", self.modules()):
            for value in (0.25, 0.5):
                self.engine.train_step(self.batches, self.loss, controls={"coefficient": value},
                                       control_group=self.control)
        self.engine._certify_pipeline.assert_called_once()
        expected = [(self.behavior.signature, self.behavior.resolve(
            {"coefficient": value}, step_index=index, phase="default").signature)
            for index, value in enumerate((0.25, 0.5))]
        self.assertEqual([packet[11] for packet in self.packets], expected)
        self.assertEqual(self.engine.executor.run.call_count, 2)

    def test_schema_value_or_type_disagreement_stops_before_configuration(self):
        local = (self.behavior.signature,
                 self.behavior.resolve(step_index=0, phase="default").signature)
        alternatives = (
            (StepBehavior(runtime={"coefficient": StepField("float", 2.0)}).signature, local[1]),
            (local[0], self.behavior.resolve({"coefficient": 2.0}, step_index=0, phase="default").signature),
            (local[0], (0, "default", (("coefficient", "int", 1),))),
        )
        for alternate in alternatives:
            with self.subTest(alternate=alternate), \
                    patch.dict("sys.modules", self.modules(lambda peer: (*peer[:11], alternate))):
                with self.assertRaisesRegex(ValueError, "step behavior or control values"):
                    self.engine._select_distributed_plan(self.cached, "default", 1, self.control, None,
                                                         behavior_signature=local)
                self.assertIsNone(self.engine._communication_concurrency)
        self.engine._certify_pipeline.assert_not_called()
        self.engine.executor.run.assert_not_called()

    def test_invalid_local_control_is_shared_even_before_cache_lookup(self):
        with patch.object(self.engine, "_cached_step") as cached, \
                patch.dict("sys.modules", self.modules()):
            with self.assertRaisesRegex(RuntimeError, "Distributed plan selection failed.*Undeclared"):
                self.engine.train_step(self.batches, self.loss, controls={"unknown": 1},
                                       control_group=self.control)
        cached.assert_not_called()
        self.assertIn("Undeclared", self.packets[0][5])
        self.engine._certify_pipeline.assert_not_called()
        self.engine.executor.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
