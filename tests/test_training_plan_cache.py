"""Metadata-only specifications for phase admission and per-step template bindings."""
from dataclasses import replace
import gc
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

from tierweave.training.adapters.contracts import Invocation
from tierweave.core import GroupSpec, TaskContext
from tierweave.runtime import ExecutionResult, Residency
from tierweave.training import EngineConfig, Microbatch, ParameterSpec, TrainingEngine
from tierweave.training.optimizers import OptimizerConfig, get_optimizer
from tierweave.training.planning import plan_bucket_layout
from tierweave.training.state.layout import ParameterLayoutSpec


class TensorMetadata:
    def __init__(self, shape=(2, 2), *, dtype="float32", device="cpu"):
        self.shape = shape
        self.dtype = dtype
        self.device = SimpleNamespace(type=device, index=None)

    def numel(self):
        result = 1
        for dimension in self.shape:
            result *= dimension
        return result

    def element_size(self):
        return 4


def metadata_engine(*, keys=("weight",), residency=Residency.STREAMED, policy="recompute",
                    config=None, plan_cache_size=8, behavior=None):
    calls = tuple(Invocation(key, SimpleNamespace(parameter_keys=(key,), activation_policy=policy),
                             activation_bytes=32) for key in keys)
    store = SimpleNamespace(
        rank=0, device=SimpleNamespace(type="cpu"), pool=SimpleNamespace(capacity_bytes=1 << 20),
        entries={key: SimpleNamespace(
            spec=ParameterSpec(key, dtype="float32", residency=residency), backing=TensorMetadata(),
            gradient=TensorMetadata(), optimizer_state={"momentum": TensorMetadata()}, version=0,
        ) for key in keys}, begin_step=Mock(),
    )
    executor = SimpleNamespace(run=Mock(), backend=SimpleNamespace(), capacities={}, max_in_flight=64)
    executor.run.side_effect = lambda graph, outputs: ExecutionResult({outputs[0]: 1.0}, (), 0.0)
    engine = TrainingEngine(store, calls, executor, config=config or EngineConfig(
        prefetch_depth=2, optimizer_window=2), plan_cache_size=plan_cache_size, behavior=behavior)
    return engine, store, calls


class PhaseAdmissionTests(unittest.TestCase):
    def test_smaller_windows_fit_existing_slots_without_reconfiguration(self):
        engine, store, calls = metadata_engine()
        store.configure_slots = Mock()
        smaller = EngineConfig(prefetch_depth=1, optimizer_window=1, grad_transfer_window=1)
        engine.register_phase("compact", calls, config=smaller)
        self.assertEqual(engine.slot_layouts(phase="compact")[0]["weights"][1], 1)
        self.assertEqual(engine.slot_layouts()[0]["weights"][1], 2)
        store.configure_slots.assert_not_called()
        with self.assertRaisesRegex(ValueError, "unique"):
            engine.register_phase("compact", calls)

    def test_rejects_larger_slot_or_new_retained_streamed_membership(self):
        engine, _, calls = metadata_engine(keys=("a", "b"))
        joined = (Invocation("joined", SimpleNamespace(parameter_keys=("a", "b"))),)
        with self.assertRaisesRegex(ValueError, "reserved weights slots"):
            engine.register_phase("joined", joined)
        with self.assertRaisesRegex(ValueError, "reserved"):
            engine.register_phase("larger", config=EngineConfig(prefetch_depth=3))
        retained = tuple(replace(call, block=SimpleNamespace(
            parameter_keys=call.block.parameter_keys, activation_policy="retain")) for call in calls)
        with self.assertRaisesRegex(ValueError, "retained weight storage"):
            engine.register_phase("retained", retained)
        with self.assertRaisesRegex(ValueError, "store keys"):
            engine.register_phase("missing", calls[:1])
        # Failed registration must not reserve the name.
        engine.register_phase("joined", calls)

    def test_resident_activation_policy_can_change_at_step_boundaries(self):
        engine, _, calls = metadata_engine(residency=Residency.RESIDENT)
        retained = tuple(replace(call, block=SimpleNamespace(
            parameter_keys=call.block.parameter_keys, activation_policy="retain")) for call in calls)
        engine.register_phase("retained", retained)
        self.assertEqual(engine.retained_memory(1, phase="retained")["retained_weight_bytes"], 0)
        engine._running = True
        with self.assertRaisesRegex(RuntimeError, "drained"):
            engine.register_phase("busy")
        engine._running = False
        engine._failed = True
        with self.assertRaisesRegex(RuntimeError, "healthy"):
            engine.register_phase("failed")

    def test_plan_cache_capacity_must_be_positive_integer(self):
        for capacity in (0, -1, True, 1.5):
            with self.subTest(capacity=capacity), self.assertRaisesRegex(ValueError, "plan_cache_size"):
                metadata_engine(plan_cache_size=capacity)


class TrainingTemplateTests(unittest.TestCase):
    def test_steps_reuse_structure_and_bind_new_values_versions_and_scale(self):
        engine, store, _ = metadata_engine()
        plans, bindings = [], []

        def run(graph, *, outputs):
            plans.append(graph.execution_plan())
            begin = graph.tasks["step/begin"]
            context = TaskContext(begin.id, {}, None)
            begin.action(context)
            bindings.append(context.bindings)
            return ExecutionResult({outputs[0]: 1.0}, (), 0.0)

        engine.executor.run.side_effect = run
        first, second = Microbatch(TensorMetadata()), Microbatch(TensorMetadata())
        with patch.object(engine, "_compile_step", wraps=engine._compile_step) as compile_step:
            self.assertEqual(engine.train_step((first,), lambda *_: None, loss_scale=0.25).version, 1)
            entry = store.entries["weight"]
            entry.spec = replace(entry.spec, optimizer=replace(entry.spec.optimizer, lr=0.002))
            self.assertEqual(engine.train_step((second,), lambda *_: None, loss_scale=0.5).version, 2)
            self.assertEqual(compile_step.call_count, 1)
        self.assertIs(plans[0], plans[1])
        self.assertEqual([binding.version for binding in bindings], [0, 1])
        self.assertEqual([binding.loss_scale for binding in bindings], [0.25, 0.5])
        self.assertIs(bindings[0].batches[0], first)
        self.assertIs(bindings[1].batches[0], second)
        self.assertEqual([call.args for call in store.begin_step.call_args_list], [(0,), (1,)])

    def test_shape_dtype_device_and_microbatch_count_bound_the_cache(self):
        engine, _, _ = metadata_engine(plan_cache_size=1)
        plans = []

        def run(graph, *, outputs):
            plans.append(graph.execution_plan())
            return ExecutionResult({outputs[0]: 0.0}, (), 0.0)

        engine.executor.run.side_effect = run
        variants = (
            (Microbatch(TensorMetadata()),),
            (Microbatch(TensorMetadata((3, 2))),),
            (Microbatch(TensorMetadata(dtype="bfloat16")),),
            (Microbatch(TensorMetadata(device="cuda")),),
            (Microbatch(TensorMetadata()), Microbatch(TensorMetadata())),
            (Microbatch(TensorMetadata()),),
        )
        with patch.object(engine, "_compile_step", wraps=engine._compile_step) as compile_step:
            for batches in variants:
                engine.train_step(batches, lambda *_: None)
            self.assertEqual(compile_step.call_count, len(variants))
        self.assertEqual(len(engine._plan_cache), 1)
        self.assertIsNot(plans[0], plans[-1])

    def test_default_and_resident_retain_phase_have_separate_reusable_templates(self):
        engine, _, calls = metadata_engine(residency=Residency.RESIDENT)
        retained = tuple(replace(call, block=SimpleNamespace(
            parameter_keys=call.block.parameter_keys, activation_policy="retain")) for call in calls)
        engine.register_phase("retained", retained, config=EngineConfig(prefetch_depth=1, optimizer_window=1))
        plans = []

        def run(graph, *, outputs):
            plans.append(graph.execution_plan())
            return ExecutionResult({outputs[0]: 0.0}, (), 0.0)

        engine.executor.run.side_effect = run
        for phase in ("default", "retained", "default", "retained"):
            engine.train_step((Microbatch(TensorMetadata()),), lambda *_: None, phase=phase)
        self.assertIs(plans[0], plans[2])
        self.assertIs(plans[1], plans[3])
        self.assertIsNot(plans[0], plans[1])
        self.assertIn("step/mb0/b0/load", plans[0].dependencies)
        self.assertNotIn("step/mb0/b0/load", plans[1].dependencies)

    def test_cache_does_not_retain_first_step_payload_or_loss_callable(self):
        class Loss:
            def __call__(self, output, target):
                raise AssertionError("Metadata executor must not compute a loss")

        engine, _, _ = metadata_engine()
        payload, loss = TensorMetadata(), Loss()
        payload_ref, loss_ref = weakref.ref(payload), weakref.ref(loss)
        engine.train_step((Microbatch(payload),), loss)
        # Mock call history, unlike the engine cache, owns its call arguments.
        engine.executor.run.reset_mock()
        del payload, loss
        gc.collect()
        self.assertIsNone(payload_ref())
        self.assertIsNone(loss_ref())
        self.assertEqual(len(engine._plan_cache), 1)

    def test_phase_saved_state_budget_and_missing_input_are_checked_on_cache_hits(self):
        engine, _, calls = metadata_engine(residency=Residency.RESIDENT)
        engine.register_phase("small", calls, config=EngineConfig(max_retained_bytes=16))
        with self.assertRaisesRegex(ValueError, "Saved activations"):
            engine.compile_step((Microbatch(TensorMetadata()),), lambda *_: None,
                                phase="small", capture_external_stream=False)
        engine.train_step((Microbatch(TensorMetadata()),), lambda *_: None)
        with self.assertRaisesRegex(ValueError, "require inputs"):
            engine.train_step((Microbatch(None),), lambda *_: None)
        self.assertEqual(engine.executor.run.call_count, 1)

    def test_mutable_block_parameter_keys_are_rejected_on_cache_hit(self):
        engine, _, calls = metadata_engine()
        engine.train_step((Microbatch(TensorMetadata()),), lambda *_: None)
        calls[0].block.parameter_keys = ("undeclared",)
        with self.assertRaisesRegex(ValueError, "parameter keys changed"):
            engine.train_step((Microbatch(TensorMetadata()),), lambda *_: None)
        self.assertEqual(engine.executor.run.call_count, 1)

    def device_reduced_engine(self, *kinds):
        initial, store, calls = metadata_engine(keys=kinds, residency=Residency.RESIDENT)
        declarations = []
        for kind, entry in store.entries.items():
            config = OptimizerConfig(kind=kind)
            entry.spec = replace(entry.spec, optimizer=config)
            state_names = get_optimizer(config).plan(entry.backing.shape, config).state_names
            entry.optimizer_state = {name: TensorMetadata() for name in state_names}
            declarations.append(ParameterLayoutSpec(kind, entry.backing.shape, 0, "replicas",
                                                    dtype="float32", state_names=state_names))
        store.layout_plan = plan_bucket_layout(declarations, (GroupSpec("replicas", "dense_dp", (0,)),),
                                              rank_stages={0: 0}, rank_hosts={0: 0})
        bucket, = store.layout_plan.buckets
        store.buckets = {bucket.id: bucket}
        store.prepare_optimizer_artifacts = Mock()
        store.optimizer_branches_disjoint = Mock(return_value=True)
        return TrainingEngine(store, calls, initial.executor), bucket

    def test_warm_mixed_owner_bucket_rejects_new_muon_commit_callback(self):
        from tests.test_component_updates import ancestors

        engine, bucket = self.device_reduced_engine("adamw", "muon")
        batches = (Microbatch(TensorMetadata()),)
        loss = lambda *_: None
        engine.train_step(batches, loss)
        native = engine.executor.run.call_args.args[0]
        prefix = f"step/optimizer/{bucket.id}"
        self.assertIn(prefix + "/apply", native.tasks)
        self.assertNotIn(prefix + "/apply", ancestors(native, prefix + "/gradient_to_cpu"))
        self.assertNotIn(prefix + "/apply", ancestors(native, prefix + "/adamw_apply"))
        muon = get_optimizer(engine.store.entries["muon"].spec.optimizer)
        with patch.object(muon, "apply_master_", wraps=muon.apply_master_):
            with self.assertRaisesRegex(ValueError, "rebuild storage and engine"):
                engine.train_step(batches, loss)
        self.assertEqual(engine.executor.run.call_count, 1)

    def test_pure_muon_owner_bucket_reuses_template_after_commit_callback_changes(self):
        engine, _ = self.device_reduced_engine("muon")
        batches = (Microbatch(TensorMetadata()),)
        muon = get_optimizer(engine.store.entries["muon"].spec.optimizer)
        engine.train_step(batches, lambda *_: None)
        native = engine.executor.run.call_args.args[0].execution_plan()
        with patch.object(muon, "apply_master_", wraps=muon.apply_master_):
            engine.train_step(batches, lambda *_: None)
        self.assertIs(engine.executor.run.call_args.args[0].execution_plan(), native)
        engine.store.optimizer_branches_disjoint.assert_not_called()

    def test_mixed_bucket_reselects_template_when_storage_aliases_change(self):
        from tests.test_component_updates import ancestors

        engine, bucket = self.device_reduced_engine("adamw", "muon")
        batches = (Microbatch(TensorMetadata()),)
        prefix = f"step/optimizer/{bucket.id}"
        plans = []
        for disjoint in (True, False, True):
            engine.store.optimizer_branches_disjoint.return_value = disjoint
            engine.train_step(batches, lambda *_: None)
            graph = engine.executor.run.call_args.args[0]
            self.assertEqual(prefix + "/apply" in ancestors(graph, prefix + "/gradient_to_cpu"), not disjoint)
            plans.append(graph.execution_plan())
        self.assertIsNot(plans[0], plans[1])
        self.assertIs(plans[0], plans[2])

    def test_backend_validation_is_not_skipped_on_cache_hit(self):
        engine, _, _ = metadata_engine()
        engine.train_step((Microbatch(TensorMetadata()),), lambda *_: None)
        engine.executor.backend.validate_graph = Mock(side_effect=ValueError("unsupported backend protocol"))
        with self.assertRaisesRegex(ValueError, "unsupported backend protocol"):
            engine.train_step((Microbatch(TensorMetadata()),), lambda *_: None)
        self.assertEqual(engine.executor.run.call_count, 1)


class DistributedSelectionTests(unittest.TestCase):
    def setUp(self):
        self.engine, _, _ = metadata_engine()
        self.cached = self.engine._cached_step((Microbatch(TensorMetadata()),), lambda *_: None, 1.0, "default")
        self.engine.communicator = SimpleNamespace(groups=SimpleNamespace(mesh=SimpleNamespace(world_size=2)))
        self.engine._mesh = self.engine.communicator.groups.mesh
        self.engine._certify_pipeline = Mock()
        self.control = object()

    def modules(self, other):
        torch = ModuleType("torch")
        distributed = ModuleType("torch.distributed")
        distributed.get_backend = lambda _: "gloo"
        distributed.get_world_size = lambda _: 2

        def gather(output, packet, *, group):
            output[:] = [packet, other(packet)]

        distributed.all_gather_object = gather
        torch.distributed = distributed
        return {"torch": torch, "torch.distributed": distributed}

    def select(self, other):
        with patch.dict("sys.modules", self.modules(other)):
            self.engine._select_distributed_plan(self.cached, "default", 1, self.control, None)

    def test_any_rank_cache_miss_or_different_certification_requires_joint_preflight(self):
        self.select(lambda packet: (1, *packet[1:]))
        self.assertEqual(self.cached.certified_version, 0)
        self.engine._certify_pipeline.assert_called_once()
        self.engine.version = 1
        self.select(lambda packet: (1, *packet[1:]))
        self.assertEqual(self.engine._certify_pipeline.call_count, 1)
        self.select(lambda packet: (1, *packet[1:4], None, None, *packet[6:]))
        self.assertEqual(self.cached.certified_version, 1)
        self.assertEqual(self.engine._certify_pipeline.call_count, 2)
        self.engine.version = 2
        self.select(lambda packet: (1, *packet[1:4], 0, None, *packet[6:]))
        self.assertEqual(self.cached.certified_version, 2)
        self.assertEqual(self.engine._certify_pipeline.call_count, 3)

    def test_selection_disagreement_and_remote_errors_stop_before_full_preflight(self):
        for index, value in ((1, 7), (2, "other"), (3, 2)):
            def other(packet, index=index, value=value):
                peer = [1, *packet[1:]]
                peer[index] = value
                return tuple(peer)

            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "different"):
                self.select(other)
        with self.assertRaisesRegex(RuntimeError, "rank 1.*compile failure"):
            self.select(lambda packet: (1, *packet[1:5], "ValueError: compile failure", *packet[6:]))
        self.engine._certify_pipeline.assert_not_called()


if __name__ == "__main__":
    unittest.main()
