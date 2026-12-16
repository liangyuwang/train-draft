"""Training policy and compile integration; no native NCCL behavior is inferred."""
from dataclasses import replace
import os
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.compiler import certify_distributed_graphs
from tierweave.core import CommunicationCall, GroupSpec, Lane, ParallelMesh, SchedulingPolicy, Task, TaskContext, TaskGraph
from tierweave.runtime import ExecutionResult
from tierweave.runtime.coalescing import CoalescingCapability
from tierweave.runtime.communication_policy import CommunicationCapability
from tierweave.training import CompiledStep, EngineConfig, Microbatch
from tierweave.training.engine.coalescing import agreed_batches, negotiate_batches

from test_training_plan_cache import TensorMetadata, metadata_engine


class CoalescingConfigurationTests(unittest.TestCase):
    def test_default_and_explicit_off_preserve_the_existing_graph(self):
        plans = []
        for config in (EngineConfig(), EngineConfig(coalescing_mode="off")):
            engine, _, _ = metadata_engine(config=config)
            plan = engine.compile_step((Microbatch(TensorMetadata()),), lambda *_: None,
                                       capture_external_stream=False)
            self.assertEqual(plan.coalescing_settings, ("off", 8, 1_048_576))
            self.assertEqual(plan.coalescing_candidates, ())
            self.assertEqual(plan.coalescing_batches, ())
            plans.append(plan)
        self.assertEqual(plans[0].graph.execution_signature(), plans[1].graph.execution_signature())
        self.assertEqual(plans[0].manifest, plans[1].manifest)

    def test_invalid_limits_and_modes_fail_before_engine_construction(self):
        cases = (
            {"coalescing_mode": "auto"}, {"coalescing_mode": True},
            {"coalescing_max_ops": 1}, {"coalescing_max_ops": True},
            {"coalescing_max_ops": 2.5}, {"coalescing_max_bytes": 0},
            {"coalescing_max_bytes": True}, {"coalescing_max_bytes": 1.5},
        )
        for values in cases:
            with self.subTest(values=values), self.assertRaises((TypeError, ValueError)):
                EngineConfig(**values)

    def test_enabled_metadata_compilation_does_not_probe_or_initialize_torch(self):
        engine, _, _ = metadata_engine(config=EngineConfig(
            coalescing_mode="safe", coalescing_max_ops=3, coalescing_max_bytes=512,
        ))
        engine.executor.backend.coalescing_capability = Mock(
            side_effect=AssertionError("Metadata compilation must not probe a runtime"))
        with patch.dict("sys.modules", {"torch": None, "torch.distributed": None}):
            plan = engine.compile_step((Microbatch(TensorMetadata()),), lambda *_: None,
                                       capture_external_stream=False)
        self.assertEqual(plan.coalescing_settings, ("safe", 3, 512))
        self.assertEqual(plan.coalescing_batches, ())
        engine.executor.backend.coalescing_capability.assert_not_called()

    def test_phase_configuration_is_kept_in_separate_cached_templates(self):
        engine, _, _ = metadata_engine()
        engine.register_phase("batched", config=replace(
            engine.config, coalescing_mode="ready", coalescing_max_ops=4,
        ))
        batch = (Microbatch(TensorMetadata()),)
        default = engine._cached_step(batch, lambda *_: None, 1.0, "default")
        selected = engine._cached_step(batch, lambda *_: None, 1.0, "batched")
        self.assertIsNot(default, selected)
        self.assertEqual(default.template.coalescing_settings[0], "off")
        self.assertEqual(selected.template.coalescing_settings, ("ready", 4, 1_048_576))
        self.assertIs(engine._cached_step(batch, lambda *_: None, 1.0, "batched"), selected)


class CoalescingAgreementTests(unittest.TestCase):
    def calls(self, group="world"):
        return tuple(CommunicationCall(index, group, "all_reduce_sum", (4,), "float32",
                                       communication_queue=group) for index in range(3))

    def test_only_identical_participant_proposals_are_selected(self):
        mesh = ParallelMesh(2, 1)
        manifest = self.calls()
        for peer, expected in (((), ()), (((1, 2),), ()), (((0, 1),), ((0, 1),))):
            with self.subTest(peer=peer):
                selected = agreed_batches(mesh, {0: manifest, 1: manifest},
                                          {0: ((0, 1),), 1: peer})
                self.assertEqual(selected, {0: expected, 1: expected})

    def test_wire_signature_disagreement_never_becomes_a_batch(self):
        mesh = ParallelMesh(2, 1)
        manifest = self.calls()
        peer = (replace(manifest[0], shape=(8,)), *manifest[1:])
        self.assertEqual(agreed_batches(mesh, {0: manifest, 1: peer},
                                       {0: ((0, 1),), 1: ((0, 1),)}), {0: (), 1: ()})

    def test_shared_ordinals_on_disjoint_optimizer_groups_keep_atomic_boundaries(self):
        mesh = ParallelMesh(4, 1, extra_groups=(GroupSpec("left", "custom", (0, 1)),
                                               GroupSpec("right", "custom", (2, 3))))
        manifests = {rank: self.calls("left" if rank < 2 else "right") for rank in range(4)}
        candidates = dict.fromkeys(range(4), ((0, 1),))
        self.assertEqual(agreed_batches(mesh, manifests, candidates), candidates)
        candidates[3] = ()
        self.assertEqual(agreed_batches(mesh, manifests, candidates), dict.fromkeys(range(4), ()))

    def test_missing_global_participant_rejects_agreement(self):
        with self.assertRaisesRegex(ValueError, "every global rank"):
            agreed_batches(ParallelMesh(2, 1), {0: self.calls()}, {0: ((0, 1),)})

    def test_local_planning_error_is_exchanged_before_collective_launch(self):
        graph = TaskGraph(scheduling=SchedulingPolicy())
        graph.add(Task("result", Lane.CPU, lambda _: None))
        plan = CompiledStep(graph, "result", (), coalescing_settings=("safe", 8, 1024))
        torch, dist = ModuleType("torch"), ModuleType("torch.distributed")
        torch.distributed = dist
        sent = []

        def gather(output, packet, *, group):
            sent.append(packet)
            output[:] = [packet, (1, (), (), None)]

        dist.all_gather_object = gather
        with patch.dict("sys.modules", {"torch": torch, "torch.distributed": dist}):
            with patch('tierweave.training.engine.coalescing.proposals', side_effect=ValueError("broken producer")):
                with self.assertRaisesRegex(RuntimeError, "rank 0.*broken producer"):
                    negotiate_batches(plan, ParallelMesh(2, 1), 0, object())
        self.assertEqual(len(sent), 1)
        self.assertIn("broken producer", sent[0][3])


class CoalescingEngineSelectionTests(unittest.TestCase):
    def setUp(self):
        self.engine, _, _ = metadata_engine(config=EngineConfig(coalescing_mode="safe"))
        self.cached = self.engine._cached_step((Microbatch(TensorMetadata()),), lambda *_: None, 1.0, "default")
        self.mesh = ParallelMesh(2, 1)
        self.original_calls = []
        graph = TaskGraph(scheduling=SchedulingPolicy(max_in_flight=64))
        graph.add(Task("producer", Lane.COMPUTE, lambda _: (3, 7)))
        self.manifest = tuple(CommunicationCall(index, "world", "all_reduce_sum", (1,), "float32",
                                                communication_queue="world") for index in range(2))
        for index, name in enumerate(("a", "b")):
            def single(ctx, index=index, name=name):
                self.original_calls.append(name)
                return ctx.get("producer")[index] * 2
            graph.add(Task(name, Lane.COMM, single, ("producer",),
                           communication_order=index, communication_queue="world"))
        graph.add(Task("result", Lane.CPU, lambda ctx: ctx.get("a") + ctx.get("b"), ("a", "b")))
        self.cached.template = CompiledStep(
            graph, "result", self.manifest,
            collective_inputs={"a": lambda ctx: ctx.get("producer")[0],
                               "b": lambda ctx: ctx.get("producer")[1]},
            coalescing_settings=("safe", 8, 1_048_576), coalescing_candidates=((0, 1),),
        )
        self.cached.signature = graph.execution_signature()
        self.original_graph = graph
        self.compatibility = ("torch-2.5.1", "nccl-group-v1")
        self.capability = CoalescingCapability(True, "available", ("local-rank-0-handle",), self.compatibility)
        self.communicator = SimpleNamespace(
            groups=SimpleNamespace(mesh=self.mesh),
            coalescing_capability=Mock(return_value=self.capability),
            configure_coalescing=Mock(),
            collective_batch=Mock(side_effect=lambda ctx, tensors, *, calls: tuple(value * 2 for value in tensors)),
        )
        self.engine.communicator = self.communicator
        self.engine._mesh = self.mesh
        self.backend = self.engine.executor.backend
        self.backend.communication_capability = Mock(return_value=CommunicationCapability(True, "available"))
        self.backend.configure_communication = Mock()
        self.backend.validate_graph = Mock()
        self.backend.acquire_execution = Mock()
        self.backend.release_execution = Mock()
        self.certified = []

        def certify(plan, control, *, error=None):
            if error is not None:
                raise RuntimeError("Collective setup failure") from error
            self.engine._validate_backend(plan.graph)
            snapshot = certify_distributed_graphs(self.mesh, {0: plan.graph, 1: plan.graph},
                                                 {0: plan.manifest, 1: plan.manifest})[0]
            plan.graph.fused_certificate = snapshot.fused_certificate
            self.certified.append(plan)

        self.engine._certify_pipeline = Mock(side_effect=certify)
        self.control = object()
        self.exchanges = []

    def modules(self, *, supported=True, compatibility=None, settings=None,
                peer_generation="same", peer_resolved=None, peer_candidates=None):
        torch, dist = ModuleType("torch"), ModuleType("torch.distributed")
        torch.distributed = dist
        dist.get_backend = lambda _: "gloo"
        dist.get_world_size = lambda _: 2

        def gather(output, packet, *, group):
            self.exchanges.append(packet)
            peer = list(packet)
            peer[0] = 1
            if len(packet) == 13:
                peer[9] = (supported, "available" if supported else "NCCL unavailable",
                           self.compatibility if compatibility is None else compatibility)
                if settings is not None:
                    peer[8] = settings
                if peer_generation != "same":
                    peer[4] = peer_generation
                if peer_resolved is not None:
                    peer[10] = peer_resolved
            elif len(packet) == 4:
                if peer_candidates is not None:
                    peer[1] = peer_candidates
            else:
                raise AssertionError(f"Unexpected control packet: {packet!r}")
            output[:] = [packet, tuple(peer)]

        dist.all_gather_object = gather
        return {"torch": torch, "torch.distributed": dist}

    def select(self, **kwargs):
        with patch.dict("sys.modules", self.modules(**kwargs)):
            self.engine._select_distributed_plan(self.cached, "default", 1, self.control, None)

    def test_agreed_proposals_are_applied_before_real_joint_certification(self):
        self.select()
        plan = self.cached.template
        self.assertEqual(plan.coalescing_batches, ((0, 1),))
        self.assertEqual(plan.manifest[0].operation, "coalesced")
        self.assertEqual(plan.graph.tasks["result"].dependencies, ("a/coalesced",))
        self.assertEqual(plan.graph.fused_certificate, plan.graph.execution_signature())
        self.assertIs(self.certified[0], plan)
        self.assertEqual(self.engine.coalescing_policy["batches"], 1)
        self.communicator.configure_coalescing.assert_called_once_with(self.engine.store.device, enabled=True)
        # Local handle identities are never required to agree across ranks.
        self.assertEqual(self.exchanges[0][9][2], self.compatibility)
        self.assertNotIn("local-rank-0-handle", self.exchanges[0][9])

    def test_unsupported_peer_keeps_original_tasks_without_bulk_negotiation(self):
        self.select(supported=False)
        self.assertIs(self.cached.template.graph, self.original_graph)
        self.assertEqual(self.cached.template.coalescing_batches, ())
        self.assertEqual(self.engine.coalescing_policy["selected"], "off")
        self.assertIn("rank 1", self.engine.coalescing_policy["reasons"][0])
        self.assertEqual([len(packet) for packet in self.exchanges], [13])
        self.communicator.configure_coalescing.assert_not_called()

    def test_off_never_probes_or_configures_collective_batching(self):
        self.cached.template = replace(self.cached.template, coalescing_settings=("off", 8, 1_048_576),
                                       coalescing_candidates=())
        self.communicator.coalescing_capability.side_effect = AssertionError("Off must not probe")
        self.select(supported=False)
        self.assertIs(self.cached.template.graph, self.original_graph)
        self.assertEqual(self.engine.coalescing_policy["selected"], "off")
        self.assertEqual(len(self.exchanges), 1)
        self.communicator.coalescing_capability.assert_not_called()
        self.communicator.configure_coalescing.assert_not_called()

    def test_cpu_and_unbatched_serial_admission_skip_native_reading_scope(self):
        self.backend.communication_capability.return_value = CommunicationCapability(False, "serial")
        with patch("tierweave.training.engine.communication.communication_validation",
                   side_effect=AssertionError("Unexpected native validation scope")):
            self.engine.store.device = "cpu"
            self.select(supported=False)
            self.select(supported=False)
            self.cached.template = replace(self.cached.template, coalescing_settings=("off", 8, 1_048_576))
            self.engine.store.device = "cuda:0"
            self.select(supported=False)

    def test_different_backend_protocol_falls_back_collectively(self):
        self.select(compatibility=("different-private-api",))
        self.assertIs(self.cached.template.graph, self.original_graph)
        self.assertEqual(self.engine.coalescing_policy["selected"], "off")
        self.assertIn("different", self.engine.coalescing_policy["reasons"][0])
        self.communicator.configure_coalescing.assert_not_called()

    def test_setting_mismatch_fails_before_binding_or_certification(self):
        with self.assertRaisesRegex(ValueError, "coalescing settings"):
            self.select(settings=("ready", 8, 1_048_576))
        self.communicator.configure_coalescing.assert_not_called()
        self.backend.configure_communication.assert_not_called()
        self.engine._certify_pipeline.assert_not_called()

    def test_initial_capability_probe_error_is_collectively_reported(self):
        self.communicator.coalescing_capability.side_effect = ValueError("probe could not inspect NCCL")
        with self.assertRaisesRegex(RuntimeError, "rank 0.*probe could not inspect NCCL"):
            self.select()
        self.assertEqual(len(self.exchanges), 1)
        self.assertIn("probe could not inspect NCCL", self.exchanges[0][5])
        self.communicator.configure_coalescing.assert_not_called()
        self.engine._certify_pipeline.assert_not_called()

    def test_cache_hit_has_only_small_consensus_and_preserves_rewrite(self):
        self.select()
        plan = self.cached.template
        signature = self.cached.signature
        self.engine.version += 1
        self.select()
        self.assertIs(self.cached.template, plan)
        self.assertEqual(self.cached.signature, signature)
        self.assertEqual([len(packet) for packet in self.exchanges], [13, 4, 13])
        self.assertEqual(len(self.certified), 1)
        self.assertEqual(self.communicator.configure_coalescing.call_count, 1)

    def test_native_checks_share_readings_only_until_the_control_exchange(self):
        from test_collective_batch_runtime import CollectiveBatchRuntimeTests, _Handle
        from test_fused_runtime import backend_fixture
        from tierweave.runtime import Communicator, ProcessGroups, prepare_nccl_environment

        native = CollectiveBatchRuntimeTests()
        native.setUp()
        self.addCleanup(native.doCleanups)
        backend, _, _ = backend_fixture()
        self.addCleanup(backend.close)
        self.engine.executor.backend = backend
        self.engine.store.device = backend.device = native.torch.device("cuda:0")
        available = native.torch.cuda.is_available = Mock(return_value=True)
        version = native.torch.cuda.nccl.version = Mock(return_value=(2, 26, 0))
        dist = native.dist
        dist.group = SimpleNamespace(WORLD=_Handle())
        dist.new_group = lambda **kwargs: _Handle()
        dist.get_rank = lambda *args: 0
        dist.get_world_size = lambda *args: 2
        dist.get_backend = lambda group: "gloo" if group is self.control else "nccl"
        dist.all_gather_object = lambda output, packet, **kw: output.__setitem__(slice(None), [packet, packet])

        def select():
            self.engine._select_distributed_plan(self.cached, "default", 1, self.control, None)

        with patch.dict(os.environ, {"NCCL_LAUNCH_ORDER_IMPLICIT": "1"}), \
                patch("tierweave.runtime.communication_policy._prepared", None):
            dist.is_initialized = lambda: False
            prepare_nccl_environment()
            dist.is_initialized = lambda: True
            self.engine.communicator = Communicator(ProcessGroups.create(self.mesh, warmup=False))
            self.compatibility = ("nccl-collective-batch-v1", "2.5.1", version.return_value)
            dist.all_gather_object = self.modules()["torch.distributed"].all_gather_object
            select()
            graph = self.cached.template.graph
            self.assertTrue(graph.communication_concurrency and graph.execution_features()[1])
            for _ in range(2):
                available.reset_mock()
                version.reset_mock()
                select()
                self.assertEqual((available.call_count, version.call_count), (1, 1))
                backend.validate_graph(graph)
                self.assertEqual((available.call_count, version.call_count), (2, 2))

            # The same providers can report different values after agreement.
            available.return_value = False
            with self.assertRaisesRegex(ValueError, "Coalesced communication is unsupported"):
                backend.validate_graph(graph)
            available.return_value = True
            version.return_value = (2, 27, 0)
            with self.assertRaisesRegex(ValueError, "Communication capability changed"):
                backend.validate_graph(graph)
            with self.assertRaisesRegex(RuntimeError, "capability changed"):
                select()
            version.return_value = (2, 26, 0)
            select()

    def test_capability_drift_on_cache_hit_fails_before_execution(self):
        self.select()
        self.communicator.coalescing_capability.return_value = replace(
            self.capability, signature=("replaced-handle",))
        with self.assertRaisesRegex(RuntimeError, "rank 0.*capability changed"):
            self.select()
        self.assertEqual(len(self.certified), 1)

    def test_configuration_failure_is_exchanged_and_never_certifies(self):
        self.communicator.configure_coalescing.side_effect = ValueError("native hook rejected setup")
        with self.assertRaisesRegex(RuntimeError, "Collective setup failure"):
            self.select()
        self.assertEqual([len(packet) for packet in self.exchanges], [13, 4])
        self.assertIn("native hook rejected setup", self.exchanges[-1][3])
        self.assertFalse(self.certified)
        self.assertIsNone(self.cached.certified_version)

    def test_peer_cache_miss_reintersects_original_operations(self):
        self.select()
        self.engine.version += 1
        self.select(peer_generation=None, peer_resolved=False, peer_candidates=())
        self.assertEqual([len(packet) for packet in self.exchanges], [13, 4, 13, 4])
        self.assertEqual(self.exchanges[-1][1], ((0, 1),))
        self.assertEqual(self.exchanges[-1][2], self.manifest)
        self.assertEqual(self.cached.template.coalescing_batches, ())
        self.assertEqual(self.cached.template.manifest, self.manifest)
        self.assertEqual(self.cached.certified_version, 1)
        self.assertEqual(len(self.certified), 2)

    def test_train_step_runs_the_selected_typed_batch_and_projects_results(self):
        self.engine._cached_step = Mock(return_value=self.cached)

        def execute(graph, *, outputs):
            self.assertEqual(graph.fused_certificate, graph.execution_signature())
            values = {}
            for name in graph.topological_order():
                task = graph.tasks[name]
                context = TaskContext(name, {key: values[key] for key in task.dependencies}, self.backend,
                                      lane=task.lane, communication_order=task.communication_order,
                                      communication_queue=task.communication_queue)
                values[name] = task.action(context)
            return ExecutionResult({key: values[key] for key in outputs}, (), 0.0)

        self.engine.executor.run.side_effect = execute
        with patch.dict("sys.modules", self.modules()):
            result = self.engine.train_step((Microbatch(TensorMetadata()),), lambda *_: None,
                                            control_group=self.control)
        self.assertEqual(result.local_loss, 20)
        self.assertEqual(result.version, 1)
        self.assertEqual(self.original_calls, [])
        self.communicator.collective_batch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
