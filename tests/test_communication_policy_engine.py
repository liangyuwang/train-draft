"""World-consistent auto policy is fixed before certification and execution."""
from dataclasses import replace
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.core import CommunicationCall, Lane, ParallelMesh, Task
from tierweave.runtime import Communicator, ProcessGroups
from tierweave.runtime.communication_policy import CommunicationCapability
from tierweave.training import Microbatch, TrainingEngine

from test_training_plan_cache import TensorMetadata, metadata_engine


class CommunicationPolicyEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine, _, _ = metadata_engine()
        self.cached = self.engine._cached_step((Microbatch(TensorMetadata()),), lambda *_: None, 1.0, "default")
        graph = self.cached.template.graph
        graph.add(Task("reduce.a", Lane.COMM, lambda ctx: None, communication_order=100,
                       communication_queue="group.a"))
        graph.add(Task("reduce.b", Lane.COMM, lambda ctx: None, communication_order=101,
                       communication_queue="group.b"))
        self.cached.signature = graph.execution_signature()
        groups = SimpleNamespace(mesh=SimpleNamespace(world_size=2))
        self.engine.communicator = SimpleNamespace(groups=groups)
        self.engine._mesh = groups.mesh
        self.backend = self.engine.executor.backend
        self.backend.communication_capability = Mock(return_value=CommunicationCapability(True, "supported"))
        self.backend.configure_communication = Mock()
        self.backend.validate_graph = Mock()
        self.backend.acquire_execution = Mock()
        self.backend.release_execution = Mock()
        self.certified_modes = []

        def certify(plan, control, *, error=None):
            if error is not None:
                raise RuntimeError("Collective setup failure") from error
            self.engine._validate_backend(plan.graph)
            self.certified_modes.append(plan.graph.communication_concurrency)

        self.engine._certify_pipeline = Mock(side_effect=certify)
        self.control = object()

    def modules(self, *, supported=True, mode="same", peer_error=None, peer_generation="same"):
        torch = ModuleType("torch")
        distributed = ModuleType("torch.distributed")
        distributed.get_backend = lambda group: "gloo"
        distributed.get_world_size = lambda group: 2

        def gather(output, packet, *, group):
            peer = list(packet)
            peer[0] = 1
            peer[6] = (supported, "supported" if supported else "unverified external NCCL initialization")
            if mode != "same":
                peer[7] = mode
            if peer_error is not None:
                peer[5] = peer_error
            if peer_generation != "same":
                peer[4] = peer_generation
            output[:] = [packet, tuple(peer)]

        distributed.all_gather_object = gather
        torch.distributed = distributed
        return {"torch": torch, "torch.distributed": distributed}

    def select(self, **kwargs):
        with patch.dict("sys.modules", self.modules(**kwargs)):
            self.engine._select_distributed_plan(self.cached, "default", 1, self.control, None)

    def test_all_capable_ranks_keep_independent_queues_before_certification(self):
        self.select()
        self.assertEqual(self.certified_modes, [True])
        self.backend.configure_communication.assert_called_once_with(
            self.engine.communicator.groups, concurrent=True)
        self.assertEqual(self.engine.communication_policy["selected"], "concurrent")
        self.assertNotIn("reduce.a", self.cached.template.graph.effective_dependencies()["reduce.b"])
        self.assertEqual(self.cached.template.graph.launch_dependencies()["reduce.b"], ("reduce.a",))

    def test_shard_routes_are_checked_on_cache_hits_before_launch(self):
        gather = CommunicationCall(100, "group.a", "all_gather_into_tensor", (3,), "float32",
                                   output_shape=(6,), rank_order=(0, 1), communication_queue="group.a")
        ordinary = CommunicationCall(101, "group.b", "all_reduce_sum", (1,), "float32",
                                     communication_queue="group.b")
        self.cached.template = replace(self.cached.template, manifest=(gather, ordinary))
        validate = self.engine.communicator.validate_shard_collectives = Mock()
        self.select()
        validate.assert_called_once_with((gather,), execution_device=self.engine.store.device)
        self.engine.version += 1
        validate.side_effect = ValueError("missing shard route")
        with self.assertRaisesRegex(RuntimeError, "missing shard route"):
            self.select()
        self.engine._certify_pipeline.assert_called_once()

    def test_one_unsupported_rank_installs_serial_dependencies_before_certification(self):
        previous_signature = self.cached.signature
        self.select(supported=False)
        graph = self.cached.template.graph
        self.assertEqual(self.certified_modes, [False])
        self.assertFalse(graph.communication_concurrency)
        self.assertIn("reduce.a", graph.effective_dependencies()["reduce.b"])
        self.assertNotEqual(self.cached.signature, previous_signature)
        self.backend.configure_communication.assert_called_once_with(
            self.engine.communicator.groups, concurrent=False)
        self.assertEqual(self.engine.communication_policy["selected"], "serial")
        self.assertIn("rank 1", self.engine.communication_policy["reasons"][0])

    def test_cache_hits_keep_policy_and_new_templates_inherit_it(self):
        self.select(supported=False)
        signature = self.cached.signature
        self.engine.version = 1
        self.select(supported=False)
        self.assertEqual(self.certified_modes, [False])
        self.assertEqual(self.cached.signature, signature)
        self.backend.configure_communication.assert_called_once()
        # Compile another local metadata graph under the resolved policy; the
        # synthetic mesh above intentionally has no model/group registry.
        self.engine.communicator = None
        self.engine._mesh = None
        self.engine._setup_signature = self.engine._current_setup_signature()
        new = self.engine._cached_step((Microbatch(TensorMetadata((3, 2))),), lambda *_: None, 1.0, "default")
        self.assertFalse(new.template.graph.communication_concurrency)

    def test_capability_change_on_cache_hit_fails_before_reconfiguration(self):
        self.select()
        self.backend.communication_capability.return_value = CommunicationCapability(False, "changed")
        with self.assertRaisesRegex(RuntimeError, "capability changed"):
            self.select()
        self.backend.configure_communication.assert_called_once()
        self.assertEqual(self.certified_modes, [True])

    def test_rank_policy_mismatch_fails_before_backend_binding(self):
        with self.assertRaisesRegex(ValueError, "policy initialization"):
            self.select(mode=False)
        self.backend.configure_communication.assert_not_called()
        self.engine._certify_pipeline.assert_not_called()

    def test_capability_probe_error_is_in_collective_setup_packet(self):
        self.backend.communication_capability.side_effect = ValueError("probe failed")
        with self.assertRaisesRegex(RuntimeError, "rank 0.*probe failed"):
            self.select()
        self.backend.configure_communication.assert_not_called()

    def test_backend_binding_error_uses_full_collective_preflight(self):
        self.backend.configure_communication.side_effect = ValueError("binding failed")
        with self.assertRaisesRegex(RuntimeError, "Collective setup failure"):
            self.select()
        self.assertIsInstance(self.engine._certify_pipeline.call_args.kwargs["error"], ValueError)
        self.assertIsNone(self.cached.certified_version)

    def test_runtime_executes_the_resolved_bound_graph_and_reuses_it(self):
        # The mock executor intentionally does not run tensor actions. This
        # exercises real train_step ordering, binding and cache selection.
        self.engine._setup_signature = self.engine._current_setup_signature()
        self.engine._cached_step = Mock(return_value=self.cached)
        observed = []
        original = self.engine.executor.run.side_effect

        def run(graph, *, outputs):
            observed.append((graph.communication_concurrency, graph.fused_certificate))
            self.assertEqual(self.certified_modes, [False])
            self.assertIn("reduce.a", graph.effective_dependencies()["reduce.b"])
            return original(graph, outputs=outputs)

        self.engine.executor.run.side_effect = run
        with patch.dict("sys.modules", self.modules(supported=False)):
            for _ in range(2):
                self.engine.train_step((Microbatch(TensorMetadata()),), lambda *_: None,
                                       control_group=self.control)
        self.assertEqual([mode for mode, certificate in observed], [False, False])
        self.assertEqual(self.engine.version, 2)
        self.backend.configure_communication.assert_called_once()


class CommunicationSchedulingTests(unittest.TestCase):
    def test_default_distributed_policy_certifies_actual_executor_limits(self):
        local, store, calls = metadata_engine()
        executor = local.executor
        executor.capacities = {"link": 2}
        executor.max_in_flight = 17
        mesh = ParallelMesh(2, 1)
        groups = ProcessGroups(mesh, 0, {group.name: None for group in mesh.groups()}, "gloo")
        engine = TrainingEngine(store, calls, executor, communicator=Communicator(groups),
            parameter_order=("weight",), parameter_groups={"weight": "dense_dp/0"})
        plan = engine.compile_step((Microbatch(TensorMetadata()),), lambda *_: None)
        self.assertEqual(dict(plan.graph.scheduling.capacities), {"link": 2})
        self.assertEqual(plan.graph.scheduling.max_in_flight, 17)
        # The certificate must not track later mutations of runtime limits.
        plan.graph.communication_concurrency = False
        engine._validate_backend(plan.graph)
        executor.max_in_flight = 18
        with self.assertRaisesRegex(ValueError, "Executor limits differ"):
            engine._validate_backend(plan.graph)
        executor.max_in_flight = 17
        executor.capacities["link"] = 3
        self.assertEqual(dict(plan.graph.scheduling.capacities), {"link": 2})
        with self.assertRaisesRegex(ValueError, "Executor limits differ"):
            engine._validate_backend(plan.graph)


if __name__ == "__main__":
    unittest.main()
