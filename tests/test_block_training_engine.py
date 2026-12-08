"""Integrated contract orchestration definitions; not executed during development."""
from dataclasses import replace
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.training.adapters.contracts import BlockCommunication, Invocation
from tierweave.core import FusedOpContract, GroupSpec, ParallelMesh, SchedulingPolicy, TaskContext
from tierweave.training.state.ownership import ParameterPlacement
from tierweave.compiler import describe_rank_graph
from tierweave.runtime import Communicator, ExecutionResult, ProcessGroups, Residency
from tierweave.training import EngineConfig, Microbatch, ParameterSpec, PipelineConfig, TrainingEngine


class TensorMetadata:
    shape = (2, 2)

    def numel(self):
        return 4

    def element_size(self):
        return 4


class AdapterMetadata:
    parameter_keys = ("weight",)

    def __init__(self, policy):
        self.activation_policy = policy
        self.contexts = []

    def forward(self, value, lease, version, *, context):
        self.contexts.append(context)
        return SimpleNamespace(output=value)

    def backward(self, record, gradient, lease, store, *, context):
        self.contexts.append(context)
        return gradient


def engine_metadata(policy="recompute", *, rank=0):
    mesh = ParallelMesh(2, 1, extra_groups=(GroupSpec("module", "custom", (0, 1)),))
    group_handles = {group.name: None for group in mesh.groups()}
    communicator = Communicator(ProcessGroups(mesh, rank, group_handles, "gloo"))
    # These fixtures execute graph admission with metadata-only tensors and a
    # fake executor; native process-group preparation belongs to runtime tests.
    communicator.prepare_communication = Mock(return_value=())
    store = SimpleNamespace(rank=rank, device=SimpleNamespace(type="cpu"),
        pool=SimpleNamespace(capacity_bytes=1 << 20), entries={"weight": SimpleNamespace(
            spec=ParameterSpec("weight", dtype="float32", residency=Residency.STREAMED),
            backing=TensorMetadata(), gradient=TensorMetadata(),
            optimizer_state={"momentum": TensorMetadata()} if rank == 0 else {}, version=0,
        )})
    communication = BlockCommunication(
        FusedOpContract("module.forward.v1", "module", "shape=2x2"),
        FusedOpContract("module.backward.v1", "module", "shape=2x2"),
        forward_resources={"nic": 1}, backward_resources={"nic": 1},
    )
    invocation = Invocation("module", AdapterMetadata(policy), communication=communication)
    backend = SimpleNamespace(validate_graph=Mock(), acquire_execution=Mock(), release_execution=Mock())
    executor = SimpleNamespace(backend=backend, capacities={"nic": 1}, max_in_flight=64,
                              run=Mock(return_value=ExecutionResult({"step0/result": 1.0}, (), 0.0)))
    kwargs = dict(config=EngineConfig(prefetch_depth=1), communicator=communicator,
        pipeline=PipelineConfig((), (ParameterPlacement("weight", 0, "dense_dp/0", 0, (2, 2), "float32"),)),
        block_plans={rank: (invocation.plan,) for rank in range(2)}, scheduling=SchedulingPolicy({"nic": 1}))
    return store, invocation, executor, kwargs


def compile_metadata(engine):
    return engine.compile_step((Microbatch(object(), object()),), lambda *_: None,
                               capture_external_stream=False)


def control_modules(gather):
    torch = ModuleType("torch")
    distributed = ModuleType("torch.distributed")
    distributed.get_backend = lambda _: "gloo"
    distributed.get_world_size = lambda _: 2
    distributed.all_gather_object = gather
    torch.distributed = distributed
    return {"torch": torch, "torch.distributed": distributed}


class BlockTrainingEngineTests(unittest.TestCase):
    def test_declared_actions_receive_their_bound_runtime_context(self):
        for policy in ("recompute", "retain"):
            store, invocation, executor, kwargs = engine_metadata(policy)
            invocation = replace(invocation, backward_seconds=0.125)
            engine = TrainingEngine(store, (invocation,), executor, **kwargs)
            plan = compile_metadata(engine)
            for phase, name in (("forward", "step0/mb0/f0"),
                                ("backward", "pipeline.stage0.mb0.backward")):
                task = plan.graph.tasks[name]
                context = TaskContext(task.id, {key: object() for key in task.dependencies}, None,
                    lane=task.lane, communication_order=task.communication_order, fused=task.fused)
                task.action(context)
                self.assertIs(invocation.block.contexts[-1], context)
                self.assertEqual(task.resources, {"nic": 1})
                self.assertEqual(task.fused, invocation.plan.contract(phase))
                self.assertIsNotNone(task.communication_order)
            self.assertNotIn("step0/mb0/b0", plan.graph.tasks)
            self.assertEqual(plan.graph.tasks["pipeline.stage0.mb0.backward"].estimated_seconds, 0.125)
            self.assertIsNone(plan.graph.fused_certificate)
            if policy == "retain":
                self.assertNotIn("step0/mb0/b0/load", plan.graph.tasks)
                self.assertNotIn("step0/mb0/b0/record_release", plan.graph.tasks)
                self.assertEqual(set(plan.graph.tasks["step0/mb0/b0/release"].dependencies),
                                 {"step0/mb0/f0", "pipeline.stage0.mb0.backward", "step0/mb0/f0/load"})

    def test_setup_rejects_missing_registry_policy_and_context_support(self):
        store, invocation, executor, kwargs = engine_metadata()
        for field in ("block_plans", "scheduling"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                TrainingEngine(store, (invocation,), executor, **{**kwargs, field: None})
        incompatible = SimpleNamespace(parameter_keys=("weight",), activation_policy="recompute",
                                       forward=lambda value, lease, version: None,
                                       backward=lambda record, gradient, lease, sink: None)
        with self.assertRaisesRegex(TypeError, "must accept context"):
            TrainingEngine(store, (replace(invocation, block=incompatible),), executor, **kwargs)

    def test_certification_is_reused_only_for_matching_graphs_and_renews_the_step_marker(self):
        store, invocation, executor, kwargs = engine_metadata()
        engine = TrainingEngine(store, (invocation,), executor, **kwargs)
        engine._certify_pipeline = Mock()

        def run(graph, *, outputs):
            self.assertEqual(graph.fused_certificate, graph.execution_signature())
            return ExecutionResult({outputs[0]: 1.0}, (), 0.0)

        executor.run.side_effect = run
        selections = []

        def gather(output, packet, *, group):
            selections.append(packet)
            output[:] = [packet, (1, *packet[1:])]

        with patch.dict("sys.modules", control_modules(gather)):
            for step in range(2):
                result = engine.train_step((Microbatch(object(), object()),), lambda *_: None,
                                           control_group=object() if step == 0 else None)
                self.assertEqual(result.version, step + 1)
            self.assertEqual(engine._certify_pipeline.call_count, 1)
            self.assertEqual([packet[4] for packet in selections], [None, 0])
            engine.scheduling = SchedulingPolicy({"nic": 2})
            with self.assertRaisesRegex(RuntimeError, "changed"):
                engine.train_step((Microbatch(object(), object()),), lambda *_: None)
        self.assertEqual(executor.run.call_count, 2)
        engine.communicator.prepare_communication.assert_called()

    def test_adding_a_contract_after_setup_cannot_bypass_binding_and_certification(self):
        store, invocation, executor, kwargs = engine_metadata()
        pure = replace(invocation, communication=None)
        engine = TrainingEngine(store, (pure,), executor,
                                **{**kwargs, "block_plans": None, "scheduling": None})
        engine.invocations = (invocation,)
        with self.assertRaisesRegex(ValueError, "changed"):
            compile_metadata(engine)
        with self.assertRaises(AttributeError):
            engine.block_plans = kwargs["block_plans"]

    def test_local_backend_or_admission_failure_is_exchanged_before_execution(self):
        for failure in ("protocol", "capacity", "ownership"):
            store, invocation, executor, kwargs = engine_metadata()
            engine = TrainingEngine(store, (invocation,), executor, **kwargs)
            plan = compile_metadata(engine)
            if failure == "protocol":
                executor.backend.validate_graph.side_effect = ValueError("missing module backend")
            elif failure == "capacity":
                executor.capacities = {"nic": 2}
            else:
                executor.backend.acquire_execution = None
            packets = []

            def gather(output, packet, *, group):
                packets.append(packet)
                output[:] = [packet, (1, 0, None, None, None, None)]

            with patch.dict("sys.modules", control_modules(gather)):
                with self.assertRaisesRegex(RuntimeError, "rank 0"):
                    engine._certify_pipeline(plan, object())
            self.assertIsNotNone(packets[0][5])
            executor.run.assert_not_called()

    def test_matching_rank_graphs_certify_before_the_executor_receives_a_marker(self):
        engines, plans = {}, {}
        for rank in range(2):
            store, invocation, executor, kwargs = engine_metadata(rank=rank)
            engines[rank] = TrainingEngine(store, (invocation,), executor, **kwargs)
            plans[rank] = engines[rank]._cached_step(
                (Microbatch(object(), object()),), lambda *_: None, 1.0, "default").template
        packets = []
        for rank, plan in plans.items():
            graph = plan.graph.copy()
            # These fake backends cannot establish queue capability. The
            # agreed serial mode must be installed before full certification.
            graph.communication_concurrency = False
            packets.append((rank, 0, plan.certificate, plan.manifest, describe_rank_graph(graph), None))

        def gather(output, packet, *, group):
            if isinstance(packet[2], str):
                output[:] = [packet, (1 - packet[0], *packet[1:])]
            else:
                self.assertEqual(packet, packets[packet[0]])
                output[:] = packets

        for rank, engine in engines.items():
            def run(graph, *, outputs):
                self.assertFalse(graph.communication_concurrency)
                self.assertTrue(engine.executor.backend.validate_graph.called)
                self.assertEqual(graph.fused_certificate, graph.execution_signature())
                return ExecutionResult({outputs[0]: 1.0}, (), 0.0)

            engine.executor.run.side_effect = run
            with patch.dict("sys.modules", control_modules(gather)):
                engine.train_step((Microbatch(object(), object()),), lambda *_: None, control_group=object())
            # First-step admission validates the resolved graph during full
            # certification, before the executor receives its marker.
            self.assertEqual(engine.executor.backend.validate_graph.call_count, 1)
            engine.executor.run.assert_called_once()
            engine.communicator.prepare_communication.assert_called_once()

    def test_remote_setup_failure_prevents_a_locally_supported_plan(self):
        store, invocation, executor, kwargs = engine_metadata()
        engine = TrainingEngine(store, (invocation,), executor, **kwargs)

        def gather(output, packet, *, group):
            self.assertIsNone(packet[5])
            output[:] = [packet, (1, 0, None, None, None, "ValueError: remote compile failure")]

        with patch.dict("sys.modules", control_modules(gather)):
            with self.assertRaisesRegex(RuntimeError, "rank 1.*remote compile failure"):
                engine._certify_pipeline(compile_metadata(engine), object())
        executor.run.assert_not_called()

    def test_initial_compile_failure_enters_the_same_collective_error_exchange(self):
        store, invocation, executor, kwargs = engine_metadata()
        engine = TrainingEngine(store, (invocation,), executor, **kwargs)
        failure = ValueError("local compile failure")
        engine._cached_step = Mock(side_effect=failure)
        engine._select_distributed_plan = Mock(side_effect=RuntimeError("collective setup failure"))
        control = object()
        with self.assertRaisesRegex(RuntimeError, "collective setup failure"):
            engine.train_step((), None, control_group=control)
        engine._select_distributed_plan.assert_called_once_with(
            None, "default", 0, control, failure,
            behavior_signature=(engine.behavior.signature,
                                engine.behavior.resolve(step_index=0, phase="default").signature),
        )
        executor.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
