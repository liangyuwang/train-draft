"""Activation-policy graph definitions for later validation; never run here."""
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.compiler import describe_rank_graph, validate_joint_graphs
from tierweave.training.adapters.contracts import Invocation
from tierweave.training.state.ownership import ParameterPlacement
from tierweave.core import ParallelMesh, TensorSpec
from tierweave.runtime import Communicator, ExecutionResult, ProcessGroups, Residency
from tierweave.training import EngineConfig, Microbatch, ParameterSpec, PipelineConfig, TrainingEngine


class TensorMetadata:
    shape = (2, 2)

    def numel(self):
        return 4

    def element_size(self):
        return 4


def ancestors(graph, task_id):
    dependencies = graph.effective_dependencies()
    result, pending = set(), list(dependencies[task_id])
    while pending:
        task = pending.pop()
        if task not in result:
            result.add(task)
            pending.extend(dependencies[task])
    return result


def build_engine(*, mesh=None, rank=0, policies=("retain", "recompute", "recompute"),
                 residency=Residency.STREAMED, config=None, activation_bytes=32):
    stage = 0 if mesh is None else mesh.coordinates(rank)[1]
    owner = 0 if mesh is None else mesh.rank(0, stage, 0)
    keys = (f"stage{stage}.a", f"stage{stage}.b")
    store = SimpleNamespace(
        rank=rank, device=SimpleNamespace(type="cpu"), pool=SimpleNamespace(capacity_bytes=1 << 20),
        entries={key: SimpleNamespace(
            spec=ParameterSpec(key, owner_rank=owner, dtype="float32", residency=residency),
            backing=TensorMetadata(), gradient=TensorMetadata(),
            optimizer_state={"momentum": TensorMetadata()} if rank == owner else {}, version=0,
        ) for key in keys},
    )
    calls = tuple(Invocation(f"block{index}", SimpleNamespace(parameter_keys=(key,), activation_policy=policy),
                             activation_bytes=activation_bytes)
                  for index, (key, policy) in enumerate(zip((keys[0], keys[1], keys[0]), policies)))
    kwargs = {}
    if mesh is not None:
        groups = ProcessGroups(mesh, rank, {group.name: None for group in mesh.groups()}, "gloo")
        registry = tuple(ParameterPlacement(f"stage{member_stage}.{name}", member_stage,
                         f"dense_dp/{member_stage}", mesh.rank(0, member_stage, 0), (2, 2), "float32")
                         for member_stage in range(mesh.pp_degree) for name in ("a", "b"))
        kwargs = {
            "communicator": Communicator(groups),
            "pipeline": PipelineConfig(tuple(TensorSpec((2, 2), "float32")
                                              for _ in range(mesh.pp_degree - 1)), registry),
        }
    return TrainingEngine(store, calls, None, config=config or EngineConfig(prefetch_depth=1), **kwargs)


def compile_engine(engine, microbatches=3):
    stage = 0 if engine.pipeline is None else engine.communicator.groups.mesh.coordinates(engine.store.rank)[1]
    stages = 1 if engine.pipeline is None else engine.communicator.groups.mesh.pp_degree
    batches = tuple(Microbatch(object() if stage == 0 else None, object()) for _ in range(microbatches))
    return engine.compile_step(batches, (lambda *_: None) if stage == stages - 1 else None,
                               capture_external_stream=False)


class ActivationScheduleTests(unittest.TestCase):
    def test_retain_forward_retires_prefetch_without_releasing_its_weight_reader(self):
        for residency in Residency:
            with self.subTest(residency=residency):
                engine = build_engine(residency=residency)
                plan = compile_engine(engine)
                graph = plan.graph
                graph.validate()
                self.assertIn("step0/mb0/f0/input_release", graph.tasks["step0/mb0/f1/stage"].dependencies)
                self.assertNotIn("step0/mb0/backward", ancestors(graph, "step0/mb0/f1/stage"))
                self.assertNotIn("step0/mb0/f0/release", graph.tasks)
                for suffix in ("stage", "load"):
                    self.assertNotIn(f"step0/mb0/b0/{suffix}", graph.tasks)
                self.assertIn("step0/mb0/f0/load", graph.tasks["step0/mb0/backward"].dependencies)
                self.assertNotIn("step0/mb0/b0/record_release", graph.tasks)
                self.assertEqual(set(graph.tasks["step0/mb0/b0/release"].dependencies),
                                 {"step0/mb0/f0", "step0/mb0/backward", "step0/mb0/f0/load"})
                self.assertIn("step0/mb0/b0/release", ancestors(graph, "step0/optimizer/stage0.a/apply"))
                # Actual CPU retirement, rather than queued backward, bounds
                # saved state to one local microbatch.
                self.assertIn("step0/mb0/retired", ancestors(graph, "step0/mb1/f0"))

    def test_shared_cached_weight_loads_once_and_releases_after_every_policy_reader(self):
        engine = build_engine()
        plan = compile_engine(engine)
        self.assertEqual(engine.retained_keys, ("stage0.a",))
        self.assertEqual(sum(key.endswith("retained_weights/load") for key in plan.graph.tasks), 1)
        for microbatch in range(3):
            for phase, index in (("f", 0), ("f", 2), ("b", 2)):
                task = f"step0/mb{microbatch}/{phase}{index}/load"
                self.assertIn("step0/retained_weights/load", plan.graph.tasks[task].dependencies)
            for name in ("b0/release", "f2/release", "b2/release"):
                self.assertIn(f"step0/mb{microbatch}/{name}",
                              ancestors(plan.graph, "step0/retained_weights/release"))
        self.assertIn("step0/retained_weights/release", ancestors(plan.graph, plan.result_id))
        host, device = engine.slot_layouts()
        self.assertEqual(host["weights"], ({"float32": 4}, 1))
        self.assertEqual(device["retained_weights"], ({"float32": 4}, 1))
        self.assertEqual(engine.retained_memory(3)["required_retained_bytes"], 16 + 3 * 32)

    def test_resident_retain_does_not_allocate_a_duplicate_weight_cache(self):
        engine = build_engine(residency=Residency.RESIDENT, policies=("retain",) * 3)
        plan = compile_engine(engine)
        self.assertEqual(engine.retained_keys, ())
        self.assertFalse(any("retained_weights/" in key for key in plan.graph.tasks))
        self.assertNotIn("retained_weights", engine.slot_layouts()[1])
        self.assertEqual(engine.retained_memory(3)["retained_weight_bytes"], 0)

    def test_publication_waits_for_retained_graphs_of_other_arena_parameters(self):
        engine = build_engine(residency=Residency.RESIDENT)
        graph = compile_engine(engine).graph
        # stage0.b has no retained invocation of its own. It still must not
        # mutate a resident arena's shared version counter while stage0.a's
        # saved autograd graph is alive, even for disjoint parameter regions.
        for microbatch in range(3):
            reader = f"step0/mb{microbatch}/b0/release"
            self.assertIn(reader, ancestors(graph, "step0/optimizer/stage0.b/apply"))
            self.assertIn(reader, ancestors(graph, "step0/publish/stage0.b/load"))
        # CPU-offloaded state now also waits for phase retirement before its
        # temporary device storage can exist, even for candidate computation.
        self.assertIn("step0/mb2/b0/release", ancestors(graph, "step0/optimizer/stage0.b/compute"))

    def test_cpu_resident_publication_waits_for_concurrent_recompute_readers(self):
        engine = build_engine(residency=Residency.RESIDENT, policies=("recompute",) * 3,
                              config=EngineConfig(prefetch_depth=1, check_finite=False))
        graph = compile_engine(engine).graph
        self.assertIn("step0/mb2/b0/release", ancestors(graph, "step0/publish/stage0.b/load"))
        self.assertIn("step0/mb2/b0/release", ancestors(graph, "step0/optimizer/stage0.b/compute"))

    def test_pp_retain_and_recompute_certify_with_single_prefetch_slot(self):
        for stages, microbatches in ((1, 3), (2, 1), (2, 5), (4, 1), (4, 5)):
            mesh = ParallelMesh(stages * 2, 1, stages)
            engines = {rank: build_engine(mesh=mesh, rank=rank,
                       policies=("retain", "recompute", "retain") if rank % 2 else ("recompute", "retain", "retain"))
                       for rank in range(mesh.world_size)}
            plans = {rank: compile_engine(engine, microbatches) for rank, engine in engines.items()}
            validate_joint_graphs(mesh, {rank: describe_rank_graph(plan.graph) for rank, plan in plans.items()},
                                  {rank: plan.manifest for rank, plan in plans.items()})
            for rank, engine in engines.items():
                stage = mesh.coordinates(rank)[1]
                expected_live = min(microbatches, stages - stage)
                memory = engine.retained_memory(microbatches)
                self.assertEqual(memory["max_live_microbatches"], expected_live)
                self.assertEqual(memory["saved_activation_bytes"], expected_live * 3 * 32)

    def test_budget_rejects_unknown_or_excess_saved_state_and_oversized_cache(self):
        with self.assertRaisesRegex(ValueError, "Retained streamed weights"):
            build_engine(config=EngineConfig(max_retained_bytes=15))
        unknown = build_engine(config=EngineConfig(max_retained_bytes=256), activation_bytes=None)
        self.assertIsNone(unknown.retained_memory(1)["saved_activation_bytes"])
        with self.assertRaisesRegex(ValueError, "activation_bytes for every invocation"):
            compile_engine(unknown)
        small = build_engine(config=EngineConfig(max_retained_bytes=111))
        with self.assertRaisesRegex(ValueError, "require 112 bytes"):
            compile_engine(small)
        compile_engine(build_engine(config=EngineConfig(max_retained_bytes=112)))

    def test_policy_mutation_is_rejected_before_graph_execution(self):
        engine = build_engine()
        engine.invocations[0].block.activation_policy = "recompute"
        with self.assertRaisesRegex(ValueError, "Activation policies changed"):
            compile_engine(engine)

    def test_legacy_dp_uses_full_certification_independently_of_local_policy(self):
        # Compile real DP rank graphs without PipelineConfig. Only transport
        # and execution are mocked; graph setup validation and certification
        # run without constructing live process-group bindings.
        mesh = ParallelMesh(2, 1)
        batches = (Microbatch(TensorMetadata(), TensorMetadata()),)
        loss_fn = lambda *_: None
        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy):
                engines = []
                for rank in range(mesh.world_size):
                    store = SimpleNamespace(
                        rank=rank, device=SimpleNamespace(type="cpu"),
                        pool=SimpleNamespace(capacity_bytes=1 << 20),
                        entries={"weight": SimpleNamespace(
                            spec=ParameterSpec("weight", dtype="float32", residency=Residency.STREAMED),
                            backing=TensorMetadata(), gradient=TensorMetadata(), version=0,
                            optimizer_state={"momentum": TensorMetadata()} if rank == 0 else {},
                        )},
                    )
                    block = SimpleNamespace(parameter_keys=("weight",), activation_policy=policy)
                    groups = ProcessGroups(mesh, rank, {group.name: None for group in mesh.groups()}, "gloo")
                    groups.preflight = Mock()
                    communicator = Communicator(groups)
                    communicator.prepare_communication = Mock(return_value=())
                    executor = SimpleNamespace(run=Mock(), backend=SimpleNamespace(),
                                               capacities={}, max_in_flight=64)
                    executor.run.side_effect = lambda graph, outputs: ExecutionResult({outputs[0]: 1.0}, (), 0.0)
                    engines.append(TrainingEngine(
                        store, (Invocation("block", block, activation_bytes=32),), executor,
                        communicator=communicator, parameter_order=("weight",),
                        parameter_groups={"weight": "dense_dp/0"},
                    ))
                engine, peer = engines
                self.assertIsNone(engine.pipeline)
                peer_plan = peer._cached_step(batches, loss_fn, 1.0, "default").template
                # The metadata backend offers no concurrent protocol; both
                # ranks certify the serial graph after automatic selection.
                peer_graph = peer_plan.graph.copy()
                peer_graph.communication_concurrency = False
                control, selections = object(), []
                torch = ModuleType("torch")
                distributed = ModuleType("torch.distributed")
                distributed.get_backend = lambda _: "gloo"
                distributed.get_world_size = lambda _: mesh.world_size

                def gather(output, packet, *, group):
                    self.assertIs(group, control)
                    if isinstance(packet[2], str):
                        selections.append(packet)
                        other = (1, *packet[1:5], None, *packet[6:])
                    else:
                        other = (1, packet[1], peer_plan.certificate, peer_plan.manifest,
                                 describe_rank_graph(peer_graph), None)
                    output[:] = [packet, other]

                distributed.all_gather_object = Mock(side_effect=gather)
                torch.distributed = distributed
                with patch.dict("sys.modules", {"torch": torch, "torch.distributed": distributed}), \
                        patch.object(engine, "_compile_step", wraps=engine._compile_step) as compile_step, \
                        patch.object(engine, "_certify_pipeline", wraps=engine._certify_pipeline) as certify:
                    self.assertEqual(engine.train_step(batches, loss_fn, control_group=control).version, 1)
                    self.assertEqual(engine.train_step(batches, loss_fn).version, 2)
                    self.assertEqual(compile_step.call_count, 1)
                    self.assertEqual(certify.call_count, 1)
                    self.assertEqual([packet[4] for packet in selections], [None, 0])
                    engine.invocations[0].block.activation_policy = (
                        "recompute" if policy == "retain" else "retain")
                    with self.assertRaisesRegex(RuntimeError, "Activation policies changed"):
                        engine.train_step(batches, loss_fn)
                    self.assertEqual(certify.call_count, 1)
                    self.assertEqual(compile_step.call_count, 1)
                engine.communicator.groups.preflight.assert_not_called()
                engine.communicator.prepare_communication.assert_called()
                self.assertEqual(engine.executor.run.call_count, 2)
                self.assertEqual(len(selections), 3)


if __name__ == "__main__":
    unittest.main()
