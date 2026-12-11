"""CPU-offloaded state occupies device scratch only after local backward retires."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from tierweave.compiler import describe_rank_graph, validate_joint_graphs
from tierweave.training.adapters.contracts import Invocation
from tierweave.core import ParallelMesh, SchedulingPolicy, Task, TaskContext, Lane
from tierweave.training import EngineConfig, Microbatch, TrainingEngine, UpdateGraphBuilder

from test_component_updates import component_graph
from test_cpu_updates import update_graph
from test_engine_graph import TensorDescriptor, compile_only_torch, descriptor_store, ancestors
from test_pipeline_offload import compile_rank
from test_updates import graph_fixture, settings


def build(graph, store, ready, readers, *, window=2, finite=True, clipping=None, **kwargs):
    keys = tuple(store.entries)
    communicator = SimpleNamespace(groups=SimpleNamespace(
        resolve=lambda _: (SimpleNamespace(ranks=(0, 1)), None)))
    return UpdateGraphBuilder(store, keys, keys,
        settings(window=window, finite=finite, clipping=clipping), communicator,
        {key: "dense_dp/0" for key in keys}, 0).build(
            graph, begin_id="begin", last_backward=ready, reader_releases=readers, **kwargs)


class ReadyStore(SimpleNamespace):
    supports_optimizer_task_merging = True


class OptimizerPhaseTests(unittest.TestCase):
    def test_ready_stages_share_host_work_and_retire_each_dma_independently(self):
        graph, store, ready, readers = graph_fixture(keys=("a", "b", "c", "d"))
        store = ReadyStore(**vars(store))
        packets = (Mock(), Mock())
        store.stage_optimizer_buckets = Mock(return_value=packets)
        store.load_optimizer_bucket = Mock(side_effect=lambda staging, ctx: staging)
        plan = build(graph, store, ready, readers, window=2, clipping=1.0)
        staged = graph.tasks["step0/optimizer/a/stage_batch"]
        self.assertEqual(staged.dependencies, ("begin", "step0/optimizer_phase_ready"))
        self.assertEqual(staged.action(TaskContext(staged.id, {}, None)), packets)
        store.stage_optimizer_buckets.assert_called_once_with(("a", "b"))
        for index, key in enumerate(("a", "b")):
            load = graph.tasks[f"step0/optimizer/{key}/load"]
            self.assertEqual(load.dependencies, (staged.id,))
            self.assertIs(load.action(TaskContext(load.id, {staged.id: packets}, None)), packets[index])
        retire_b = graph.tasks["step0/optimizer/b/input_release"]
        self.assertEqual(retire_b.dependencies, ("step0/optimizer/b/load", staged.id))
        retire_b.action(TaskContext(retire_b.id, {staged.id: packets}, None))
        packets[1].release.assert_called_once()
        packets[0].release.assert_not_called()
        for index, key in enumerate(("c", "d")):
            self.assertEqual(graph.tasks[f"step0/optimizer/{key}/stage"].dependencies,
                             (plan.commits[index], "step0/optimizer_phase_ready"))

    def test_fused_retirement_precedes_apply_and_preserves_the_copy_fence(self):
        graph, store, ready, readers = graph_fixture(keys=("a",))
        store = ReadyStore(**vars(store))
        build(graph, store, ready, readers, window=1, clipping=1.0)
        apply = graph.tasks["step0/optimizer/a/apply"]
        values = {name: object() for name in apply.dependencies}
        ctx = TaskContext(apply.id, values, None)
        effects = []
        store.release_bucket_update = lambda update, loaded: effects.append("release")
        store.apply_bucket_update = lambda update, *, ctx: effects.append("apply")
        self.assertIn("step0/optimizer/a/copy", apply.dependencies)
        self.assertTrue(set(readers["a"]).issubset(apply.dependencies))
        apply.action(ctx)
        self.assertEqual(effects, ["release", "apply"])
        store.release_bucket_update = Mock(side_effect=RuntimeError("release failed"))
        with self.assertRaisesRegex(RuntimeError, "release failed"):
            apply.action(ctx)
        self.assertEqual(effects, ["release", "apply"])
        graph, store, ready, readers = graph_fixture(keys=("a",))
        store = ReadyStore(**vars(store))
        build(graph, store, ready, readers, window=1, finite=True)
        release = graph.tasks["step0/optimizer/a/device_release"]
        self.assertNotIn("step0/accept_gradients", release.dependencies)
        self.assertIn(release.id, graph.tasks["step0/optimizer/a/apply"].dependencies)

    def test_local_publication_retires_only_after_load_and_before_commit(self):
        class CustomStore(ReadyStore):
            pass

        for kind in (ReadyStore, CustomStore):
            graph, store, ready, readers = graph_fixture(keys=("a",))
            store = kind(**vars(store))
            UpdateGraphBuilder(store, ("a",), ("a",), settings(window=1), None, {}, 0).build(
                graph, begin_id="begin", last_backward=ready, reader_releases=readers)
            release_id = "step0/publish/a/input_release"
            commit = graph.tasks["step0/publish/a/commit"]
            if kind is CustomStore:
                self.assertIn(release_id, commit.dependencies)
                self.assertIn("step0/optimizer/a/device_release", graph.tasks)
                continue
            self.assertNotIn(release_id, graph.tasks)
            stage, load = "step0/publish/a/stage", "step0/publish/a/load"
            self.assertEqual(set(commit.dependencies), {stage, load})
            packet, payload = Mock(), object()
            ctx = TaskContext(commit.id, {stage: packet, load: payload}, None)
            store.commit_local_bucket_publication = Mock(return_value=1)
            packet.release.side_effect = RuntimeError("local release failed")
            with self.assertRaisesRegex(RuntimeError, "local release failed"):
                commit.action(ctx)
            store.commit_local_bucket_publication.assert_not_called()
            packet.release.side_effect = None
            self.assertEqual(commit.action(ctx), 1)
            store.commit_local_bucket_publication.assert_called_once_with("a", 1, payload)

    def test_state_upload_waits_for_every_local_final_contribution_and_reader(self):
        for finite, clipping in ((False, None), (True, None), (False, 1.0), (True, 1.0)):
            with self.subTest(finite=finite, clipping=clipping):
                graph, store, ready, readers = graph_fixture(keys=("early", "late"))
                plan = build(graph, store, ready, readers, finite=finite, clipping=clipping)
                phase = "step0/optimizer_phase_ready"
                self.assertEqual(graph.tasks[phase].lane, Lane.CPU)
                for key in store.entries:
                    deps = ancestors(graph, f"step0/optimizer/{key}/load")
                    self.assertIn(phase, deps)
                    for member in store.entries:
                        self.assertIn(ready[member], deps)
                        self.assertTrue(set(readers[member]) <= deps)
                # Prefetch can still overlap statistics once backward is over.
                self.assertNotIn(plan.acceptance_id, ancestors(graph, phase))
                if clipping is not None:
                    self.assertIn(plan.acceptance_id, ancestors(graph, "step0/optimizer/early/compute"))
                if plan.acceptance_id is not None:
                    self.assertIn(plan.acceptance_id, ancestors(graph, "step0/optimizer/early/apply"))
                graph.validate()

    def test_in_phase_window_keeps_compute_and_dma_independent(self):
        for window in (1, 2, 3):
            for scheduled in (False, True):
                with self.subTest(window=window, scheduled=scheduled):
                    graph, store, ready, readers = graph_fixture(keys=("a", "b", "c"))
                    if scheduled:
                        graph.scheduling = SchedulingPolicy(max_in_flight=64)
                    build(graph, store, ready, readers, window=window, clipping=1.0)
                    compute, copy = "step0/optimizer/b/compute", "step0/optimizer/a/copy"
                    self.assertEqual(copy in ancestors(graph, compute), window == 1)
                    self.assertNotIn(compute, ancestors(graph, copy))
                    if window == 3 and not scheduled:
                        incoming = "step0/optimizer/c/load"
                        self.assertNotIn(copy, ancestors(graph, incoming))
                        self.assertNotIn(compute, ancestors(graph, incoming))
                        self.assertNotIn(incoming, ancestors(graph, compute))

    def test_resident_state_bucket_keeps_its_existing_readiness(self):
        graph, store, ready, readers = graph_fixture(keys=("offload", "resident"))
        store.entries["resident"].spec.optimizer_state_residency = "device"
        build(graph, store, ready, readers, finite=False)
        self.assertIn("step0/optimizer_phase_ready", ancestors(graph, "step0/optimizer/offload/load"))
        self.assertNotIn("step0/optimizer_phase_ready", ancestors(graph, "step0/optimizer/resident/component_load"))
        self.assertFalse(set(readers["offload"]) & ancestors(graph, "step0/optimizer/resident/component_load"))

    def test_component_cpu_state_and_cpu_gradient_muon_use_the_phase(self):
        graph, _, _ = component_graph("device", "cpu", "device", finite=False)
        self.assertIn("step0/optimizer_phase_ready", ancestors(graph, "step0/optimizer/a/component_load"))
        self.assertIn("release/b", ancestors(graph, "step0/optimizer/a/component_load"))
        graph, _ = update_graph(optimizer="muon", mixed=True, window=2)
        deps = ancestors(graph, "step0/optimizer/cpu/transform_load")
        self.assertTrue({"step0/optimizer_phase_ready", "ready/cpu", "ready/gpu", "reader/gpu"} <= deps)
        self.assertIn("step0/optimizer/cpu/transform_copy", ancestors(graph, "step0/optimizer/cpu/transform_retire"))

    def test_nonowner_has_no_state_upload_or_muon_compute(self):
        graph, store, ready, readers = graph_fixture(owner=1)
        plan = build(graph, store, ready, readers, clipping=1.0)
        self.assertNotIn("step0/optimizer_phase_ready", graph.tasks)
        self.assertFalse(any("/optimizer/" in name for name in graph.tasks))
        self.assertEqual(sum(call.operation == "broadcast" for call in plan.manifest), 2)

    def test_engine_phase_covers_parameterless_tail_shared_uses_and_retained_records(self):
        store = descriptor_store(("shared",))
        calls = (
            Invocation("parameterless", SimpleNamespace(parameter_keys=())),
            Invocation("retained", SimpleNamespace(parameter_keys=("shared",), activation_policy="retain")),
            Invocation("repeated", SimpleNamespace(parameter_keys=("shared",))),
        )
        engine = TrainingEngine(store, calls, None,
            config=EngineConfig(check_finite=False, max_grad_norm=None, prefetch_depth=2))
        with compile_only_torch():
            graph = engine.compile_step([Microbatch(TensorDescriptor()) for _ in range(2)],
                lambda *_: None, capture_external_stream=False).graph
        deps = ancestors(graph, "step0/optimizer/shared/load")
        for microbatch in range(2):
            self.assertIn(f"step0/mb{microbatch}/retired", deps)
            for block in range(3):
                cleanup = "release" if block == 1 else "record_release"
                self.assertIn(f"step0/mb{microbatch}/b{block}/{cleanup}", deps)
        self.assertIn("step0/retained_weights/release", deps)
        self.assertEqual(sum(name.endswith("/compute") and "/optimizer/" in name for name in graph.tasks), 1)

    def test_phase_dependencies_validate_without_mutating_input_graph(self):
        for dependencies in ("begin", ("missing",)):
            graph, store, ready, readers = graph_fixture()
            before = tuple(graph.tasks)
            with self.assertRaises(ValueError):
                build(graph, store, ready, readers, optimizer_dependencies=dependencies)
            self.assertEqual(tuple(graph.tasks), before)

    def test_explicit_parameterless_completion_is_part_of_local_phase(self):
        graph, store, ready, readers = graph_fixture()
        graph.add(Task("parameterless_tail", Lane.COMPUTE, lambda _: None, tuple(ready.values())))
        build(graph, store, ready, readers, optimizer_dependencies=("parameterless_tail",), finite=False)
        self.assertIn("parameterless_tail", ancestors(graph, "step0/optimizer/right/load"))

    def test_pp_dp_plans_keep_collective_orders_and_owner_only_updates(self):
        mesh = ParallelMesh(4, 1, 2)
        for finite, clipping in ((False, None), (True, 0.5)):
            config = EngineConfig(check_finite=finite, max_grad_norm=clipping, optimizer_window=2)
            plans = {rank: compile_rank(mesh, rank, 3, config=config)[1] for rank in range(mesh.world_size)}
            validate_joint_graphs(mesh,
                {rank: describe_rank_graph(plan.graph) for rank, plan in plans.items()},
                {rank: plan.manifest for rank, plan in plans.items()})
            for rank, plan in plans.items():
                self.assertEqual(plan.manifest, plan.joint_plan.manifests[rank])
                for name in plan.graph.tasks:
                    if "/optimizer/" in name and name.endswith("/load"):
                        deps = ancestors(plan.graph, name)
                        self.assertIn("step0/optimizer_phase_ready", deps)
                        self.assertTrue({f"step0/mb{index}/retired" for index in range(3)} <= deps)


if __name__ == "__main__":
    unittest.main()
