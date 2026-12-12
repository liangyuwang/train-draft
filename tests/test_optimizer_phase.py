"""CPU-offloaded state occupies device scratch only after local backward retires."""
from types import SimpleNamespace
import unittest

from tierweave.compiler import describe_rank_graph, validate_joint_graphs
from tierweave.training.adapters.contracts import Invocation
from tierweave.core import ParallelMesh, SchedulingPolicy, Task, Lane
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


class OptimizerPhaseTests(unittest.TestCase):
    def test_each_bucket_stages_and_releases_its_own_input_within_the_window(self):
        keys = ("a", "b", "c", "d")
        graph, store, ready, readers = graph_fixture(keys=keys)
        plan = build(graph, store, ready, readers, window=2, clipping=1.0)
        for index, key in enumerate(keys):
            prefix = f"step0/optimizer/{key}"
            slot = "begin" if index < 2 else plan.commits[index - 2]
            self.assertEqual(graph.tasks[prefix + "/stage"].dependencies, (slot, "step0/optimizer_phase_ready"))
            self.assertEqual(graph.tasks[prefix + "/load"].dependencies, (prefix + "/stage",))
            self.assertEqual(set(graph.tasks[prefix + "/input_release"].dependencies),
                             {prefix + "/stage", prefix + "/load"})

    def test_device_release_waits_for_copy_and_precedes_apply(self):
        for clipping in (None, 1.0):
            with self.subTest(clipping=clipping):
                graph, store, ready, readers = graph_fixture(keys=("a",))
                plan = build(graph, store, ready, readers, window=1, clipping=clipping)
                prefix = "step0/optimizer/a"
                release = graph.tasks[prefix + "/device_release"]
                self.assertEqual(set(release.dependencies), {prefix + "/compute", prefix + "/load", prefix + "/copy"})
                apply = graph.tasks[prefix + "/apply"]
                self.assertTrue({release.id, plan.acceptance_id, *readers["a"]} <= set(apply.dependencies))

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
        prefix = "step0/optimizer_work/muon/0"
        deps = ancestors(graph, prefix + "/transform_load")
        self.assertTrue({"step0/optimizer_phase_ready", "ready/cpu", "ready/gpu", "reader/gpu"} <= deps)
        self.assertIn(prefix + "/transform_copy", ancestors(graph, prefix + "/transform_retire"))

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
