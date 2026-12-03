"""Training communication queues preserve ordering, bounded reuse and PP joins."""
from types import SimpleNamespace
import unittest

from tierweave.compiler import describe_rank_graph, validate_joint_graphs
from tierweave.training.state.layout import BucketLayout
from tierweave.core import Lane, ParameterRegion, ParallelMesh, SchedulingPolicy, Task, TaskContext, TaskGraph
from tierweave.training.state.ownership import ParameterPlacement
from tierweave.training import EngineConfig, Microbatch, UpdateGraphBuilder, plan_joint_communication
from tierweave.training.pipeline.builder import communication_retirement_tasks

from test_joint_schedule import pipeline_metadata
from test_pipeline import _plan
from test_pipeline_offload import TensorDescription, ancestors, compile_rank, descriptor_engine
from test_updates import graph_fixture, settings


class TrainingCommunicationQueueTests(unittest.TestCase):
    def test_pipeline_snapshots_and_new_templates_inherit_resolved_mode(self):
        engine = descriptor_engine(ParallelMesh(4, 1, 2), 0)
        batches = (Microbatch(TensorDescription((2, 4))),)
        cached = engine._cached_step(batches, None, 1.0, "default")
        preview = cached.template
        self.assertTrue(preview.graph.communication_concurrency)
        self.assertTrue(preview.pipeline_plan.graph.communication_concurrency)

        engine._communication_concurrency = False
        engine._resolve_cached_communication(cached)
        self.assertFalse(cached.template.graph.communication_concurrency)
        self.assertFalse(cached.template.pipeline_plan.graph.communication_concurrency)
        # Existing preview objects remain immutable snapshots of their plan.
        self.assertTrue(preview.graph.communication_concurrency)
        self.assertTrue(preview.pipeline_plan.graph.communication_concurrency)
        self.assertEqual(cached.signature, cached.template.graph.execution_signature())

        self.assertIs(engine._cached_step(batches, None, 1.0, "default"), cached)
        new = engine._cached_step(batches * 2, None, 1.0, "default")
        self.assertFalse(new.template.graph.communication_concurrency)
        self.assertFalse(new.template.pipeline_plan.graph.communication_concurrency)

    def test_pp_queue_matches_both_endpoints_and_preserves_atomic_batches(self):
        for stages, microbatches in ((2, 1), (2, 5), (4, 2), (4, 7)):
            mesh = ParallelMesh(stages * 2, 2, stages)
            plans = [_plan(mesh, rank, microbatches) for rank in range(mesh.world_size)]
            for rank, plan in enumerate(plans):
                expected = mesh.group_for_rank("pp", rank).name
                for call in plan.manifests[rank]:
                    task = next(task for task in plan.graph.tasks.values()
                                if task.communication_order == call.order)
                    if call.operation == "all_reduce_sum":
                        self.assertIsNone(call.communication_queue)
                        self.assertIsNone(task.communication_queue)
                    else:
                        self.assertEqual((call.communication_queue, task.communication_queue),
                                         (expected, expected))
                        if call.operation == "batch_p2p":
                            self.assertEqual(len(call.transfers), 2)
                            peer = call.transfers[0].peer
                            remote = next(item for item in plans[peer].manifests[peer]
                                          if item.order == call.order)
                            self.assertEqual(remote.communication_queue, expected)
                            self.assertEqual([item.direction for item in call.transfers],
                                             ["recv" if item.direction == "send" else "send"
                                              for item in remote.transfers])

    def test_retirement_joins_each_queue_using_value_free_tokens_in_both_modes(self):
        for concurrent in (False, True):
            graph = TaskGraph(communication_concurrency=concurrent)
            for index, queue in enumerate(("pp", "replica", "pp")):
                graph.add(Task(f"comm{index}", Lane.COMM, lambda ctx: object(),
                               communication_order=index, communication_queue=queue))
            tokens = communication_retirement_tasks(graph, "stage")
            graph.add(Task("finish", Lane.CPU, lambda ctx: None, tokens))
            self.assertEqual(len(tokens), 2)
            self.assertEqual({graph.tasks[token].dependencies for token in tokens},
                             {("comm1",), ("comm2",)})
            for token in tokens:
                task = graph.tasks[token]
                self.assertIs(task.lane, Lane.CPU)
                self.assertIsNone(task.action(TaskContext(token, {task.dependencies[0]: object()}, None)))
            self.assertTrue({"comm0", "comm1", "comm2"} <= ancestors(graph, "finish"))
            self.assertTrue(all(not key.startswith("comm") for key in graph.tasks["finish"].dependencies))

    def test_independent_replica_reductions_overlap_but_publications_remain_ordered(self):
        graph, store, backward, readers = graph_fixture(owner=1)
        groups = {"right": "dense_dp/0", "left": "expert_dp/0/0"}
        communicator = SimpleNamespace(groups=SimpleNamespace(
            resolve=lambda group: (SimpleNamespace(ranks=(0, 1)), None)))
        result = UpdateGraphBuilder(store, tuple(store.entries), tuple(store.entries),
            settings(), communicator, groups, 0).build(
                graph, begin_id="begin", last_backward=backward, reader_releases=readers)
        graph.scheduling = SchedulingPolicy(max_in_flight=64)
        for key, group in groups.items():
            for task_id in (result.reduction_ids[key], result.publication_ids[key]):
                self.assertEqual(graph.tasks[task_id].communication_queue, group)
        left, right = (result.reduction_ids[key] for key in ("left", "right"))
        self.assertNotIn(right, graph.effective_dependencies()[left])
        self.assertEqual(graph.launch_dependencies()[left], (right,))
        self.assertIsNone(graph.tasks[result.statistics_id].communication_queue)
        self.assertTrue({left, right} <= ancestors(graph, result.statistics_id))
        earlier, later = (result.publication_ids[key] for key in ("right", "left"))
        self.assertIn(earlier, ancestors(graph, later))
        self.assertNotIn(earlier, graph.tasks[later].dependencies)
        token = "step0/publish/right/communication_complete"
        self.assertIn(token, graph.tasks[later].dependencies)
        self.assertIn(token, result.cleanup)
        self.assertIsNone(graph.tasks[token].action(TaskContext(token, {earlier: object()}, None)))
        graph.communication_concurrency = False
        self.assertIn(right, graph.effective_dependencies()[left])

    def test_joint_metadata_distinguishes_expert_replica_and_cpu_domains(self):
        mesh = ParallelMesh.from_logical_shape(expert_dp_degree=2, pp_degree=2, ep_degree=2)
        parameters = []
        for group in mesh.groups():
            if group.kind not in {"dense_dp", "expert_dp"}:
                continue
            stage = mesh.coordinates(group.ranks[0])[1]
            parameters.append(ParameterPlacement(group.name + ".weight", stage, group.name,
                                                 group.ranks[0], (4, 4), "float32"))
        buckets = tuple(BucketLayout(
            item.key, (item.key,), item.group, item.stage, item.owner_rank, item.dtype,
            "streamed", 16, (ParameterRegion(item.key, 0, 16, item.shape),),
            gradient_residency="cpu" if item.group == "expert_dp/1/1" else "device",
        ) for item in parameters)
        plan = plan_joint_communication(mesh, pipeline_metadata(mesh), parameters,
            microbatches=3, parameter_order=tuple(item.key for item in parameters), buckets=buckets,
            clipping=True)
        for calls in plan.manifests.values():
            for call in calls:
                if call.domain == "cpu" or call.group == "world":
                    self.assertIsNone(call.communication_queue)
                else:
                    self.assertEqual(call.communication_queue, call.group)

    def test_pp_shared_parameters_windows_and_clipping_certify_in_both_modes(self):
        for stages, microbatches in ((1, 3), (2, 1), (3, 5)):
            mesh = ParallelMesh(stages * 2, 1, stages)
            for window in (1, 2):
                for maximum in (None, 1.0):
                    plans = {rank: compile_rank(mesh, rank, microbatches,
                        config=EngineConfig(prefetch_depth=window, optimizer_window=window,
                                            check_finite=maximum is not None,
                                            max_grad_norm=maximum))[1]
                        for rank in range(mesh.world_size)}
                    for concurrent in (False, True):
                        for plan in plans.values():
                            plan.graph.communication_concurrency = concurrent
                            plan.graph.scheduling = SchedulingPolicy(max_in_flight=64)
                        validate_joint_graphs(mesh,
                            {rank: describe_rank_graph(plan.graph) for rank, plan in plans.items()},
                            {rank: plan.manifest for rank, plan in plans.items()})
                        for rank, plan in plans.items():
                            for call in plan.manifest:
                                task = next(task for task in plan.graph.tasks.values()
                                            if task.communication_order == call.order)
                                self.assertEqual(task.communication_queue, call.communication_queue)
                            final = ancestors(plan.graph, plan.result_id)
                            self.assertTrue({task.id for task in plan.graph.tasks.values()
                                             if task.communication_order is not None} <= final)
                            optimizer_stages = [task for task in plan.graph.tasks.values()
                                                if "/optimizer/" in task.id and task.id.endswith("/stage")]
                            if optimizer_stages:
                                self.assertEqual(len(optimizer_stages), 2)
                                preceding_commit = optimizer_stages[0].id.replace("/optimizer/", "/publish/")[:-5] + "commit"
                                self.assertEqual(preceding_commit in optimizer_stages[1].dependencies, window == 1)


if __name__ == "__main__":
    unittest.main()
