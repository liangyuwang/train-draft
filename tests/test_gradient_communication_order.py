"""Ready gradient buckets retain local completion and global collective order."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from tierweave.compiler import describe_rank_graph, validate_joint_graphs
from tierweave.core import (
    GroupRegistry, GroupSpec, Lane, ParameterRegion, ParallelTopology,
    SchedulingPolicy, Task, TaskGraph,
)
from tierweave.runtime import Communicator, ProcessGroups, Residency
from tierweave.training import (
    EngineConfig, Invocation, Microbatch, OptimizerConfig, TrainingEngine, UpdateGraphBuilder,
)
from tierweave.training.inspection.preview import (
    InvocationDescription, ParameterDescription, RankDescription, TrainingDescription,
    _describe_store, compile_training_preview,
)
from tierweave.training.planning import plan_bucket_layout
from tierweave.training.state.layout import BucketLayout, ParameterLayoutSpec
from tierweave.training.state.ownership import OptimizerOwnership

from test_hybrid_updates import RecordingCommunicator
from test_optimizer_shard_integration import description, joint_plan


def _ancestors(graph, task_id):
    dependencies = graph.effective_dependencies()
    pending = list(dependencies[task_id])
    result = set()
    while pending:
        current = pending.pop()
        if current not in result:
            result.add(current)
            pending.extend(dependencies[current])
    return result


def _graphs(partitions, *, gradients=("device", "device"), shared=False):
    shards = tuple(GroupSpec(f"optimizer/{index}", "optimizer_shard", members)
                   for index, members in enumerate(partitions))
    ownership = tuple(OptimizerOwnership(group, group.ranks[0]) for group in shards)
    buckets = tuple(BucketLayout(
        key, (key,), "world", 0, 0, "float32", "resident", 2,
        (ParameterRegion(key, 0, 2, (1, 2)),), gradient_residency=gradient,
        master_weight_residency="device", optimizer_state_residency="device",
        optimizer_owners=ownership,
    ) for key, gradient in zip(("early", "late"), gradients))
    groups = {group.name: group for group in (*shards, *(bucket.owner_group for bucket in buckets))}
    topology = ParallelTopology(GroupRegistry(4, tuple(groups.values())))
    graphs, plans = {}, {}
    for rank in range(4):
        communicator = RecordingCommunicator(rank, topology.groups())
        entries = {bucket.id: SimpleNamespace(
            spec=SimpleNamespace(owner_rank=bucket.owner_for(rank), dtype="float32",
                                 residency=Residency.RESIDENT, optimizer=OptimizerConfig()),
            backing=SimpleNamespace(shape=(1, 2)), gradient=object(),
        ) for bucket in buckets}
        store = SimpleNamespace(
            rank=rank, device=SimpleNamespace(type="cpu"), entries=entries,
            buckets={bucket.id: bucket for bucket in buckets},
            layout_plan=SimpleNamespace(bucket_ids=tuple(entries), buckets=buckets),
        )
        store.bucket_gradient = lambda key, entries=entries: entries[key].gradient
        graph = TaskGraph(scheduling=SchedulingPolicy(max_in_flight=64))
        graph.add(Task("begin", Lane.COMPUTE, lambda _: None))
        graph.add(Task("backward/early", Lane.COMPUTE, lambda _: None, ("begin",)))
        graph.add(Task("backward/late", Lane.COMPUTE, lambda _: None, ("backward/early",)))
        for key in entries:
            graph.add(Task(f"release/{key}", Lane.CPU, lambda _: None, (f"backward/{key}",)))
        backward = {key: f"backward/{key}" for key in entries}
        if shared:
            backward["early"] = "backward/late"
        plans[rank] = UpdateGraphBuilder(
            store, tuple(entries), tuple(entries), EngineConfig(max_grad_norm=1.0),
            communicator, dict.fromkeys(entries, "world"), 0,
        ).build(graph, begin_id="begin", last_backward=backward,
                reader_releases={key: (f"release/{key}",) for key in entries})
        graphs[rank] = graph
    return topology, graphs, plans, buckets


class GradientCommunicationOrderTests(unittest.TestCase):
    def test_compiled_multi_microbatch_graph_preserves_overlap_across_admission_waves(self):
        base = description(stages=1, subgroups=4, master="device", state="device")
        specifications = tuple(replace(base.layout_plan.parameters[0], key=f"weight{index}",
                                       ready_order=index) for index in range(24))
        replica = next(group for group in base.mesh.groups() if group.kind == "dense_dp")
        shards = tuple(GroupSpec(f"shard/{rank}", "optimizer_shard", (rank,)) for rank in replica.ranks)
        layout = plan_bucket_layout(specifications, base.mesh.groups(),
            rank_stages=dict.fromkeys(range(4), 0), bucket_target_bytes=64,
            optimizer_shard_groups={replica.name: shards})
        ranks = tuple(RankDescription(rank, tuple(InvocationDescription(
            f"block{index}", (spec.key,), 0.1, 0.2,
        ) for index, spec in enumerate(reversed(specifications)))) for rank in range(4))
        model = TrainingDescription(replace(base.mesh, extra_groups=layout.optimizer_groups),
            tuple(replace(base.parameters[0], placement=item) for item in layout.placements),
            ranks, (), microbatches=2, layout_plan=layout)
        graphs, manifests = {}, {}
        for rank in model.ranks:
            store = _describe_store(model, rank.rank, 1 << 24)
            calls = tuple(Invocation(call.id, SimpleNamespace(
                parameter_keys=call.parameter_keys, activation_policy="recompute")) for call in rank.invocations)
            groups = ProcessGroups(model.mesh, rank.rank,
                {group.name: None for group in model.mesh.groups()}, "nccl")
            engine = TrainingEngine(store, calls, SimpleNamespace(),
                communicator=Communicator(groups), scheduling=SchedulingPolicy(max_in_flight=64))
            plan = engine.compile_step(tuple(Microbatch(object()) for _ in range(model.microbatches)),
                                       lambda *_: None, capture_external_stream=False)
            graphs[rank.rank], manifests[rank.rank] = plan.graph, plan.manifest
            self.assertGreater(len(plan.graph.tasks), 64)
        first, last = layout.buckets[0].id, layout.buckets[-1].id
        for concurrent in (False, True):
            for graph in graphs.values():
                graph.communication_concurrency = concurrent
                late_backward = graph.tasks[f"step0/reduce/{last}"].dependencies[0]
                self.assertNotIn(late_backward, _ancestors(graph, f"step0/owner_sync/{first}"))
            validate_joint_graphs(model.mesh,
                {rank: describe_rank_graph(graph) for rank, graph in graphs.items()}, manifests)

    def test_ready_owner_sync_does_not_wait_for_later_backward_or_reduction(self):
        for partitions in (((0,), (1,), (2,), (3,)), ((0, 1), (2, 3))):
            topology, graphs, plans, buckets = _graphs(partitions)
            for concurrent in (False, True):
                with self.subTest(partitions=partitions, concurrent=concurrent):
                    for rank, graph in graphs.items():
                        graph.communication_concurrency = concurrent
                        first_reduce = plans[rank].subgroup_reduction_ids["early"]
                        late_reduce = plans[rank].subgroup_reduction_ids["late"]
                        self.assertEqual(graph.tasks[late_reduce].communication_order, 2)
                        if rank not in buckets[0].owner_ranks:
                            continue
                        first_sync = plans[rank].reduction_ids["early"]
                        self.assertEqual(graph.launch_dependencies()[first_sync], (first_reduce,))
                        dependencies = _ancestors(graph, first_sync)
                        self.assertIn("backward/early", dependencies)
                        self.assertIn(first_reduce, dependencies)
                        self.assertNotIn("backward/late", dependencies)
                        self.assertNotIn(late_reduce, dependencies)
                        self.assertEqual(graph.launch_dependencies()[late_reduce], (first_sync,))
                        self.assertEqual(first_sync in graph.effective_dependencies()[late_reduce],
                                         not concurrent)
                    validate_joint_graphs(topology,
                        {rank: describe_rank_graph(graph) for rank, graph in graphs.items()},
                        {rank: plan.manifest for rank, plan in plans.items()})

    def test_statistics_updates_and_publications_keep_their_completion_fences(self):
        for gradients in (("device", "device"), ("cpu", "cpu"), ("device", "cpu")):
            topology, graphs, plans, buckets = _graphs(((0, 1), (2, 3)), gradients=gradients)
            for concurrent in (False, True):
                for rank, graph in graphs.items():
                    graph.communication_concurrency = concurrent
                    plan = plans[rank]
                    self.assertTrue(set(plan.reduction_ids.values()) <= _ancestors(graph, plan.statistics_id))
                    for bucket in buckets:
                        commit = f"step0/publish/{bucket.id}/commit"
                        # The payload can overwrite a reader's storage before the version commit.
                        release = f"release/{bucket.id}"
                        prepare = "device" if bucket.device_publication else "cpu_broadcast"
                        self.assertIn(release, _ancestors(graph, f"step0/publish/{bucket.id}/{prepare}"))
                        self.assertTrue({release, plan.publication_ids[bucket.id]} <= _ancestors(graph, commit))
                        if rank in bucket.owner_ranks:
                            stage = f"step0/optimizer/{bucket.id}/component_stage"
                            device_commit = f"step0/optimizer/{bucket.id}/component_device_commit"
                            self.assertIn(release, _ancestors(graph, device_commit))
                            self.assertIn(plan.reduction_ids[bucket.id], _ancestors(graph, stage))
                            self.assertIn(plan.acceptance_id, _ancestors(graph, stage))
                            self.assertIn(stage, _ancestors(graph, commit))
                    self.assertTrue(set(plan.commits) <= set(graph.tasks))
                validate_joint_graphs(topology,
                    {rank: describe_rank_graph(graph) for rank, graph in graphs.items()},
                    {rank: plan.manifest for rank, plan in plans.items()})

    def test_reused_parameter_still_waits_for_its_final_gradient_contribution(self):
        _, graphs, plans, _ = _graphs(((0,), (1,), (2,), (3,)), shared=True)
        for graph, plan in zip(graphs.values(), plans.values()):
            for concurrent in (False, True):
                graph.communication_concurrency = concurrent
                self.assertIn("backward/late", _ancestors(graph, plan.reduction_ids["early"]))

    def test_pp_pairs_ready_owner_sync_without_changing_update_or_slot_order(self):
        for cpu in (False, True):
            model = description(cpu=cpu)
            partitions = {group.name: tuple(GroupSpec(
                f"shard/{group.name}/{index}", "optimizer_shard", group.ranks[index::2],
            ) for index in range(2)) for group in model.mesh.groups() if group.kind == "dense_dp"}
            specifications = tuple(ParameterLayoutSpec(
                f"weight{stage}.{index}", (4, 4), stage, f"dense_dp/{stage}",
                dtype="float32", residency="streamed", ready_order=index,
                gradient_residency="cpu" if cpu else "device",
            ) for stage in range(2) for index in range(2))
            layout = plan_bucket_layout(specifications, model.mesh.groups(),
                rank_stages={rank: model.mesh.stage_of(rank) for rank in range(model.mesh.world_size)},
                bucket_target_bytes=64, topology=model.mesh.topology, optimizer_shard_groups=partitions)
            parameters = tuple(ParameterDescription(
                placement, Residency.STREAMED, OptimizerConfig(),
                gradient_residency="cpu" if cpu else "device",
            ) for placement in layout.placements)
            ranks = tuple(RankDescription(rank, tuple(InvocationDescription(
                f"block{index}", (f"weight{model.mesh.stage_of(rank)}.{1 - index}",), 0.1, 0.2,
            ) for index in range(2))) for rank in range(model.mesh.world_size))
            model = TrainingDescription(replace(model.mesh, extra_groups=layout.optimizer_groups),
                parameters, ranks, model.boundaries, microbatches=3, layout_plan=layout)
            plan = joint_plan(model)
            for stage in range(2):
                first, second = tuple(bucket for bucket in layout.buckets if bucket.stage == stage)
                self.assertLess(plan.update_orders[f"owner_sync/{first.id}"],
                                plan.update_orders[f"reduce/{second.id}"])
                self.assertEqual(plan.global_dependencies[f"owner_sync/{first.id}"],
                                 (f"reduce/{first.id}",))
            # Preview uses the real compilers and certifies all rank graphs,
            # including bounded optimizer/publication windows and PP retirement.
            for window in (1, 2):
                compile_training_preview(model, config=EngineConfig(
                    optimizer_window=window, prefetch_depth=window, max_grad_norm=1.0))


if __name__ == "__main__":
    unittest.main()
