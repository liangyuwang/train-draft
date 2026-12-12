"""Certify complete optimizer transport with bounded lookahead and publication."""
from types import SimpleNamespace
from dataclasses import replace
import unittest

from tierweave.compiler import describe_rank_graph, validate_joint_graphs
from tierweave.core import GroupRegistry, GroupSpec, Lane, ParallelTopology, SchedulingPolicy, Task, TaskGraph
from tierweave.core.parameter_sharding import ParameterShard
from tierweave.training import EngineConfig, OptimizerConfig, ParameterSpec, PipelineGraphBuilder, StageCallbacks
from tierweave.training.compilation.joint import plan_joint_communication
from tierweave.training.compilation.optimizer_tasks import collective_schedule, collective_token
from tierweave.training.compilation.updates import UpdateGraphBuilder
from tierweave.training.optimizers.distributed import OptimizerParameterShard
from tierweave.training.optimizers import OptimizerUnitLayout
from tierweave.training.planning import plan_bucket_layout
from tierweave.training.state.layout import ParameterLayoutSpec


def fixture(*, multiple_groups=False, group_bytes=1, local_units=(), device_master_keys=(), device_state_units=(),
            ordinary_cpu=False, reduction_device=None):
    world = GroupSpec("world", "world", (0, 1, 2, 3))
    tps = (GroupSpec("tp/0", "tp", (0, 1)), GroupSpec("tp/1", "tp", (2, 3)))
    dps = (GroupSpec("dp/0", "replica", (0, 2)), GroupSpec("dp/1", "replica", (1, 3)))
    config = OptimizerConfig()
    parameters, declarations = [], []
    pairs = ((0, 3), (0, 1), (2, 3), (0, 3)) if multiple_groups else ((0, 3),) * 4
    for index, owners in enumerate(pairs):
        unit = f"matrix/{index}"
        for shard_index, dp in enumerate(dps):
            key = f"{unit}/part/{shard_index}"
            shard = ParameterShard("weight", (8, 4), 0, ((4 * shard_index, 4 * shard_index + 4),))
            parameters.append(ParameterLayoutSpec(key, shard.local_shape, 0, dp.name, owner_rank=owners[shard_index],
                gradient_residency="cpu" if ordinary_cpu else "device", gradient_reduction_device=reduction_device,
                master_weight_residency="device" if key in device_master_keys else "cpu",
                optimizer_state_residency="device" if unit in device_state_units else "cpu"))
            for rank in dp.ranks:
                declarations.append(OptimizerParameterShard(unit, key, rank, tps[rank // 2], shard))
    if ordinary_cpu:
        for dp in dps:
            for kind in ("adamw", "muon"):
                parameters.append(ParameterLayoutSpec(f"{dp.name}/{kind}", (4, 4), 0, dp.name,
                    owner_rank=dp.ranks[0], gradient_residency="cpu",
                    state_names=("first_moment", "second_moment") if kind == "adamw" else ("momentum",)))
    layout = plan_bucket_layout(parameters, (*tps, *dps, world), rank_stages=dict.fromkeys(range(4), 0),
        rank_hosts=dict.fromkeys(range(4), 0) if ordinary_cpu else None,
        bucket_target_bytes=1 << 20, optimizer_parameter_shards=declarations,
        optimizer_configs={item.logical_key: config for item in declarations}, optimizer_group_bytes=group_bytes,
        optimizer_unit_layouts={f"matrix/{index}": OptimizerUnitLayout(0, 2) for index in local_units})
    registered = {group.name: group for group in (*tps, *dps, *layout.optimizer_groups)}
    topology = ParallelTopology(GroupRegistry(4, tuple(registered.values())))
    return layout, topology


def ancestors(graph, key, *, effective=True):
    dependencies = (graph.effective_dependencies() if effective else
                    {name: task.dependencies for name, task in graph.tasks.items()})
    result, pending = set(), list(dependencies[key])
    while pending:
        node = pending.pop()
        if node not in result:
            result.add(node)
            pending.extend(dependencies[node])
    return result


def rank_graph(layout, topology, rank, *, window, concurrent, orders=None, scheduling=True,
               max_in_flight=4):
    groups = {group.name: group for group in topology.groups()}
    local = tuple(bucket for bucket in layout.buckets if rank in groups[bucket.group].ranks)
    parameters = {item.key: item for item in layout.parameters}
    config = layout.optimizer_plan.tasks[0].optimizer
    entries = {key: SimpleNamespace(spec=ParameterSpec(key, owner_rank=bucket.owner_for(rank),
                                   optimizer=OptimizerConfig(kind="adamw") if key.endswith("/adamw") else config,
                                   gradient_residency=bucket.gradient_residency,
                                   master_weight_residency=bucket.master_weight_residency,
                                   optimizer_state_residency=bucket.optimizer_state_residency),
                                   backing=SimpleNamespace(shape=parameters[key].shape), optimizer_state={})
               for bucket in local for key in bucket.keys}
    store = SimpleNamespace(rank=rank, device=SimpleNamespace(type="cpu"), entries=entries,
                            buckets={bucket.id: bucket for bucket in local}, layout_plan=layout)
    communicator = SimpleNamespace(groups=SimpleNamespace(resolve=lambda name: (groups[name], None)))
    graph = TaskGraph(communication_concurrency=concurrent,
                      scheduling=SchedulingPolicy(max_in_flight=max_in_flight) if scheduling else None)
    graph.add(Task("begin", Lane.CPU, lambda _: None))
    graph.add(Task("backward", Lane.COMPUTE, lambda _: None, ("begin",)))
    graph.add(Task("readers_released", Lane.CPU, lambda _: None, ("backward",)))
    graph.add(Task("old_version_drained", Lane.CPU, lambda _: None, ("readers_released",)))
    builder = UpdateGraphBuilder(store, tuple(entries), layout.parameter_order,
        EngineConfig(optimizer_window=window), communicator,
        {key: parameters[key].group for key in entries}, 0, communication_orders=orders)
    updates = builder.build(graph, begin_id="begin", last_backward=dict.fromkeys(entries, "backward"),
        reader_releases=dict.fromkeys(entries, ("readers_released",)),
        commit_dependencies=("old_version_drained",), optimizer_dependencies=("readers_released",))
    graph.validate()
    return graph, updates


class OptimizerTaskGraphTests(unittest.TestCase):
    def test_ordinary_cpu_work_with_tp_keeps_transport_order_and_separate_publication_fences(self):
        layout, topology = fixture(ordinary_cpu=True, group_bytes=1 << 20)
        for window in (1, 2):
            descriptions, manifests = {}, {}
            for rank in range(4):
                graph, updates = rank_graph(layout, topology, rank, window=window, concurrent=True)
                descriptions[rank], manifests[rank] = describe_rank_graph(graph), updates.manifest
                calls = [call for call in updates.manifest if call.operation == "all_to_all"]
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0].input_splits, calls[1].output_splits)
                self.assertEqual(calls[0].output_splits, calls[1].input_splits)
                for bucket in layout.buckets:
                    if bucket.id not in updates.publication_ids or rank not in bucket.owner_ranks:
                        continue
                    deps = ancestors(graph, updates.publication_ids[bucket.id])
                    if bucket.optimizer_unit is not None:
                        self.assertTrue(any("/optimizer_task/" in k and k.endswith("/retire") for k in deps))
                    else:
                        self.assertTrue({"step0/optimizer_work/adamw/0/adamw_apply",
                                         "step0/optimizer_work/muon/0/cpu_apply"} <= deps)
            validate_joint_graphs(topology, descriptions, manifests)

    def test_window_allows_independent_gather_math_and_offload_after_dp_reductions(self):
        layout, topology = fixture()
        first, second = (f"step0/optimizer_task/{group.id}" for group in layout.optimizer_plan.microgroups[:2])
        for window in (1, 2):
            graph, updates = rank_graph(layout, topology, 0, window=window, concurrent=True,
                                        max_in_flight=64)
            self.assertTrue(set(updates.reduction_ids.values()) <= ancestors(graph, first + "/pack"))
            self.assertIn(updates.acceptance_id, ancestors(graph, first + "/compute"))
            self.assertIn(first + "/scatter", ancestors(graph, first + "/copy"))
            for earlier, later in ((first + "/compute", second + "/gather"),
                                   (first + "/copy", second + "/compute")):
                with self.subTest(window=window, earlier=earlier, later=later):
                    self.assertEqual(earlier in ancestors(graph, later), window == 1)
                    self.assertNotIn(later, ancestors(graph, earlier))

    def test_device_apply_only_on_local_master_owner_or_state_host(self):
        master_unit = "matrix/0"
        state_unit = "matrix/2"
        layout, topology = fixture(local_units=(1, 3), device_master_keys=(master_unit + "/part/0",),
                                   device_state_units=(state_unit,))
        descriptions, manifests = {}, {}
        state_host = next(task.host_rank for task in layout.optimizer_plan.tasks if task.unit_key == state_unit)
        writers = {master_unit: 0, state_unit: state_host}
        for rank in range(4):
            graph, updates = rank_graph(layout, topology, rank, window=2, concurrent=True)
            descriptions[rank], manifests[rank] = describe_rank_graph(graph), updates.manifest
            for bucket in layout.buckets:
                if bucket.id in updates.publication_ids:
                    publish = f"step0/publish/{bucket.id}"
                    self.assertEqual(publish + "/input_release" in graph.tasks, not bucket.device_publication)
                    self.assertIn(publish + "/broadcast", graph.tasks)
            for group in layout.optimizer_plan.microgroups:
                prefix = f"step0/optimizer_task/{group.id}"
                apply_id = prefix + "/device_apply"
                if rank not in group.group.ranks or (group.is_local and all(task.host_rank != rank for task in group.tasks)):
                    self.assertNotIn(apply_id, graph.tasks)
                    self.assertNotIn(prefix + "/retire", graph.tasks)
                    continue
                fences = {prefix + "/copy", "readers_released", "old_version_drained"}
                retire = graph.tasks[prefix + "/retire"]
                if rank == writers.get(group.tasks[0].unit_key):
                    self.assertEqual(set(graph.tasks[apply_id].dependencies), fences)
                    self.assertEqual(set(retire.dependencies), {prefix + "/copy", apply_id})
                else:
                    self.assertNotIn(apply_id, graph.tasks)
                    self.assertEqual(set(retire.dependencies), fences)
        validate_joint_graphs(topology, descriptions, manifests)

    def test_singleton_publication_for_managed_and_component_updates(self):
        tp, replica = GroupSpec("tp", "tp", (0,)), GroupSpec("replica", "replica", (0,))
        topology = ParallelTopology(GroupRegistry(1, (tp, replica)))
        shard = ParameterShard("w", (4, 4), 0, ((0, 4),))
        binding = OptimizerParameterShard("w", "w", 0, tp, shard)
        for master, state in (("cpu", "cpu"), ("device", "cpu"), ("cpu", "device")):
            with self.subTest(master=master, state=state):
                layout = plan_bucket_layout((
                    ParameterLayoutSpec("w", (4, 4), 0, replica.name, master_weight_residency=master,
                                        optimizer_state_residency=state),
                    ParameterLayoutSpec("other", (4, 4), 0, replica.name, optimizer_state_residency="device")),
                    (tp, replica), rank_stages={0: 0}, bucket_target_bytes=1024, optimizer_parameter_shards=(binding,),
                    optimizer_configs={"w": OptimizerConfig()}, optimizer_unit_layouts={"w": OptimizerUnitLayout(0, 2)})
                graph, updates = rank_graph(layout, topology, 0, window=2, concurrent=False)
                managed = "step0/optimizer_task/" + layout.optimizer_plan.microgroups[0].id
                self.assertEqual(managed + "/device_apply" in graph.tasks, "device" in (master, state))
                for bucket in layout.buckets:
                    prefix = f"step0/publish/{bucket.id}"
                    if bucket.device_publication:
                        self.assertEqual(graph.tasks[prefix + "/commit"].dependencies, (prefix + "/device",))
                        continue
                    release = graph.tasks[prefix + "/input_release"]
                    self.assertEqual(set(release.dependencies), {prefix + "/stage", prefix + "/load"})
                    self.assertEqual(set(graph.tasks[prefix + "/commit"].dependencies), {prefix + "/load", release.id})
                    producer = (managed + "/retire" if "w" in bucket.keys else
                                f"step0/optimizer/{bucket.id}/component_apply")
                    self.assertTrue({producer, "readers_released", "old_version_drained"}
                                    <= set(graph.tasks[prefix + "/stage"].dependencies))
                self.assertFalse(any(call.operation == "broadcast" for call in updates.manifest))

    def test_local_units_keep_commits_and_publication_without_optimizer_collectives(self):
        layout, topology = fixture(local_units=range(4), group_bytes=1 << 20)
        self.assertEqual(collective_schedule(layout.optimizer_plan, 2), ())
        descriptions, manifests = {}, {}
        for rank in range(4):
            graph, updates = rank_graph(layout, topology, rank, window=2, concurrent=True)
            self.assertFalse(any(call.operation == "all_to_all" for call in updates.manifest))
            self.assertTrue(any(call.operation == "broadcast" for call in updates.manifest))
            for group in layout.optimizer_plan.microgroups:
                prefix = f"step0/optimizer_task/{group.id}"
                if group.tasks[0].host_rank != rank:
                    self.assertFalse(any(name.startswith(prefix + "/") for name in graph.tasks))
                    continue
                self.assertIn(prefix + "/stage", graph.tasks)
                self.assertNotIn(prefix + "/pack", graph.tasks)
                self.assertIn(prefix + "/compute", graph.tasks[prefix + "/copy"].dependencies)
                self.assertIn("old_version_drained", ancestors(graph, prefix + "/retire"))
                self.assertIn(prefix + "/copy", graph.tasks[prefix + "/retire"].dependencies)
            descriptions[rank], manifests[rank] = describe_rank_graph(graph), updates.manifest
        validate_joint_graphs(topology, descriptions, manifests)

    def test_mixed_local_remote_windows_keep_global_positions(self):
        layout, topology = fixture(local_units=(1, 3))
        plan = layout.optimizer_plan
        remote = tuple(group for group in plan.microgroups if not group.is_local)
        local = tuple(group for group in plan.microgroups if group.is_local)
        groups = (remote[0], local[0], remote[1], *local[1:])
        layout = replace(layout, optimizer_plan=replace(plan, microgroups=groups))
        self.assertEqual(collective_schedule(layout.optimizer_plan, 2), (
            (remote[0], "gather"), (remote[0], "scatter"),
            (remote[1], "gather"), (remote[1], "scatter")))
        for window in (1, 2, 3):
            for concurrent in (False, True):
                with self.subTest(window=window, concurrent=concurrent):
                    descriptions, manifests = {}, {}
                    for rank in range(4):
                        graph, updates = rank_graph(layout, topology, rank, window=window, concurrent=concurrent)
                        descriptions[rank], manifests[rank] = describe_rank_graph(graph), updates.manifest
                        self.assertEqual(sum(call.operation == "all_to_all" for call in updates.manifest), 4)
                    validate_joint_graphs(topology, descriptions, manifests)

    def test_many_units_share_exactly_two_all_to_all_calls_per_microgroup(self):
        layout, topology = fixture(group_bytes=1 << 20)
        self.assertEqual(len(layout.optimizer_plan.tasks), 4)
        self.assertEqual(len(layout.optimizer_plan.microgroups), 1)
        descriptions, manifests = {}, {}
        for rank in range(4):
            graph, updates = rank_graph(layout, topology, rank, window=2, concurrent=False)
            all_to_all = [call for call in updates.manifest if call.operation == "all_to_all"]
            self.assertEqual(len(all_to_all), 2)
            self.assertEqual(all_to_all[0].input_splits, all_to_all[1].output_splits)
            self.assertEqual(all_to_all[0].output_splits, all_to_all[1].input_splits)
            descriptions[rank], manifests[rank] = describe_rank_graph(graph), updates.manifest
        validate_joint_graphs(topology, descriptions, manifests)

    def test_windows_groups_hosts_and_publications_have_no_cross_rank_cycle(self):
        for multiple_groups in (False, True):
            layout, topology = fixture(multiple_groups=multiple_groups)
            self.assertGreater(len(layout.optimizer_plan.microgroups), 2)
            self.assertGreater(len({task.host_rank for task in layout.optimizer_plan.tasks}), 1)
            for window in (1, 2, 3):
                for concurrent in (False, True):
                    for scheduling in ((True,) if concurrent else (False, True)):
                        with self.subTest(groups=multiple_groups, window=window, concurrent=concurrent, scheduling=scheduling):
                            descriptions, manifests = {}, {}
                            for rank in range(4):
                                graph, updates = rank_graph(layout, topology, rank, window=window,
                                                            concurrent=concurrent, scheduling=scheduling)
                                descriptions[rank], manifests[rank] = describe_rank_graph(graph), updates.manifest
                                for index, group in enumerate(layout.optimizer_plan.microgroups):
                                    if rank not in group.group.ranks:
                                        continue
                                    prefix = f"step0/optimizer_task/{group.id}"
                                    pack, retire = prefix + "/pack", prefix + "/retire"
                                    required = ancestors(graph, pack)
                                    self.assertFalse(any("/publish/" in name for name in required))
                                    for previous in layout.optimizer_plan.microgroups[:max(0, index - window + 1)]:
                                        if rank in previous.group.ranks:
                                            self.assertIn(f"step0/optimizer_task/{previous.id}/retire", required)
                                    self.assertIn("old_version_drained", ancestors(graph, retire))
                                self.assertTrue(any(call.operation == "broadcast" for call in updates.manifest))
                            validate_joint_graphs(topology, descriptions, manifests)

    def test_candidate_and_scattered_views_remain_live_through_copy_and_commit(self):
        layout, topology = fixture(device_state_units=("matrix/0",))
        for rank in range(4):
            graph, _ = rank_graph(layout, topology, rank, window=2, concurrent=False)
            execution = graph.execution_plan()
            for group in layout.optimizer_plan.microgroups:
                prefix = f"step0/optimizer_task/{group.id}"
                computed, copied = prefix + "/compute", prefix + "/copy"
                self.assertIn(computed, graph.tasks[copied].dependencies)
                self.assertIn(prefix + "/scatter", graph.tasks[copied].dependencies)
                applier = graph.tasks.get(prefix + "/device_apply")
                if applier is not None:
                    self.assertIn(copied, applier.dependencies)
                self.assertIn(copied, graph.tasks[prefix + "/retire"].dependencies)
                self.assertGreaterEqual(execution.consumer_counts[computed], 2)
                self.assertGreaterEqual(execution.consumer_counts[copied], 2 if applier is not None else 1)

    def test_gathering_all_groups_before_scattering_would_deadlock_a_single_slot(self):
        layout, topology = fixture()
        count = len(layout.buckets)
        wrong = ([(group, "gather") for group in layout.optimizer_plan.microgroups]
                 + [(group, "scatter") for group in layout.optimizer_plan.microgroups])
        orders = {f"reduce/{bucket.id}": index for index, bucket in enumerate(layout.buckets)}
        orders["statistics"] = count
        orders.update({collective_token(group, phase): count + 1 + index
                       for index, (group, phase) in enumerate(wrong)})
        orders.update({f"publish/{bucket.id}": count + 1 + len(wrong) + index
                       for index, bucket in enumerate(layout.buckets)})
        with self.assertRaisesRegex(ValueError, "cycle"):
            rank_graph(layout, topology, 0, window=1, concurrent=False, orders=orders)

    def test_joint_schedule_projects_the_same_bounded_lookahead_before_publications(self):
        layout, topology = fixture(multiple_groups=True)
        metadata = PipelineGraphBuilder(topology, 0, (),
            SimpleNamespace(groups=SimpleNamespace(parallel=topology, rank=0))).build(2,
                StageCallbacks(lambda *_: None, lambda *_: None), input_fn=lambda _: None,
                loss_grad_fn=lambda *_: None, synchronize_step=False)
        for window in (1, 2, 3):
            joint = plan_joint_communication(topology, metadata, layout.placements, microbatches=2,
                parameter_order=layout.parameter_order, buckets=layout.buckets,
                optimizer_plan=layout.optimizer_plan, optimizer_window=window)
            expected = tuple(collective_token(group, phase) for group, phase in collective_schedule(layout.optimizer_plan, window))
            actual = tuple(token for token in joint.communication_nodes if token.startswith("optimizer_task/"))
            self.assertEqual(actual, expected)
            self.assertLess(max(joint.update_orders[token] for token in expected),
                            min(joint.update_orders[f"publish/{bucket.id}"] for bucket in layout.buckets))
            for concurrent in (False, True):
                descriptions, manifests = {}, {}
                for rank in range(4):
                    graph, updates = rank_graph(layout, topology, rank, window=window, concurrent=concurrent,
                                                orders=joint.update_orders)
                    descriptions[rank], manifests[rank] = describe_rank_graph(graph), updates.manifest
                validate_joint_graphs(topology, descriptions, manifests)


if __name__ == "__main__":
    unittest.main()
