"""Shard communication preflight and plan inspection without a tensor library."""
from dataclasses import replace
import unittest

from tierweave.compiler import (
    certify_distributed_graphs, describe_execution_plan, describe_rank_graph, validate_joint_graphs,
)
from tierweave.core import (
    CommunicationCall, GroupSpec, Lane, ParallelMesh, SchedulingPolicy, Task, TaskGraph,
    validate_manifests,
)


RS = CommunicationCall(0, "world", "reduce_scatter", (4, 3), "float32",
                       output_shape=(2, 3), rank_order=(0, 1), reduction="sum")
AG = CommunicationCall(1, "world", "all_gather_into_tensor", (2, 3), "float32",
                       output_shape=(4, 3), rank_order=(0, 1))


def unavailable(context):
    raise AssertionError("Manifest validation must not run actions")


def graph_for(*calls, reserve=0):
    resources = {"communication_temporary_bytes": reserve} if reserve else {}
    graph = TaskGraph(scheduling=SchedulingPolicy(resources, max_in_flight=8))
    for call in calls:
        lane = Lane.CPU_COMM if call.domain == "cpu" else Lane.COMM
        graph.add(Task(call.operation, lane, unavailable, communication_order=call.order,
                       communication_queue=call.communication_queue,
                       resources=resources if call.operation == "reduce_scatter" else {}))
    return graph


class ShardCollectiveManifestTests(unittest.TestCase):
    def test_shapes_are_positive_equal_slices_on_dimension_zero(self):
        for call in (AG, RS):
            for change in ({"shape": ()}, {"output_shape": None}, {"output_shape": ()},
                           {"shape": (0, 3), "output_shape": (0, 3)},
                           {"output_shape": (1, 3)}, {"output_shape": (True, 3)},
                           {"output_shape": (3, 4) if call is AG else (3, 2)},
                           {"rank_order": None}, {"rank_order": ()}, {"rank_order": (1, 1)},
                           {"rank_order": (False, 1)}, {"rank_order": (0, -1)},
                           {"input_splits": (1, 1)}, {"output_splits": (1, 1)},
                           {"root": 0}, {"peer": 1}, {"domain": "cpu", "communication_queue": "world"}):
                with self.subTest(op=call.operation, change=change), self.assertRaises(ValueError):
                    replace(call, **change)
            single = replace(call, shape=(5,), output_shape=[5], rank_order=[0])
            self.assertEqual((single.output_shape, single.rank_order), ((5,), (0,)))
            validate_manifests(ParallelMesh(1, 1).groups(), {0: (single,)})

    def test_only_reduce_scatter_accepts_sum_and_temporary_storage(self):
        for reduction in (None, "avg", "max"):
            with self.assertRaisesRegex(ValueError, "sum"):
                replace(RS, reduction=reduction)
        for budget in (-1, True, 1.0):
            with self.assertRaisesRegex(ValueError, "temporary_bytes"):
                replace(RS, temporary_bytes=budget)
        for change in ({"reduction": "sum"}, {"temporary_bytes": 1}):
            with self.assertRaises(ValueError):
                replace(AG, **change)
        legacy = CommunicationCall(0, "world", "all_reduce_sum", (2,), "float32")
        for change in ({"output_shape": (2,)}, {"rank_order": (0, 1)},
                       {"reduction": "sum"}, {"temporary_bytes": 1}):
            with self.assertRaisesRegex(ValueError, "shard"):
                replace(legacy, **change)

    def test_all_participants_must_use_the_actual_global_group_order(self):
        mesh = ParallelMesh(4, 1, extra_groups=(GroupSpec("transfer", "custom", (1, 3)),))
        for order in ((1, 3), (3, 1), (0, 1)):
            calls = tuple(replace(call, group="transfer", rank_order=order) for call in (RS, AG))
            manifests = {0: (), 1: calls, 2: (), 3: calls}
            if order == (1, 3):
                validate_manifests(mesh.groups(), manifests)
            else:
                with self.assertRaisesRegex(ValueError, "rank_order"):
                    validate_manifests(mesh.groups(), manifests)

    def test_cross_rank_metadata_mismatches_fail_preflight(self):
        groups = ParallelMesh(2, 1).groups()
        for change in ({"shape": (6, 3), "output_shape": (3, 3)}, {"dtype": "float16"},
                       {"temporary_bytes": 48}, {"domain": "cpu"}, {"communication_queue": "world"},
                       {"order": 2}, {"rank_order": (1, 0)}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_manifests(groups, {0: (RS,), 1: (replace(RS, **change),)})
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            validate_manifests(groups, {0: (AG, RS), 1: (RS, AG)})

    def test_disjoint_groups_can_share_matching_joint_ordinals(self):
        mesh = ParallelMesh(4, 1, extra_groups=(
            GroupSpec("left", "custom", (0, 2)), GroupSpec("right", "custom", (1, 3)),
        ))
        manifests = {}
        for group in mesh.extra_groups:
            calls = tuple(replace(call, group=group.name, rank_order=group.ranks) for call in (RS, AG))
            for rank in group.ranks:
                manifests[rank] = calls
        graphs = {rank: graph_for(*calls, reserve=48) for rank, calls in manifests.items()}
        certify_distributed_graphs(mesh, graphs, manifests)
        for rank in (1, 3):
            rs, ag = manifests[rank]
            manifests[rank] = (replace(rs, temporary_bytes=48), ag)
        with self.assertRaisesRegex(ValueError, "Joint ordinals"):
            certify_distributed_graphs(mesh, graphs, manifests)

    def test_scratch_is_reserved_by_the_reduce_scatter_task_on_every_rank(self):
        mesh = ParallelMesh(2, 1)
        for domain in ("cpu", "device"):
            rs = replace(RS, temporary_bytes=48, domain=domain)
            manifests = {0: (rs, AG), 1: (rs, AG)}
            for reserve in (0, 47, 48, 64):
                graphs = {0: graph_for(rs, AG, reserve=48), 1: graph_for(rs, AG, reserve=reserve)}
                for scheduled in (True, False):
                    with self.subTest(domain=domain, reserve=reserve, scheduled=scheduled):
                        if not scheduled:
                            for graph in graphs.values():
                                graph.scheduling = None
                        if reserve < 48:
                            with self.assertRaisesRegex(ValueError, "communication_temporary_bytes"):
                                certify_distributed_graphs(mesh, graphs, manifests)
                        else:
                            certify_distributed_graphs(mesh, graphs, manifests)

    def test_rank_description_carries_all_tasks_reserving_communication_scratch(self):
        mesh = ParallelMesh(2, 1)
        rs = replace(RS, temporary_bytes=48)
        graph = graph_for(rs, AG, reserve=48)
        graph.add(Task("other", Lane.CPU, unavailable, resources={"communication_temporary_bytes": 64}))
        graph.scheduling = SchedulingPolicy({"communication_temporary_bytes": 64})
        description = describe_rank_graph(graph)
        self.assertEqual(description.communication_temporary_bytes, {RS.operation: 48, "other": 64})
        smaller = replace(description, scheduling=((("communication_temporary_bytes", 48),), 8))
        with self.assertRaisesRegex(ValueError, "capacity"):
            validate_joint_graphs(mesh, {0: description, 1: smaller}, {0: (rs, AG), 1: (rs, AG)})

    def test_host_scatter_cannot_block_a_producer_needed_for_remote_progress(self):
        mesh = ParallelMesh(2, 1, extra_groups=(GroupSpec("ag", "custom", (0, 1)),))
        calls = (replace(RS, domain="cpu", temporary_bytes=48), replace(AG, group="ag"))
        manifests = {0: calls, 1: calls}
        scratch = {"communication_temporary_bytes": 48}
        graphs = {0: TaskGraph(), 1: TaskGraph()}
        graphs[0].add(Task("produce", Lane.CPU, unavailable, resources=scratch))
        for rank, graph in graphs.items():
            graph.add(Task("host", Lane.CPU_COMM, unavailable, communication_order=0, resources=scratch,
                           priority=10, dependencies=("gather",) if rank else ()))
            graph.add(Task("gather", Lane.COMM, unavailable, communication_order=1,
                           dependencies=() if rank else ("produce",)))
        graphs[1].validate()
        with self.assertRaisesRegex(ValueError, "SchedulingPolicy"):
            graphs[0].validate()

        # With one slot rank 0 issues the scatter first. Rank 1 cannot join
        # until the gather completes, which needs rank 0's blocked producer.
        graphs[0].scheduling = SchedulingPolicy(scratch)
        with self.assertRaisesRegex(ValueError, "cycle"):
            certify_distributed_graphs(mesh, graphs, manifests)
        graphs[0].scheduling = SchedulingPolicy({"communication_temporary_bytes": 96})
        certify_distributed_graphs(mesh, graphs, manifests)
        descriptions = {rank: describe_rank_graph(graph) for rank, graph in graphs.items()}
        descriptions[0] = replace(descriptions[0], scheduling=None)
        with self.assertRaisesRegex(ValueError, "SchedulingPolicy"):
            validate_joint_graphs(mesh, descriptions, manifests)

    def test_cross_domain_scratch_waits_enter_joint_cycle_detection(self):
        mesh = ParallelMesh(2, 1, extra_groups=(GroupSpec("transfer", "custom", (0, 1)),))
        calls = (replace(RS, group="transfer", temporary_bytes=48),
                 replace(RS, order=1, domain="cpu", temporary_bytes=48))
        manifests = {0: calls, 1: calls}
        scratch = {"communication_temporary_bytes": 48}
        graphs = {}
        for rank in (0, 1):
            graph = TaskGraph()
            graph.add(Task("device", Lane.COMM, unavailable, communication_order=0,
                           resources=scratch, priority=1 - rank))
            graph.add(Task("host", Lane.CPU_COMM, unavailable, communication_order=1,
                           resources=scratch, priority=rank))
            with self.assertRaisesRegex(ValueError, "SchedulingPolicy"):
                graph.validate()
            graph.scheduling = SchedulingPolicy(scratch)
            graphs[rank] = graph

        # Opposite priorities give each rank a different blocking collective
        # while the other local collective waits for the same scratch space.
        with self.assertRaisesRegex(ValueError, "cycle"):
            certify_distributed_graphs(mesh, graphs, manifests)
        certify_distributed_graphs(mesh, {0: graphs[0], 1: graphs[0]}, manifests)
        for graph in graphs.values():
            graph.scheduling = SchedulingPolicy({"communication_temporary_bytes": 96})
            self.assertEqual(graph.effective_dependencies(), {"device": (), "host": ()})
        certify_distributed_graphs(mesh, graphs, manifests)
        descriptions = {rank: describe_rank_graph(graph) for rank, graph in graphs.items()}
        descriptions[0] = replace(descriptions[0], scheduling=None)
        with self.assertRaisesRegex(ValueError, "SchedulingPolicy"):
            validate_joint_graphs(mesh, descriptions, manifests)

    def test_queued_device_and_host_calls_keep_completion_edges(self):
        mesh = ParallelMesh(2, 1)
        for options in ({"communication_queue": "world"}, {"domain": "cpu"}):
            calls = tuple(replace(call, **options) for call in (RS, AG))
            graphs = {rank: graph_for(*calls) for rank in (0, 1)}
            for graph in graphs.values():
                graph.add(Task("reuse", Lane.CPU, unavailable, (AG.operation,)))
            certified = certify_distributed_graphs(mesh, graphs, {0: calls, 1: calls})
            dependencies = certified[0].effective_dependencies()
            self.assertIn(RS.operation, dependencies[AG.operation])
            self.assertIn(AG.operation, dependencies["reuse"])
            with self.assertRaisesRegex(ValueError, "queue differs|domain differs"):
                certify_distributed_graphs(mesh, graphs, {0: (RS, AG), 1: (RS, AG)})

    def test_joint_completion_cycle_is_rejected_even_if_each_local_graph_is_acyclic(self):
        calls = (replace(RS, domain="cpu"), replace(AG, communication_queue="world"))
        graphs = {rank: graph_for(*calls) for rank in (0, 1)}
        for rank, graph in graphs.items():
            before, after = calls[rank].operation, calls[1 - rank].operation
            graph.add(Task("reuse", Lane.CPU, unavailable, (before,)))
            graph.tasks[after] = replace(graph.tasks[after], dependencies=("reuse",))
            graph.validate()
        with self.assertRaisesRegex(ValueError, "cycle"):
            certify_distributed_graphs(ParallelMesh(2, 1), graphs, {0: calls, 1: calls})

    def test_preview_covers_shard_metadata_and_preserves_legacy_fields(self):
        legacy = CommunicationCall(2, "world", "all_reduce_sum", (1,), "float32")
        graph = graph_for(RS, AG, legacy, reserve=48)
        preview = describe_execution_plan({0: graph}, manifests={0: (RS, AG, legacy)})
        rs, ag, regular = preview.to_dict()["ranks"][0]["manifest"]
        self.assertEqual((rs["output_shape"], rs["rank_order"], rs["reduction"], rs["temporary_bytes"]),
                         ([2, 3], [0, 1], "sum", 0))
        self.assertEqual((ag["output_shape"], ag["reduction"]), ([4, 3], None))
        self.assertTrue({"output_shape", "rank_order", "reduction", "temporary_bytes"}.isdisjoint(regular))
        changed = (replace(RS, temporary_bytes=48), AG, legacy)
        self.assertNotEqual(preview.plan_id, describe_execution_plan({0: graph}, manifests={0: changed}).plan_id)
        with self.assertRaisesRegex(ValueError, "communication_temporary_bytes"):
            describe_execution_plan({0: graph_for(RS, AG, legacy)}, manifests={0: changed})


if __name__ == "__main__":
    unittest.main()
