"""Queue ordering and distributed certificates without executing communication."""
from dataclasses import replace
import pickle
import unittest

from tierweave.compiler import (
    certify_distributed_graphs, describe_execution_plan, describe_rank_graph, validate_joint_graphs,
)
from tierweave.core import (
    CommunicationCall, FusedOpContract, GroupSpec, Lane, ParallelMesh, SchedulingPolicy,
    Task, TaskGraph, ordered_completion_predecessors, validate_manifests,
)
from tierweave.benchmarking import simulate


def unavailable(ctx):
    raise AssertionError("Metadata checks must not execute actions")


def task(name, ordinal, queue, **kwargs):
    return Task(name, Lane.COMM, unavailable, communication_order=ordinal,
                communication_queue=queue, **kwargs)


def fixture(*, concurrent=True):
    mesh = ParallelMesh(2, 1, extra_groups=(
        GroupSpec("left", "custom", (0, 1)), GroupSpec("right", "custom", (0, 1)),
    ))
    graphs, manifests = {}, {}
    for rank in range(2):
        graph = TaskGraph(scheduling=SchedulingPolicy(max_in_flight=8),
                          communication_concurrency=concurrent)
        graph.add(task("a", 0, "left", estimated_seconds=2))
        graph.add(task("b", 1, "right", estimated_seconds=3))
        graph.add(task("c", 2, "left", estimated_seconds=1))
        graphs[rank] = graph
        manifests[rank] = tuple(CommunicationCall(
            ordinal, queue, "all_reduce_sum", (4,), "float32", communication_queue=queue,
        ) for ordinal, queue in enumerate(("left", "right", "left")))
    return mesh, graphs, manifests


class CommunicationQueueTests(unittest.TestCase):
    def test_queue_regions_keep_fifo_and_drain_every_tail_at_boundaries(self):
        queues = (None, "a", "b", "a", None, "b", "a")
        self.assertEqual(ordered_completion_predecessors((None,) * 7, queues),
                         ((), (0,), (0,), (1,), (2, 3), (4,), (4,)))
        self.assertEqual(ordered_completion_predecessors((None,) * 7, queues, concurrent=False),
                         ((), (0,), (1,), (2,), (3,), (4,), (5,)))

    def test_fused_regions_keep_their_own_contract_and_drain_ordinary_queues(self):
        fused = FusedOpContract("test.v1", "world", "fp32", ordering="launch", launch_domain="domain")
        self.assertEqual(ordered_completion_predecessors(
            (None, None, fused, fused, None, None), ("a", "b", None, None, "a", "b")),
            ((), (), (0, 1), (0, 1), (2, 3), (2, 3)))
        self.assertEqual(ordered_completion_predecessors((fused, fused), concurrent=False), ((), ()))

    def test_default_allows_cross_queue_overlap_but_keeps_global_launch_order(self):
        _, graphs, _ = fixture()
        graph = graphs[0]
        self.assertTrue(graph.communication_concurrency)
        self.assertEqual(graph.effective_dependencies(), {"a": (), "b": (), "c": ("a",)})
        self.assertEqual(graph.launch_dependencies(), {"a": (), "b": ("a",), "c": ("b",)})
        self.assertEqual(graph.critical_paths(), {"c": 1, "b": 3, "a": 3})

    def test_serial_fallback_changes_execution_signature_and_actual_dependencies(self):
        _, graphs, _ = fixture()
        graph = graphs[0]
        serial = graph.copy()
        serial.communication_concurrency = False
        self.assertNotEqual(graph.execution_signature(), serial.execution_signature())
        self.assertEqual(serial.effective_dependencies(), {"a": (), "b": ("a",), "c": ("b",)})
        self.assertFalse(serial.copy().communication_concurrency)
        self.assertEqual(serial.critical_paths()["a"], 6)

    def test_simulation_preserves_effective_physical_queue_identity(self):
        _, graphs, _ = fixture()
        graph = graphs[0]
        parallel = simulate(graph)
        self.assertEqual(parallel.makespan, 3)
        spans = {span.task_id: span for span in parallel.spans}
        self.assertEqual((spans["a"].start, spans["b"].start, spans["c"].start), (0, 0, 2))
        self.assertEqual(spans["b"].communication_queue, "right")
        graph.communication_concurrency = False
        serial = simulate(graph)
        self.assertEqual(serial.makespan, 6)
        self.assertTrue(all(span.communication_queue is None for span in serial.spans))

    def test_real_data_dependencies_and_capacity_limits_still_wait_for_completion(self):
        for capacity in (False, True):
            _, graphs, _ = fixture()
            graph = graphs[0]
            if capacity:
                graph.scheduling = SchedulingPolicy(max_in_flight=1)
            else:
                graph.tasks["b"] = replace(graph.tasks["b"], dependencies=("a",))
            self.assertIn("a", graph.effective_dependencies()["b"])

    def test_queue_annotations_are_restricted_to_ordinary_device_communication(self):
        for change in ({"lane": Lane.CPU_COMM}, {"lane": Lane.COMPUTE},
                       {"communication_order": None}, {"communication_queue": ""},
                       {"communication_queue": 1},
                       {"fused": FusedOpContract("test.v1", "world", "fp32")}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(task("a", 0, "world"), **change)
        call = CommunicationCall(0, "world", "all_reduce_sum", (4,), "float32",
                                 communication_queue="world")
        for change in ({"communication_queue": "different"}, {"domain": "cpu"},
                       {"communication_queue": ""}, {"communication_queue": 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(call, **change)
        for value in (None, 1, "auto"):
            with self.assertRaises(TypeError):
                TaskGraph(communication_concurrency=value)
        with self.assertRaises(ValueError):
            ordered_completion_predecessors((None,), ())

    def test_joint_certificates_cover_queues_and_negotiated_mode(self):
        for concurrent in (False, True):
            with self.subTest(concurrent=concurrent):
                mesh, graphs, manifests = fixture(concurrent=concurrent)
                certified = certify_distributed_graphs(mesh, graphs, manifests)
                description = describe_rank_graph(certified[0])
                self.assertEqual(description.communication_queues, {"a": "left", "b": "right", "c": "left"})
                self.assertEqual(description.communication_concurrency, concurrent)
                self.assertEqual(pickle.loads(pickle.dumps(description)), description)
                graph = certified[0]
                self.assertEqual(graph.fused_certificate, graph.execution_signature())
                graph.tasks["b"] = replace(graph.tasks["b"], communication_queue="left")
                self.assertNotEqual(graph.fused_certificate, graph.execution_signature())

    def test_rank_local_mode_or_queue_changes_are_rejected(self):
        mesh, graphs, manifests = fixture()
        descriptions = {rank: describe_rank_graph(graph) for rank, graph in graphs.items()}
        different = dict(descriptions)
        different[1] = replace(different[1], communication_concurrency=False)
        with self.assertRaisesRegex(ValueError, "agree.*concurrency"):
            validate_joint_graphs(mesh, different, manifests)
        different[1] = replace(descriptions[1], communication_queues={"a": "left", "b": "left", "c": "left"})
        with self.assertRaisesRegex(ValueError, "queue differs"):
            validate_joint_graphs(mesh, different, manifests)
        changed = dict(manifests)
        changed[1] = (replace(manifests[1][0], communication_queue=None), *manifests[1][1:])
        with self.assertRaisesRegex(ValueError, "signature/order mismatch"):
            validate_manifests(mesh.groups(), changed)

    def test_concurrent_certification_requires_physical_admission_limits(self):
        mesh, graphs, manifests = fixture()
        for graph in graphs.values():
            graph.scheduling = None
        with self.assertRaisesRegex(ValueError, "certified scheduling limits"):
            certify_distributed_graphs(mesh, graphs, manifests)
        for graph in graphs.values():
            graph.communication_concurrency = False
        certify_distributed_graphs(mesh, graphs, manifests)

    def test_real_compute_cycle_still_fails_for_queued_calls(self):
        mesh, graphs, manifests = fixture()
        descriptions = {rank: describe_rank_graph(graph) for rank, graph in graphs.items()}
        descriptions[1] = replace(descriptions[1], dependencies={"a": ("compute",),
                                                                 "compute": ("b",), "b": (), "c": ("a",)})
        with self.assertRaisesRegex(ValueError, "cycle"):
            validate_joint_graphs(mesh, descriptions, manifests)

    def test_cross_rank_cycle_through_independent_cpu_domain_is_rejected(self):
        mesh, _, _ = fixture()
        graphs, manifests = {}, {}
        for rank in range(2):
            graph = TaskGraph(scheduling=SchedulingPolicy(max_in_flight=8))
            graph.add(task("device", 0, "left", dependencies=("compute",) if rank == 0 else ()))
            graph.add(Task("host", Lane.CPU_COMM, unavailable, communication_order=1,
                           dependencies=("compute",) if rank == 1 else ()))
            graph.add(Task("compute", Lane.CPU, unavailable,
                           dependencies=("host" if rank == 0 else "device",)))
            # Each local graph is acyclic; merging collective completions is
            # what reveals rank 0's device -> host -> rank 1's device wait.
            graph.topological_order()
            graphs[rank] = graph
            manifests[rank] = (
                CommunicationCall(0, "left", "all_reduce_sum", (4,), "float32", communication_queue="left"),
                CommunicationCall(1, "right", "all_reduce_sum", (4,), "float32", domain="cpu"),
            )
        with self.assertRaisesRegex(ValueError, "cycle"):
            certify_distributed_graphs(mesh, graphs, manifests)

    def test_cross_rank_cycle_from_admission_limit_is_rejected(self):
        mesh, _, _ = fixture()
        for limit in (None, "in_flight", "resource"):
            graphs, manifests = {}, {}
            resources = {"workspace": 1} if limit == "resource" else {}
            for rank in range(2):
                graph = TaskGraph(scheduling=SchedulingPolicy(
                    capacities=resources, max_in_flight=1 if limit == "in_flight" else 8,
                ))
                graph.add(task("a_device", 0, "left", resources=resources,
                               dependencies=("host",) if rank == 0 else ()))
                graph.add(Task("host", Lane.CPU_COMM, unavailable, communication_order=1,
                               dependencies=("z_compute",) if rank == 1 else ()))
                if rank == 1:
                    graph.add(Task("z_compute", Lane.CPU, unavailable, resources=resources))
                graph.topological_order()
                graphs[rank] = graph
                manifests[rank] = (
                    CommunicationCall(0, "left", "all_reduce_sum", (4,), "float32", communication_queue="left"),
                    CommunicationCall(1, "right", "all_reduce_sum", (4,), "float32", domain="cpu"),
                )
            # At capacity one, rank 1 cannot start the CPU producer needed by
            # rank 0 until the collective waiting for rank 0 has completed.
            if limit is not None:
                self.assertIn("a_device", graphs[1].effective_dependencies()["z_compute"])
                with self.assertRaisesRegex(ValueError, "cycle"):
                    certify_distributed_graphs(mesh, graphs, manifests)
            else:
                certify_distributed_graphs(mesh, graphs, manifests)

    def test_p2p_queue_disagreement_cannot_pass_peer_matching(self):
        mesh = ParallelMesh(2, 1)
        manifests = {
            0: (CommunicationCall(0, "world", "send", (4,), "float32", peer=1, communication_queue="world"),),
            1: (CommunicationCall(0, "world", "recv", (4,), "float32", peer=0),),
        }
        with self.assertRaisesRegex(ValueError, "queue/domain mismatch"):
            validate_manifests(mesh.groups(), manifests)

    def test_preview_identifies_queues_mode_and_actual_waits(self):
        mesh, graphs, manifests = fixture()
        concurrent = describe_execution_plan(graphs, mesh=mesh, manifests=manifests)
        rank = concurrent.to_dict()["ranks"][0]
        self.assertTrue(rank["communication_concurrency"])
        self.assertEqual(rank["communication_queues"], ["left", "right"])
        self.assertEqual(rank["tasks"][1]["communication_queue"], "right")
        self.assertEqual(rank["tasks"][1]["effective_dependencies"], [])
        self.assertEqual(rank["scheduling"]["comm_fifo"], "per_queue")
        for graph in graphs.values():
            graph.communication_concurrency = False
        serial = describe_execution_plan(graphs, mesh=mesh, manifests=manifests)
        self.assertNotEqual(concurrent.plan_id, serial.plan_id)
        self.assertEqual(serial.to_dict()["ranks"][0]["tasks"][1]["effective_dependencies"], ["a"])
        changed = dict(manifests)
        changed[0] = (replace(manifests[0][0], communication_queue=None), *manifests[0][1:])
        with self.assertRaisesRegex(ValueError, "queue differs"):
            describe_execution_plan({0: graphs[0]}, manifests={0: changed[0]})


if __name__ == "__main__":
    unittest.main()
