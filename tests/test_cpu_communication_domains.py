"""Regression definitions for independent host and device communication queues.

These tests use metadata only. They do not initialize distributed backends.
"""
from __future__ import annotations

import unittest

from tierweave.compiler.validation import describe_rank_graph, validate_joint_graphs
from tierweave.core.communication import CommunicationCall, ParallelMesh
from tierweave.core.graph import Lane, Task, TaskGraph
from tierweave.core.fused import SchedulingPolicy
from tierweave.benchmarking.simulation import simulate


def _nothing(context):
    return None


class CPUCommunicationDomainsTest(unittest.TestCase):
    def test_cpu_reduction_can_wait_for_later_device_ordinal(self):
        mesh = ParallelMesh(nodes=2, gpus_per_node=1)
        graphs, manifests = {}, {}
        for rank in range(2):
            graph = TaskGraph()
            graph.add(Task("pp", Lane.COMM, _nothing, communication_order=1))
            graph.add(Task("dp", Lane.CPU_COMM, _nothing, ("pp",), communication_order=0))
            graph.validate()
            self.assertEqual(graph.communication_sequences(), {"device": ("pp",), "cpu": ("dp",)})
            self.assertEqual(graph.launch_dependencies()["pp"], ())
            self.assertEqual(graph.effective_dependencies()["pp"], ())
            graphs[rank] = describe_rank_graph(graph)
            manifests[rank] = (
                CommunicationCall(0, "world", "reduce", (8,), "float32", root=0, domain="cpu"),
                CommunicationCall(1, "world", "send" if rank == 0 else "recv", (8,),
                                  "bfloat16", peer=1 - rank),
            )
        validate_joint_graphs(mesh, graphs, manifests)

    def test_same_domain_collectives_remain_completion_ordered(self):
        graph = TaskGraph()
        graph.add(Task("first", Lane.CPU_COMM, _nothing, communication_order=0))
        graph.add(Task("second", Lane.CPU_COMM, _nothing, communication_order=2))
        graph.add(Task("device", Lane.COMM, _nothing, communication_order=1))
        self.assertEqual(graph.effective_dependencies()["second"], ("first",))
        self.assertEqual(graph.effective_dependencies()["device"], ())
        self.assertEqual(graph.launch_dependencies()["second"], ("first",))

    def test_manifest_cannot_misdeclare_a_host_task_as_device(self):
        mesh = ParallelMesh(nodes=1, gpus_per_node=1)
        graph = TaskGraph()
        graph.add(Task("dp", Lane.CPU_COMM, _nothing, communication_order=0))
        with self.assertRaisesRegex(ValueError, "domain"):
            validate_joint_graphs(mesh, {0: describe_rank_graph(graph)}, {
                0: (CommunicationCall(0, "world", "reduce", (8,), "float32", root=0),),
            })

    def test_cpu_domain_rejects_undeclared_p2p_protocol(self):
        with self.assertRaisesRegex(ValueError, "CPU communication"):
            CommunicationCall(0, "world", "send", (8,), "float32", peer=1, domain="cpu")

    def test_host_wait_does_not_consume_the_only_ordinary_admission_slot(self):
        graph = TaskGraph(scheduling=SchedulingPolicy(max_in_flight=1))
        graph.add(Task("a.host", Lane.CPU_COMM, _nothing, estimated_seconds=2, communication_order=0))
        graph.add(Task("b.device", Lane.COMM, _nothing, estimated_seconds=1, communication_order=1))
        self.assertEqual(graph.effective_dependencies()["b.device"], ())
        self.assertEqual(simulate(graph).makespan, 2)

    def test_explicit_shared_resource_still_limits_both_domains(self):
        graph = TaskGraph(scheduling=SchedulingPolicy({"nic": 1}, max_in_flight=1))
        graph.add(Task("a.host", Lane.CPU_COMM, _nothing, resources={"nic": 1}, communication_order=0))
        graph.add(Task("b.device", Lane.COMM, _nothing, resources={"nic": 1}, communication_order=1))
        self.assertIn("a.host", graph.effective_dependencies()["b.device"])


if __name__ == "__main__":
    unittest.main()
