"""Fused preview/profile contracts; definitions for external execution only."""
from dataclasses import replace
import pickle
import unittest

from tierweave.compiler import certify_distributed_graphs, describe_execution_plan, describe_rank_graph
from tierweave.core import (
    CommunicationCall, FusedOpContract, Lane, ParallelMesh, SchedulingPolicy, Task, TaskGraph,
)
from tierweave.benchmarking import MeasurementSource, ProfileDatabase, ProfileKey


def unavailable(context):
    raise AssertionError("Metadata inspection must not execute kernels")


def fixture(*, signature="float32[4]", domain="test.v1", capacity=2, ordering="launch"):
    contract = FusedOpContract("test.reduce.v1", "world", signature, ordering=ordering,
                               launch_domain=domain if ordering == "launch" else None)
    graph = TaskGraph(scheduling=SchedulingPolicy({"nic": capacity}, max_in_flight=4))
    for ordinal, lane in enumerate((Lane.COMPUTE, Lane.AUX_COMPUTE)):
        graph.add(Task(f"task{ordinal}", lane, unavailable, resources={"nic": 1},
                       communication_order=ordinal, fused=contract, estimated_seconds=ordinal + 2))
    calls = tuple(CommunicationCall(ordinal, "world", "fused", (), "fused", fused=contract)
                  for ordinal in (0, 1))
    return graph, calls


class FusedPreviewTests(unittest.TestCase):
    def preview(self, **options):
        graph, calls = fixture(**options)
        return describe_execution_plan({0: graph}, mesh=ParallelMesh(1, 1), manifests={0: calls})

    def test_preview_distinguishes_launch_edges_and_includes_full_contract(self):
        document = self.preview().to_dict()
        rank = document["ranks"][0]
        second = rank["tasks"][1]
        self.assertEqual(second["launch_dependencies"], ["task0"])
        self.assertEqual(second["effective_dependencies"], [])
        self.assertEqual(second["fused"]["launch_domain"], "test.v1")
        self.assertEqual(rank["manifest"][1]["fused"], second["fused"])
        self.assertEqual(rank["scheduling"]["capacities"], {"nic": 2})
        self.assertNotIn("cpu", rank["scheduling"]["fifo_lanes"])
        self.assertIn("cpu_comm", rank["scheduling"]["fifo_lanes"])
        self.assertEqual(rank["scheduling"]["cpu_execution"],
                         "bounded_worker_pool_with_explicit_dependencies")
        self.assertEqual(rank["critical_path_estimate"]["seconds"], 3)
        self.assertEqual(document["validation"]["fused_kernel_semantics"], "declared_not_verified")
        self.assertEqual(document["validation"]["fused_backend_support"], "not_probed")

    def test_signature_domain_ordering_and_admission_change_plan_identity(self):
        baseline = self.preview().plan_id
        for values in ({"signature": "float16[4]"}, {"domain": "other.v1"},
                       {"capacity": 1}, {"ordering": "completion"}):
            with self.subTest(values=values):
                self.assertNotEqual(self.preview(**values).plan_id, baseline)

    def test_matching_local_fused_manifests_do_not_require_a_mesh(self):
        graph, calls = fixture()
        document = describe_execution_plan({0: graph}, manifests={0: calls}).to_dict()
        self.assertEqual(document["validation"]["manifest_task_orders"], "passed")
        self.assertEqual(document["validation"]["joint_graphs"], "not_checked")
        rank = document["ranks"][0]
        self.assertEqual(rank["tasks"][0]["fused"], rank["manifest"][0]["fused"])

    def test_fused_contract_mismatches_are_rejected_without_a_mesh(self):
        graph, calls = fixture()
        for changes in ({"protocol": "another.reduce.v1"}, {"signature": "float16[4]"},
                        {"group": "another_group"}, {"launch_domain": "another.domain"},
                        {"ordering": "completion", "launch_domain": None}):
            with self.subTest(changes=changes):
                changed_contract = replace(calls[0].fused, **changes)
                changed_call = replace(calls[0], group=changed_contract.group, fused=changed_contract)
                with self.assertRaisesRegex(ValueError, "fused contract differs"):
                    describe_execution_plan({0: graph}, manifests={0: (changed_call, calls[1])})

    def test_fused_and_primitive_mismatches_are_rejected_without_a_mesh(self):
        graph, calls = fixture()
        primitive = CommunicationCall(0, "world", "all_reduce_sum", (4,), "float32")
        with self.assertRaisesRegex(ValueError, "fused contract differs"):
            describe_execution_plan({0: graph}, manifests={0: (primitive, calls[1])})
        legacy = TaskGraph()
        legacy.add(Task("primitive", Lane.COMM, unavailable, communication_order=0))
        with self.assertRaisesRegex(ValueError, "fused contract differs"):
            describe_execution_plan({0: legacy}, manifests={0: (calls[0],)})

    def test_estimates_include_declared_lane_and_admission_barriers(self):
        for mode in ("admission", "lane"):
            with self.subTest(mode=mode):
                graph, calls = fixture(capacity=1 if mode == "admission" else 2)
                if mode == "lane":
                    graph.tasks["task1"] = replace(graph.tasks["task1"], lane=Lane.COMPUTE)
                document = describe_execution_plan({0: graph}, manifests={0: calls}).to_dict()
                self.assertEqual(document["ranks"][0]["critical_path_estimate"]["seconds"], 5)
                policy = document["estimate_policy"]
                self.assertIn("declared_lane_fifo", policy["critical_path_includes"])
                self.assertIn("declared_admission_barriers", policy["critical_path_includes"])
                self.assertIn("dynamic_resource_contention", policy["critical_path_excludes"])
                self.assertIn("cpu_worker_queueing", policy["critical_path_excludes"])
                self.assertNotIn("lane_serialization", policy["critical_path_excludes"])

    def test_independent_cpu_costs_have_no_implicit_serial_critical_path(self):
        graph = TaskGraph(scheduling=SchedulingPolicy(max_in_flight=2))
        graph.add(Task("stage_a", Lane.CPU, unavailable, estimated_seconds=2))
        graph.add(Task("stage_b", Lane.CPU, unavailable, estimated_seconds=3))
        rank = describe_execution_plan({0: graph}).to_dict()["ranks"][0]
        self.assertEqual(rank["critical_path_estimate"]["seconds"], 3)
        self.assertTrue(all(task["effective_dependencies"] == [] for task in rank["tasks"]))

    def test_control_description_is_pickle_friendly_and_preserves_contract(self):
        graph, _ = fixture()
        description = describe_rank_graph(graph)
        self.assertEqual(pickle.loads(pickle.dumps(description)), description)

    def test_profile_attachment_preserves_policy_and_requires_recertification(self):
        graph, calls = fixture()
        mesh = ParallelMesh(1, 1)
        graph = certify_distributed_graphs(mesh, {0: graph}, {0: calls})[0]
        database = ProfileDatabase()
        key = ProfileKey("test.fused")
        database.record(key, seconds=0.25, source=MeasurementSource.CUDA_EVENT)
        updated = database.attach_estimates(graph, {"task0": key}, source=MeasurementSource.CUDA_EVENT)
        self.assertEqual(updated.tasks["task0"], replace(graph.tasks["task0"], estimated_seconds=0.25))
        self.assertIs(updated.scheduling, graph.scheduling)
        self.assertIsNone(updated.fused_certificate)
        self.assertIsNotNone(graph.fused_certificate)

    def test_malformed_fused_manifest_cannot_hide_a_primitive(self):
        graph, calls = fixture()
        contract = graph.tasks["task0"].fused
        for changes in ({"group": "different"}, {"shape": (4,)}, {"dtype": "float32"},
                        {"root": 0}, {"peer": 0}, {"input_splits": (4,)}, {"fused": None}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(calls[0], **changes)
        with self.assertRaisesRegex(ValueError, "Only fused"):
            CommunicationCall(0, "world", "all_reduce_sum", (4,), "float32", fused=contract)


if __name__ == "__main__":
    unittest.main()
