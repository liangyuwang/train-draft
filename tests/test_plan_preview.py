"""Execution-plan preview contracts; definitions for later test execution."""
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import unittest

from tierweave.compiler import ExecutionPlanPreview, describe_execution_plan
from tierweave.core import CommunicationCall, Lane, P2PMessage, ParallelMesh, Task, TaskGraph


class ActionMustNotRun:
    def __call__(self, context):
        raise AssertionError("Preview must not run actions")

    def __repr__(self):
        raise AssertionError("Preview must not inspect action representations")


def independent_graph(*, reverse=False):
    tasks = [
        Task("a", Lane.COMPUTE, ActionMustNotRun(), estimated_seconds=0.2, resources={"gpu": 1}),
        Task("b", Lane.H2D, ActionMustNotRun(), estimated_seconds=0.1),
        Task("c", Lane.COMPUTE, ActionMustNotRun(), ("b", "a") if reverse else ("a", "b"),
             estimated_seconds=0.4),
    ]
    graph = TaskGraph()
    for task in reversed(tasks) if reverse else tasks:
        graph.add(task)
    return graph


def paired_graphs():
    mesh = ParallelMesh(2, 1, 2)
    group = mesh.group_for_rank("pp", 0).name
    graphs = {}
    manifests = {}
    for rank, operation, peer in ((0, "send", 1), (1, "recv", 0)):
        graph = TaskGraph()
        graph.add(Task(operation, Lane.COMM, ActionMustNotRun(), communication_order=7))
        graphs[rank] = graph
        manifests[rank] = (CommunicationCall(7, group, operation, (2, 3), "float32", peer=peer),)
    return mesh, graphs, manifests


class PlanPreviewTests(unittest.TestCase):
    def test_snapshot_is_canonical_and_excludes_action_identity(self):
        first = describe_execution_plan({2: independent_graph(), 0: independent_graph(reverse=True)},
                                        configuration={"z": 2, "a": 1}, metadata={"labels": ("x", "y")})
        second = describe_execution_plan({0: independent_graph(), 2: independent_graph(reverse=True)},
                                         configuration={"a": 1, "z": 2}, metadata={"labels": ["x", "y"]})
        self.assertIsInstance(first, ExecutionPlanPreview)
        self.assertEqual(first.plan_id, second.plan_id)
        self.assertEqual(first.to_json(), second.to_json())
        document = first.to_dict()
        self.assertEqual(document["schema_version"], 1)
        self.assertEqual([rank["rank"] for rank in document["ranks"]], [0, 2])
        self.assertEqual([task["id"] for task in document["ranks"][0]["tasks"]], ["a", "b", "c"])
        self.assertFalse(document["estimate_policy"]["plan_id_covers_action_semantics"])
        self.assertNotIn("action", document["ranks"][0]["tasks"][0])

    def test_identifier_is_sha256_of_payload_independent_of_formatting(self):
        preview = describe_execution_plan({0: independent_graph()})
        payload = preview.to_dict()
        plan_id = payload.pop("plan_id")
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        self.assertEqual(plan_id, hashlib.sha256(canonical.encode("utf-8")).hexdigest())
        self.assertEqual(json.loads(preview.to_json(indent=2)), preview.to_dict())
        self.assertEqual(len(preview.plan_id), 64)

    def test_task_configuration_and_metadata_changes_change_identifier(self):
        baseline = describe_execution_plan({0: independent_graph()}).plan_id
        for changes in ({"estimated_seconds": 0.3}, {"resources": {"gpu": 2}},
                        {"priority": 5}, {"lane": Lane.AUX_COMPUTE}):
            graph = independent_graph()
            graph.tasks["a"] = replace(graph.tasks["a"], **changes)
            with self.subTest(changes=changes):
                self.assertNotEqual(baseline, describe_execution_plan({0: graph}).plan_id)
        graph = independent_graph()
        graph.tasks["c"] = replace(graph.tasks["c"], dependencies=("a",))
        self.assertNotEqual(baseline, describe_execution_plan({0: graph}).plan_id)
        self.assertNotEqual(baseline, describe_execution_plan({0: independent_graph()},
                                                             configuration={"window": 1}).plan_id)
        self.assertNotEqual(baseline, describe_execution_plan({0: independent_graph()},
                                                             metadata={"placement": {"owner": 0}}).plan_id)

    def test_snapshot_is_isolated_from_graph_metadata_and_export_mutation(self):
        graph = independent_graph()
        metadata = {"placement": [{"rank": 0, "keys": ["a"]}]}
        configuration = {"windows": [1, 2]}
        preview = describe_execution_plan({0: graph}, metadata=metadata, configuration=configuration)
        serialized = preview.to_json()
        graph.add(Task("later", Lane.CPU, ActionMustNotRun()))
        graph.tasks["a"] = replace(graph.tasks["a"], estimated_seconds=99)
        metadata["placement"][0]["keys"].append("changed")
        configuration["windows"][0] = 9
        exported = preview.to_dict()
        exported["metadata"]["placement"][0]["rank"] = 99
        exported["ranks"][0]["tasks"].clear()
        self.assertEqual(preview.to_json(), serialized)
        with self.assertRaises(FrozenInstanceError):
            preview._document = {}
        with self.assertRaises(TypeError):
            preview._document["metadata"]["placement"][0]["rank"] = 99

    def test_dependency_and_timing_estimates_have_explicit_limits(self):
        graph = independent_graph()
        graph.add(Task("unknown", Lane.CPU, ActionMustNotRun(), ("c",)))
        document = describe_execution_plan({0: graph}).to_dict()
        rank = document["ranks"][0]
        self.assertEqual(rank["topological_order"], ["a", "b", "c", "unknown"])
        self.assertAlmostEqual(rank["critical_path_estimate"]["seconds"], 0.6)
        self.assertEqual(rank["critical_path_estimate"]["status"], "incomplete")
        self.assertEqual(rank["critical_path_estimate"]["unspecified_or_zero_tasks"], ["unknown"])
        unknown = next(task for task in rank["tasks"] if task["id"] == "unknown")
        self.assertEqual(unknown["estimated_seconds"], 0.0)
        self.assertEqual(unknown["duration_status"], "unspecified_or_zero")
        self.assertFalse(document["estimate_policy"]["performance_claim"])
        self.assertEqual(rank["counts"]["effective_edges"], 3)

    def test_effective_communication_dependencies_are_reported(self):
        graph = TaskGraph()
        graph.add(Task("later", Lane.COMM, ActionMustNotRun(), communication_order=9))
        graph.add(Task("earlier", Lane.COMM, ActionMustNotRun(), communication_order=2))
        rank = describe_execution_plan({0: graph}).to_dict()["ranks"][0]
        later = next(task for task in rank["tasks"] if task["id"] == "later")
        self.assertEqual(later["dependencies"], [])
        self.assertEqual(later["effective_dependencies"], ["earlier"])
        self.assertEqual(rank["communication_sequence"], ["earlier", "later"])
        self.assertEqual(rank["counts"]["communication_tasks"], 2)

    def test_full_mesh_preflight_and_manifest_snapshot(self):
        mesh, graphs, manifests = paired_graphs()
        document = describe_execution_plan(graphs, mesh=mesh, manifests=manifests).to_dict()
        self.assertEqual(document["validation"]["joint_graphs"], "passed")
        self.assertEqual(document["summary"]["communication_task_endpoints"], 2)
        self.assertEqual(document["ranks"][0]["manifest"][0]["shape"], [2, 3])
        with self.assertRaisesRegex(ValueError, "every global rank"):
            describe_execution_plan({0: graphs[0]}, mesh=mesh, manifests={0: manifests[0]})
        bad = {**manifests, 1: (replace(manifests[1][0], dtype="float16"),)}
        with self.assertRaisesRegex(ValueError, "P2P signature mismatch"):
            describe_execution_plan(graphs, mesh=mesh, manifests=bad)

    def test_manifest_orders_match_graph_even_without_mesh(self):
        _, graphs, manifests = paired_graphs()
        document = describe_execution_plan(graphs, manifests=manifests).to_dict()
        self.assertEqual(document["validation"]["manifest_task_orders"], "passed")
        self.assertEqual(document["validation"]["joint_graphs"], "not_checked")
        bad = {**manifests, 0: (replace(manifests[0][0], order=8),)}
        with self.assertRaisesRegex(ValueError, "differ from its declared manifest"):
            describe_execution_plan(graphs, manifests=bad)
        with self.assertRaisesRegex(ValueError, "cover exactly"):
            describe_execution_plan(graphs, manifests={0: manifests[0]})

    def test_atomic_exchange_certification_and_preview_cover_every_message(self):
        mesh, graphs, _ = paired_graphs()
        group = mesh.group_for_rank("pp", 0).name

        def manifests(width):
            return {
                rank: (CommunicationCall(7, group, "batch_p2p", (), "batch", transfers=(
                    P2PMessage("send" if rank == 0 else "recv", 1 - rank, (2, width), "bfloat16"),
                    P2PMessage("recv" if rank == 0 else "send", 1 - rank, (2, width), "float32"),
                )),)
                for rank in (0, 1)
            }

        calls = manifests(3)
        preview = describe_execution_plan(graphs, mesh=mesh, manifests=calls)
        document = preview.to_dict()
        batch = document["ranks"][0]["manifest"][0]
        self.assertEqual(batch["operation"], "batch_p2p")
        self.assertEqual([message["direction"] for message in batch["transfers"]], ["send", "recv"])
        self.assertEqual(batch["transfers"][1]["dtype"], "float32")
        self.assertEqual(document["summary"]["communication_task_endpoints"], 2)
        changed = describe_execution_plan(graphs, mesh=mesh, manifests=manifests(4))
        self.assertNotEqual(preview.plan_id, changed.plan_id)
        # Both the graph and manifest can be locally consistent while the two
        # peers disagree on the joint atomic operation's ordinal.
        graphs[1].tasks["recv"] = replace(graphs[1].tasks["recv"], communication_order=8)
        calls[1] = (replace(calls[1][0], order=8),)
        with self.assertRaisesRegex(ValueError, "same joint ordinal"):
            describe_execution_plan(graphs, mesh=mesh, manifests=calls)

    def test_invalid_graphs_and_rank_ids_are_rejected(self):
        graph = TaskGraph()
        graph.add(Task("first", Lane.COMM, ActionMustNotRun(), ("second",), communication_order=0))
        graph.add(Task("second", Lane.COMM, ActionMustNotRun(), communication_order=1))
        with self.assertRaisesRegex(ValueError, "conflicts with dependencies"):
            describe_execution_plan({0: graph})
        missing = TaskGraph()
        missing.add(Task("orphan", Lane.CPU, ActionMustNotRun(), ("missing",)))
        with self.assertRaisesRegex(ValueError, "missing task"):
            describe_execution_plan({0: missing})
        for ranks in ({}, {True: TaskGraph()}, {-1: TaskGraph()}):
            with self.subTest(ranks=tuple(ranks)), self.assertRaises(ValueError):
                describe_execution_plan(ranks)

    def test_metadata_rejects_unsupported_nonfinite_and_circular_values(self):
        for value in (float("nan"), float("inf"), {1: "integer key"}, {1, 2}, ActionMustNotRun()):
            with self.assertRaises((TypeError, ValueError)):
                describe_execution_plan({0: TaskGraph()}, metadata={"value": value})
        circular = []
        circular.append(circular)
        with self.assertRaisesRegex(ValueError, "circular"):
            describe_execution_plan({0: TaskGraph()}, metadata={"value": circular})
        with self.assertRaisesRegex(TypeError, "string-keyed mapping"):
            describe_execution_plan({0: TaskGraph()}, configuration=["not", "mapping"])

    def test_empty_graph_and_overflow_are_not_reported_as_measured_times(self):
        empty = describe_execution_plan({0: TaskGraph()}).to_dict()
        self.assertEqual(empty["ranks"][0]["critical_path_estimate"]["status"], "empty")
        self.assertFalse(empty["estimate_policy"]["performance_claim"])
        graph = TaskGraph()
        graph.add(Task("a", Lane.CPU, ActionMustNotRun(), estimated_seconds=1e308))
        graph.add(Task("b", Lane.CPU, ActionMustNotRun(), ("a",), estimated_seconds=1e308))
        with self.assertRaisesRegex(ValueError, "Aggregate duration"):
            describe_execution_plan({0: graph})


if __name__ == "__main__":
    unittest.main()
