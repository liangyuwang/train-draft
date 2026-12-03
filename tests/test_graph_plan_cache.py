"""Regression definitions for action-free graph analysis and fresh run counters."""
from dataclasses import FrozenInstanceError, replace
import gc
import unittest
import weakref

from tierweave.compiler.validation import describe_rank_graph
from tierweave.core import FusedOpContract, Lane, SchedulingPolicy, Task, TaskContext, TaskGraph


def _action(_):
    raise AssertionError("Graph analysis must not invoke task actions")


class GraphPlanCacheTests(unittest.TestCase):
    def graph(self):
        graph = TaskGraph()
        graph.add(Task("source", Lane.H2D, _action, estimated_seconds=2))
        graph.add(Task("compute", Lane.COMPUTE, _action, ("source",), estimated_seconds=3))
        graph.add(Task("sink", Lane.D2H, _action, ("compute",), estimated_seconds=1))
        return graph

    def test_plan_is_reused_by_inspection_and_action_only_snapshots(self):
        graph = self.graph()
        plan = graph.execution_plan()
        graph.validate()
        self.assertEqual(graph.effective_dependencies(), dict(plan.dependencies))
        self.assertEqual(graph.critical_paths(), {"sink": 1, "compute": 4, "source": 6})
        self.assertEqual(graph.topological_order(include_communication=True), plan.order)
        self.assertEqual(graph.topological_order(), plan.declared_order)
        self.assertEqual(describe_rank_graph(graph).dependencies, plan.dependencies)
        self.assertIs(graph.execution_plan(), plan)
        snapshot = graph.copy()
        replacement = lambda context: context.bindings
        snapshot.tasks["source"] = replace(snapshot.tasks["source"], action=replacement)
        self.assertIs(snapshot.execution_plan(), plan)
        self.assertIs(snapshot.tasks["source"].action, replacement)
        self.assertIs(graph.tasks["source"].action, _action)

    def test_metadata_and_counters_cannot_leak_between_runs(self):
        graph = self.graph()
        plan = graph.execution_plan()
        with self.assertRaises(FrozenInstanceError):
            plan.order = ()
        for mapping in (plan.dependencies, plan.launch_dependencies, plan.communication_sequences,
                        plan.critical_paths, plan.submission_successors, plan.in_degree, plan.consumer_counts):
            with self.subTest(mapping=mapping), self.assertRaises(TypeError):
                mapping["source"] = ()
        dependencies = graph.effective_dependencies()
        dependencies["compute"] = ()
        counters = dict(plan.in_degree)
        consumers = dict(plan.consumer_counts)
        counters["compute"] -= 1
        consumers["source"] -= 1
        self.assertEqual(plan.dependencies["compute"], ("source",))
        self.assertEqual(plan.in_degree["compute"], 1)
        self.assertEqual(plan.consumer_counts["source"], 1)

    def test_direct_task_changes_invalidate_every_scheduling_input(self):
        graph = TaskGraph(scheduling=SchedulingPolicy({"scratch": 2}, max_in_flight=3))
        graph.add(Task("source", Lane.H2D, _action))
        fused = FusedOpContract("example.v1", "world", "bf16:8", "launch", "cohort")
        graph.add(Task("fused", Lane.COMPUTE, _action, ("source",), resources={"scratch": 1},
                       communication_order=0, fused=fused))
        plan = graph.execution_plan()
        for changes in (
            {"lane": Lane.AUX_COMPUTE}, {"dependencies": ()}, {"resources": {"scratch": 2}},
            {"priority": 1}, {"estimated_seconds": 0.1}, {"communication_order": 2},
            {"fused": replace(fused, signature="fp32:8")},
            {"fused": replace(fused, launch_domain="other")},
        ):
            with self.subTest(changes=changes):
                changed = graph.copy()
                changed.tasks = {**changed.tasks, "fused": replace(changed.tasks["fused"], **changes)}
                self.assertIsNot(changed.execution_plan(), plan)
                self.assertNotEqual(changed.execution_plan().signature, plan.signature)
        for policy in (SchedulingPolicy({"scratch": 3}, max_in_flight=3),
                       SchedulingPolicy({"scratch": 2}, max_in_flight=4)):
            changed = graph.copy()
            changed.scheduling = policy
            self.assertIsNot(changed.execution_plan(), plan)
        self.assertIs(graph.execution_plan(), plan)

    def test_membership_changes_and_invalid_replacements_do_not_reuse_old_plan(self):
        graph = self.graph()
        plan = graph.execution_plan()
        graph.add(Task("extra", Lane.CPU, _action, ("sink",)))
        extended = graph.execution_plan()
        self.assertIsNot(extended, plan)
        self.assertEqual(extended.consumer_counts["sink"], 1)
        graph.tasks["extra"] = replace(graph.tasks["extra"], dependencies=("missing",))
        with self.assertRaisesRegex(ValueError, "missing task"):
            graph.execution_plan()
        graph.tasks.pop("extra")
        self.assertEqual(graph.execution_plan().signature, plan.signature)
        graph.tasks["alias"] = graph.tasks["source"]
        with self.assertRaisesRegex(ValueError, "does not match task id"):
            graph.execution_plan()

    def test_launch_edges_wake_tasks_without_extending_values_or_critical_paths(self):
        graph = TaskGraph(scheduling=SchedulingPolicy())
        fused = FusedOpContract("example.v1", "world", "bf16:8", "launch", "cohort")
        graph.add(Task("a", Lane.COMPUTE, _action, estimated_seconds=2,
                       communication_order=0, fused=fused))
        graph.add(Task("b", Lane.AUX_COMPUTE, _action, estimated_seconds=5,
                       communication_order=1, fused=fused))
        graph.add(Task("consume", Lane.D2H, _action, ("a",), estimated_seconds=1))
        plan = graph.execution_plan()
        self.assertEqual(plan.dependencies["b"], ())
        self.assertEqual(plan.launch_dependencies["b"], ("a",))
        self.assertEqual(plan.in_degree["b"], 1)
        self.assertEqual(set(plan.submission_successors["a"]), {"b", "consume"})
        self.assertEqual(plan.consumer_counts["a"], 1)
        self.assertEqual(plan.critical_paths["a"], 3)

    def test_overlapping_completion_and_launch_edges_are_counted_once(self):
        graph = TaskGraph()
        graph.add(Task("a", Lane.COMM, _action, communication_order=0))
        graph.add(Task("b", Lane.COMM, _action, ("a",), communication_order=2))
        graph.add(Task("host", Lane.CPU_COMM, _action, communication_order=1))
        plan = graph.execution_plan()
        self.assertEqual(plan.in_degree, {"a": 0, "b": 1, "host": 0})
        self.assertEqual(plan.submission_successors["a"], ("b",))
        self.assertEqual(plan.consumer_counts["a"], 1)
        self.assertEqual(plan.communication_sequences, {"device": ("a", "b"), "cpu": ("host",)})

    def test_cached_plan_does_not_retain_old_actions(self):
        class Action:
            def __call__(self, context):
                raise AssertionError("Graph analysis must not execute callbacks")

        action = Action()
        reference = weakref.ref(action)
        graph = TaskGraph()
        graph.add(Task("task", Lane.CPU, action))
        plan = graph.execution_plan()
        graph.tasks["task"] = replace(graph.tasks["task"], action=_action)
        del action
        gc.collect()
        self.assertIsNone(reference())
        self.assertIs(graph.execution_plan(), plan)
        self.assertIsNone(TaskContext("task", {}, None).bindings)


if __name__ == "__main__":
    unittest.main()
