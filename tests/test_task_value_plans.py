"""Logical declarations remain valid through plan transforms and snapshots."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from tierweave.compiler import describe_execution_plan, rewrite_collective_batches
from tierweave.core import Lane, Task, TaskContext, TaskGraph, TaskValue
from tierweave.runtime import Executor, ThreadBackend
from test_collective_coalescing_planner import example, factory, propose


class TaskValuePlanTests(unittest.TestCase):
    def test_coalesced_producer_preserves_projection_without_false_inline_claim(self):
        graph, calls = example(consumers=None, count=2)
        graph.add(Task("value", Lane.COMPUTE, TaskValue("call1"), ("call0", "call1")))
        self.assertIn("value", graph.execution_plan().task_values)
        rewritten, manifest = rewrite_collective_batches(graph, calls, propose(graph, calls), factory)
        self.assertNotIn("value", rewritten.execution_plan().task_values)
        aggregate = rewritten.tasks["call0/coalesced"]
        values = aggregate.action(TaskContext(aggregate.id, {"producer": 7}, None))
        self.assertEqual(rewritten.tasks["value"].action(TaskContext("value", {aggregate.id: values}, None)), 8)
        self.assertEqual(tuple(member.order for member in manifest[0].coalesced), (0, 1))

    def test_bound_replacement_invalidates_only_the_changed_snapshot(self):
        graph = TaskGraph()
        graph.add(Task("source", Lane.CPU, lambda context: context.bindings.pair))
        graph.add(Task("value", Lane.CPU, TaskValue("source", item=0), ("source",)))
        original = graph.execution_plan()
        bound = graph.bind(SimpleNamespace(pair=(3, 7)))
        bound.tasks["value"] = bound.tasks["value"].with_action(TaskValue("source", item=1))
        self.assertIs(graph.execution_plan(), original)
        self.assertIsNot(bound.execution_plan(), original)
        with ThreadBackend() as backend:
            executor = Executor(backend)
            self.assertEqual(executor.run(bound, outputs=("value",)).outputs["value"], 7)
            bound.tasks["value"] = bound.tasks["value"].with_action(lambda context: context.get("source")[0])
            self.assertNotIn("value", bound.execution_plan().task_values)
            self.assertEqual(executor.run(bound, outputs=("value",)).outputs["value"], 3)
            bound.tasks["value"] = bound.tasks["value"].with_action(TaskValue("source", item=1))
            self.assertIn("value", bound.execution_plan().task_values)
            self.assertEqual(executor.run(bound, outputs=("value",)).outputs["value"], 7)

    def test_custom_task_type_cannot_reuse_native_candidate_proof(self):
        class CustomTask(Task):
            pass

        graph = TaskGraph()
        graph.add(Task("join", Lane.CPU, TaskValue()))
        original = graph.execution_plan()
        graph.tasks["join"] = CustomTask("join", Lane.CPU, TaskValue())
        self.assertIsNot(graph.execution_plan(), original)
        self.assertNotIn("join", graph.execution_plan().task_values)

    def test_preview_reports_semantics_for_bound_and_unbound_graphs(self):
        graph = TaskGraph()
        graph.add(Task("source", Lane.CPU, lambda context: (3, 7)))
        graph.add(Task("value", Lane.CPU, TaskValue("source", item=0), ("source",)))
        preview = describe_execution_plan(graphs={0: graph})
        bound = describe_execution_plan(graphs={0: graph.bind(SimpleNamespace())})
        self.assertEqual(preview.plan_id, bound.plan_id)
        graph.tasks["value"] = replace(graph.tasks["value"], action=TaskValue("source", item=1))
        self.assertNotEqual(preview.plan_id, describe_execution_plan(graphs={0: graph}).plan_id)


if __name__ == "__main__":
    unittest.main()
