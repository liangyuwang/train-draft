"""Graphs without effective logical values avoid their execution bookkeeping."""
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core import Lane, SchedulingPolicy, Task, TaskGraph, TaskValue
from tierweave.runtime import Executor, ThreadBackend
from tests.test_executor_ready_queue import _Backend
from tests.test_fused_runtime import backend_fixture


@contextmanager
def without_logical_state():
    with patch("tierweave.runtime.executor.deque", side_effect=AssertionError("logical queue allocated")), \
            patch("tierweave.runtime.executor._ValueCompletion",
                  side_effect=AssertionError("logical completion constructed")):
        yield


def bound_graph(action):
    graph = TaskGraph()
    graph.add(Task("source", Lane.COMPUTE, lambda context: context.bindings.value))
    graph.add(Task("result", Lane.D2H, action, ("source",)))
    return graph


class EmptyTaskValueExecutionTests(unittest.TestCase):
    def test_empty_candidates_skip_capability_and_logical_state_on_warm_runs(self):
        class OrdinaryBackend(ThreadBackend):
            @property
            def supports_task_values(self):
                raise AssertionError("empty candidate graph queried logical capability")

        graph = bound_graph(lambda context: context.get("source") + 1)
        plan = graph.execution_plan()
        self.assertFalse(plan.task_values)
        with OrdinaryBackend() as backend:
            executor = Executor(backend)
            with without_logical_state():
                empty = executor.run(TaskGraph())
                self.assertEqual(empty.outputs, {})
                self.assertEqual(empty.spans, ())
                for value in (3, 9):
                    bound = graph.bind(SimpleNamespace(value=value))
                    self.assertIs(bound.execution_plan(), plan)
                    with patch("tierweave.core.graph._topological_order",
                               side_effect=AssertionError("warm topology rebuilt")):
                        result = executor.run(bound, outputs=("result",))
                    self.assertEqual(result.outputs["result"], value + 1)
                    self.assertEqual({span.task_id for span in result.spans}, {"source", "result"})

    def test_unsupported_candidates_keep_native_submissions_without_logical_state(self):
        class OrdinaryBackend(ThreadBackend):
            capability_reads = 0

            @property
            def supports_task_values(self):
                self.capability_reads += 1
                return False

        graph = bound_graph(TaskValue("source"))
        self.assertIn("result", graph.execution_plan().task_values)
        with OrdinaryBackend() as backend, without_logical_state(), \
                patch.object(backend._pool, "submit", wraps=backend._pool.submit) as submitted:
            result = Executor(backend).run(graph.bind(SimpleNamespace(value=7)), outputs=("result",))
            self.assertEqual(result.outputs["result"], 7)
            self.assertEqual(submitted.call_count, 2)
            self.assertEqual(backend.capability_reads, 1)

    def test_one_executor_switches_between_empty_and_eligible_current_plans(self):
        graph = bound_graph(lambda context: context.get("source"))
        ordinary_plan = graph.execution_plan()
        with ThreadBackend() as backend:
            executor = Executor(backend, trace=False)
            with without_logical_state():
                self.assertEqual(executor.run(graph.bind(SimpleNamespace(value=2)),
                                              outputs=("result",)).outputs["result"], 2)
            graph.tasks["result"] = graph.tasks["result"].with_action(TaskValue("source"))
            logical_plan = graph.execution_plan()
            self.assertIsNot(logical_plan, ordinary_plan)
            with patch.object(backend._pool, "submit", wraps=backend._pool.submit) as submitted:
                for value in (5, 8):
                    result = executor.run(graph.bind(SimpleNamespace(value=value)), outputs=("result",))
                    self.assertEqual(result.outputs["result"], value)
                    self.assertEqual(result.spans, ())
                self.assertEqual(submitted.call_count, 2)
            graph.tasks["result"] = graph.tasks["result"].with_action(lambda context: context.get("source") + 1)
            self.assertIsNot(graph.execution_plan(), logical_plan)
            self.assertFalse(graph.execution_plan().task_values)
            with without_logical_state():
                self.assertEqual(executor.run(graph.bind(SimpleNamespace(value=11)),
                                              outputs=("result",)).outputs["result"], 12)

    def test_backend_policy_can_disable_values_after_an_eligible_run(self):
        graph = bound_graph(TaskValue("source"))
        graph.scheduling = SchedulingPolicy()
        backend, cuda, _ = backend_fixture()
        with backend:
            executor = Executor(backend)
            result = executor.run(graph.bind(SimpleNamespace(value=4)), outputs=("result",))
            self.assertEqual(result.outputs["result"], 4)
            self.assertEqual(len(cuda.events), 1)
            graph.scheduling = None
            with without_logical_state():
                result = executor.run(graph.bind(SimpleNamespace(value=6)), outputs=("result",))
            self.assertEqual(result.outputs["result"], 6)
            self.assertEqual(len(cuda.events), 3)

    def test_empty_path_keeps_communication_order_and_real_completion_fences(self):
        backend = _Backend({"first": 3, "second": 2, "resource": 4})
        graph = TaskGraph()
        graph.add(Task("first", Lane.COMM, lambda context: 3, communication_order=0))
        graph.add(Task("second", Lane.COMM, lambda context: context.get("first") + 2,
                       ("first",), communication_order=1, priority=10))
        graph.add(Task("resource", Lane.COMPUTE, lambda context: 7,
                       resources={"slot": 1}, priority=20))

        def consume(context):
            self.assertTrue(backend.handles["first"].ready)
            self.assertTrue(backend.handles["second"].ready)
            self.assertTrue(backend.handles["resource"].ready)
            return context.get("second") + context.get("resource")

        graph.add(Task("result", Lane.CPU, consume, ("second", "resource"), resources={"slot": 1}))
        with without_logical_state():
            result = Executor(backend, capacities={"slot": 1}, poll_seconds=0).run(graph, outputs=("result",))
        self.assertEqual(result.outputs["result"], 12)
        self.assertLess(backend.submitted.index("first"), backend.submitted.index("second"))
        self.assertTrue(all(backend.handles[key].discarded for key in ("first", "second", "resource")))

    def test_native_poll_results_are_processed_before_a_later_poll_error(self):
        failure = ArithmeticError("later completion failed")

        class FailingPollBackend(_Backend):
            def _poll_completed(self, pending):
                for key, handle in pending:
                    if key == "second":
                        raise failure
                    if handle.done():
                        yield key

        backend = FailingPollBackend({"first": 0, "second": 0})
        graph = TaskGraph()
        graph.add(Task("first", Lane.COMPUTE, lambda context: 1, priority=10))
        graph.add(Task("second", Lane.D2H, lambda context: 2))
        with without_logical_state(), self.assertRaises(ArithmeticError) as raised:
            Executor(backend).run(graph)
        self.assertIs(raised.exception, failure)
        self.assertTrue(backend.handles["first"].discarded)
        self.assertFalse(backend.handles["second"].discarded)


if __name__ == "__main__":
    unittest.main()
