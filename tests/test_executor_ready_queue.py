"""Ready-queue regression definitions using explicit, deterministic completions.

No CUDA device or distributed backend is constructed. These definitions are
not executed by source-only validation.
"""
from collections import Counter
import unittest
from unittest.mock import patch

from tierweave.compiler import certify_distributed_graphs
from tierweave.core import (
    CommunicationCall, FusedOpContract, Lane, ParallelMesh, SchedulingPolicy, Task, TaskGraph,
)
from tierweave.core.graph import TaskContext
from tierweave.runtime import Executor
from tierweave.runtime.fused import _ExecutionLease


class _Completion:
    def __init__(self, result, polls):
        self.result = result
        self.polls = polls
        self.ready = polls == 0
        self.discarded = False

    def done(self):
        if not self.ready and self.polls is not None:
            self.polls -= 1
            self.ready = self.polls == 0
        return self.ready

    def value(self):
        if self.discarded:
            raise AssertionError("A retired output was consumed")
        return self.result

    def wait(self):
        raise AssertionError("Scheduler must not use blocking completion waits")

    def discard_value(self):
        self.discarded = True
        self.result = None


class _Backend:
    """Device tasks accept event dependencies; host tasks require completion."""

    def __init__(self, delays=None):
        self.delays = dict(delays or {})
        self.handles = {}
        self.submitted = []
        self.checked = Counter()
        self.lease = _ExecutionLease()

    def acquire_execution(self):
        self.lease.acquire()

    def release_execution(self, *, failed=False):
        self.lease.release(failed=failed)

    def validate_graph(self, graph):
        # This fixture models declared event/launch behavior only.
        pass

    def can_submit(self, task, dependencies):
        self.checked[task.id] += 1
        return task.lane not in {Lane.CPU, Lane.CPU_COMM} or all(dep.ready for dep in dependencies)

    def submit(self, task, dependencies):
        with self.lease.submission():
            values = {key: dependency.value() for key, dependency in dependencies.items()}
            result = task.action(TaskContext(task.id, values, self, lane=task.lane))
            completion = _Completion(result, self.delays.get(task.id, 1))
            self.handles[task.id] = completion
            self.submitted.append(task.id)
            return completion


class ReadyQueueTests(unittest.TestCase):
    def test_new_successors_compete_immediately_by_priority(self):
        backend = _Backend()
        graph = TaskGraph()
        graph.add(Task("root", Lane.COMPUTE, lambda c: 1, priority=10))
        graph.add(Task("child", Lane.COMPUTE, lambda c: c.get("root") + 1,
                       ("root",), priority=20))
        graph.add(Task("other", Lane.COMPUTE, lambda c: 0))
        result = Executor(backend).run(graph, outputs=("child",))
        self.assertEqual(backend.submitted, ["root", "child", "other"])
        self.assertEqual(result.outputs["child"], 2)

    def test_host_waiter_is_rechecked_only_when_a_dependency_completes(self):
        backend = _Backend({"copy": 8})
        graph = TaskGraph()
        graph.add(Task("copy", Lane.D2H, lambda c: 3))
        graph.add(Task("accumulate", Lane.CPU, lambda c: c.get("copy") * 2, ("copy",)))
        result = Executor(backend, poll_seconds=0).run(graph, outputs=("accumulate",))
        self.assertEqual(result.outputs["accumulate"], 6)
        self.assertEqual(backend.checked["accumulate"], 2)

    def test_simultaneous_dependency_completions_enqueue_a_waiter_once(self):
        backend = _Backend({"a": 3, "b": 3})
        graph = TaskGraph()
        graph.add(Task("a", Lane.D2H, lambda c: 2))
        graph.add(Task("b", Lane.D2H, lambda c: 5))
        graph.add(Task("sum", Lane.CPU, lambda c: c.get("a") + c.get("b"), ("a", "b")))
        result = Executor(backend, poll_seconds=0).run(graph, outputs=("sum",))
        self.assertEqual(result.outputs["sum"], 7)
        self.assertEqual(backend.checked["sum"], 2)
        self.assertEqual(backend.submitted.count("sum"), 1)

    def test_critical_path_breaks_equal_priority_ties(self):
        backend = _Backend()
        graph = TaskGraph()
        graph.add(Task("a.short", Lane.COMPUTE, lambda c: None, estimated_seconds=1))
        graph.add(Task("z.long", Lane.COMPUTE, lambda c: None, estimated_seconds=2))
        graph.add(Task("tail", Lane.COMPUTE, lambda c: None,
                       ("z.long",), estimated_seconds=3))
        Executor(backend).run(graph)
        self.assertEqual(backend.submitted, ["z.long", "tail", "a.short"])

    def test_device_dependencies_can_enqueue_before_completion(self):
        backend = _Backend({"load": None})
        graph = TaskGraph()
        graph.add(Task("load", Lane.H2D, lambda c: 7))

        def consume(context):
            self.assertFalse(backend.handles["load"].ready)
            self.assertFalse(backend.handles["load"].discarded)
            backend.handles["load"].ready = True
            return context.get("load")

        graph.add(Task("compute", Lane.COMPUTE, consume, ("load",)))
        result = Executor(backend).run(graph, outputs=("compute",))
        self.assertEqual(result.outputs["compute"], 7)
        self.assertTrue(backend.handles["load"].discarded)

    def test_resource_waiter_requires_actual_completion(self):
        backend = _Backend({"first": 6})
        graph = TaskGraph()
        graph.add(Task("first", Lane.COMPUTE, lambda c: None,
                       priority=10, resources={"slot": 1}))
        graph.add(Task("second", Lane.H2D,
                       lambda c: self.assertTrue(backend.handles["first"].ready),
                       resources={"slot": 1}))
        Executor(backend, capacities={"slot": 1}, poll_seconds=0).run(graph)
        self.assertEqual(backend.checked["second"], 1)

    def test_cpu_communication_keeps_its_independent_admission_slot(self):
        backend = _Backend({"dp": None})
        graph = TaskGraph()
        graph.add(Task("dp", Lane.CPU_COMM, lambda c: None, priority=10,
                       communication_order=0))

        def pp(context):
            self.assertFalse(backend.handles["dp"].ready)
            backend.handles["dp"].ready = True

        graph.add(Task("pp", Lane.COMM, pp, communication_order=1))
        graph.add(Task("next_dp", Lane.CPU_COMM,
                       lambda c: self.assertTrue(backend.handles["dp"].ready),
                       priority=100, communication_order=2))
        Executor(backend, max_in_flight=1).run(graph)
        self.assertEqual(backend.submitted, ["dp", "pp", "next_dp"])

    def test_launch_order_neither_waits_for_completion_nor_consumes_output(self):
        contract = FusedOpContract("test.queue.v1", "world", "float32[4]",
                                   ordering="launch", launch_domain="test.queue")
        backend = _Backend({"first": None})
        graph = TaskGraph(scheduling=SchedulingPolicy())
        graph.add(Task("first", Lane.COMPUTE, lambda c: 1,
                       communication_order=0, fused=contract))

        def second(context):
            self.assertEqual(dict(context.values), {})
            self.assertFalse(backend.handles["first"].ready)
            backend.handles["first"].ready = True

        graph.add(Task("second", Lane.AUX_COMPUTE, second, priority=100,
                       communication_order=1, fused=contract))
        manifest = tuple(CommunicationCall(index, "world", "fused", (), "fused", fused=contract)
                         for index in range(2))
        graph = certify_distributed_graphs(ParallelMesh(1, 1), {0: graph}, {0: manifest})[0]
        Executor(backend).run(graph)
        self.assertEqual(backend.submitted, ["first", "second"])

    def test_execution_plan_reuse_keeps_handles_and_consumers_fresh(self):
        backend = _Backend()
        graph = TaskGraph()
        values = iter((3, 9))
        graph.add(Task("root", Lane.COMPUTE, lambda c: next(values)))
        graph.add(Task("child", Lane.COMPUTE, lambda c: c.get("root"), ("root",)))
        executor = Executor(backend)
        first = executor.run(graph, outputs=("child",))
        plan = graph._execution_plan
        self.assertIsNotNone(plan)
        first_handle = backend.handles["root"]
        second = executor.run(graph, outputs=("child",))
        self.assertEqual((first.outputs["child"], second.outputs["child"]), (3, 9))
        self.assertIsNot(first_handle, backend.handles["root"])
        self.assertTrue(first_handle.discarded)
        self.assertTrue(backend.handles["root"].discarded)
        self.assertIs(graph.execution_plan(), plan)

    def test_backend_admission_without_an_input_dependency_is_still_polled(self):
        class Backend(_Backend):
            def can_submit(self, task, dependencies):
                allowed = super().can_submit(task, dependencies)
                return allowed and (task.id != "gated" or self.handles["running"].ready)

        backend = Backend({"running": 4})
        graph = TaskGraph()
        graph.add(Task("running", Lane.COMPUTE, lambda c: None, priority=10))
        graph.add(Task("gated", Lane.COMPUTE, lambda c: None))
        Executor(backend, poll_seconds=0).run(graph)
        self.assertEqual(backend.submitted, ["running", "gated"])
        self.assertGreater(backend.checked["gated"], 1)

    def test_idle_polling_uses_the_tighter_cap_for_one_run(self):
        backend = _Backend({"task": 10})
        graph = TaskGraph()
        graph.add(Task("task", Lane.COMPUTE, lambda c: 7))
        executor = Executor(backend, poll_seconds=0.0005)
        for cap, expected in ((0.00002, 0.00002), (None, 0.0005), (0.001, 0.0005)):
            with self.subTest(cap=cap), patch("tierweave.runtime.executor.time.sleep") as sleep:
                result = executor.run(graph, outputs=("task",), max_poll_seconds=cap)
                self.assertEqual(result.outputs["task"], 7)
                self.assertTrue(backend.handles["task"].ready)
                delays = [call.args[0] for call in sleep.call_args_list]
                self.assertEqual(delays[0], 0.00001)
                self.assertEqual(delays, sorted(delays))
                self.assertEqual(max(delays), expected)
        for invalid in (-1, float("nan"), True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                executor.run(graph, max_poll_seconds=invalid)


if __name__ == "__main__":
    unittest.main()
