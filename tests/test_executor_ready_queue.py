"""Ready-queue regression definitions using explicit, deterministic completions.

No CUDA device or distributed backend is constructed. These definitions are
not executed by source-only validation.
"""
from collections import Counter
from dataclasses import replace
import heapq
import unittest
from unittest.mock import patch

from tierweave.compiler import certify_distributed_graphs
from tierweave.core import (
    CommunicationCall, FusedOpContract, Lane, ParallelMesh, SchedulingPolicy, Task, TaskGraph,
)
from tierweave.core.graph import TaskContext
from tierweave.runtime import Executor
from tierweave.runtime.fused import _ExecutionLease
from tierweave.runtime.profiling import RuntimeProfiler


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


class _GatedBackend(_Backend):
    def can_submit(self, task, dependencies):
        allowed = super().can_submit(task, dependencies)
        return allowed and (task.id != "gated" or self.checked["gated"] > 1)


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

    def _run_contended(self, graph, capacities, delays=None):
        backend = _Backend(delays)
        executor = Executor(backend, capacities=capacities, poll_seconds=0)
        graph.execution_plan()
        graph.execution_features()
        # Include every scheduler heap. Counting backend admission misses
        # resource failures, which happen before can_submit.
        with patch("tierweave.runtime.executor.heapq", wraps=heapq) as heaps:
            executor.run(graph)
        self.assertCountEqual(backend.submitted, graph.tasks.keys())
        self.assertLessEqual(heaps.heappop.call_count, 7 * len(graph.tasks))
        return backend.submitted

    def _add_alternating_streams(self, graph, capacities, size, priority):
        # Stagger the two streams so shared claims change blockers on each
        # poll until the streams drain.
        delays = {}
        for name in capacities:
            for index in range(size):
                key = f"{name}{index:02}"
                graph.add(Task(key, Lane.COMPUTE, lambda c: None,
                               priority=priority if index == 0 else 0, resources={name: 1}))
                delays[key] = 1 if key == "a00" else 2
        return delays

    def test_contended_requests_bound_heap_work_even_when_the_blocker_changes(self):
        for alternating in (False, True):
            with self.subTest(alternating=alternating):
                graph = TaskGraph()
                delays = {}
                capacities = {"a": 1, "b": 1} if alternating else {"a": 1}
                size = 64
                for index in range(size):
                    graph.add(Task(f"shared{index:02}", Lane.COMPUTE, lambda c: None,
                                   priority=1, resources=capacities))
                if alternating:
                    delays = self._add_alternating_streams(graph, capacities, size, priority=2)
                submitted = self._run_contended(graph, capacities, delays)
                self.assertEqual(submitted[-size:], [f"shared{i:02}" for i in range(size)])

    def test_staggered_releases_only_wake_affordable_amounts(self):
        graph = TaskGraph()
        delays = {}
        for amount in range(1, 33):
            key = f"hold{amount:02}"
            delays[key] = amount
            graph.add(Task(key, Lane.COMPUTE, lambda c: None, priority=1, resources={"r": 1}))
            graph.add(Task(f"wait{amount:02}", Lane.COMPUTE, lambda c: None, resources={"r": amount}))
        submitted = self._run_contended(graph, {"r": 32}, delays)
        self.assertEqual(submitted[32:], [f"wait{i:02}" for i in range(1, 33)])

    def test_distinct_requests_share_a_bottleneck_and_can_change_queues(self):
        graph = TaskGraph()
        graph.add(Task("busy", Lane.COMPUTE, lambda c: None, priority=2, resources={"b": 1}))
        for amount in range(1, 65):
            resources = {"a": 1, "size": amount}
            if amount == 3:
                resources["b"] = 1
            graph.add(Task(f"work{amount:02}", Lane.COMPUTE, lambda c: None, resources=resources))
        submitted = self._run_contended(graph, {"a": 1, "b": 1, "size": 64}, {"busy": 4})
        # The third request must yield to other users of A while B is held.
        self.assertEqual(submitted[:6], ["busy", "work01", "work02", "work04", "work05", "work03"])

    def test_repeated_requests_share_one_capacity_threshold(self):
        for repeats in (2, 4):
            with self.subTest(repeats=repeats):
                graph = TaskGraph()
                expected = []
                for wave in range(repeats):
                    for size in range(1, 49):
                        key = f"work{size:02}.{wave}"
                        expected.append(key)
                        resources = {"slot": 2, "size": size} if wave else {"size": size, "slot": 2}
                        graph.add(Task(key, Lane.COMPUTE, lambda c: None,
                                       priority=-wave, resources=resources))
                submitted = self._run_contended(graph, {"slot": 3, "size": 96})
                self.assertEqual(submitted, expected)

    def test_repeated_requests_change_blockers_without_hiding_other_work(self):
        graph = TaskGraph()
        graph.add(Task("hold", Lane.COMPUTE, lambda c: None, priority=4, resources={"r": 1}))
        graph.add(Task("busy", Lane.COMPUTE, lambda c: None, priority=3, resources={"x": 1}))
        graph.add(Task("start", Lane.COMPUTE, lambda c: None, priority=2, resources={"r": 1}))
        for name in ("x", "y"):
            for index in range(3):
                graph.add(Task(f"{name}{index}", Lane.COMPUTE, lambda c: None,
                               resources={"r": 1, name: 1}))
        submitted = self._run_contended(graph, {"r": 1, "x": 1, "y": 1}, {"busy": 4})
        self.assertEqual(submitted, ["hold", "busy", "start", "y0", "y1", "x0", "x1", "x2", "y2"])

    def test_higher_priority_successors_stay_grouped_across_alternating_releases(self):
        graph = TaskGraph()
        capacities = {"a": 1, "b": 1}
        size = 32
        delays = self._add_alternating_streams(graph, capacities, size, priority=4)
        for index in range(3):
            graph.add(Task(f"early{index}", Lane.COMPUTE, lambda c: None,
                           priority=2, resources=capacities))
        graph.add(Task("trigger", Lane.COMPUTE, lambda c: None, priority=1))
        for index in range(size):
            graph.add(Task(f"late{index:02}", Lane.COMPUTE, lambda c: None, ("trigger",),
                           priority=3, resources=capacities))
        submitted = self._run_contended(graph, capacities, delays)
        late = [f"late{i:02}" for i in range(size)]
        self.assertEqual(submitted[-size - 3:], late + ["early0", "early1", "early2"])

    def test_group_replacement_uses_the_ready_heap_order_for_task_ids(self):
        class NumericId(str):
            def __lt__(self, other):
                return int(self) < int(other)

        graph = TaskGraph()
        claims = {"slot": 1, "buffer": 1}
        for key in ("0", "10", "11"):
            graph.add(Task(NumericId(key), Lane.COMPUTE, lambda c: None, resources=claims))
        # Task 2 becomes eligible after 10 and 11 have already blocked.
        graph.add(Task(NumericId("20"), Lane.COMPUTE, lambda c: None))
        graph.add(Task(NumericId("2"), Lane.COMPUTE, lambda c: None, (NumericId("20"),),
                       resources=claims))
        backend = _Backend()
        Executor(backend, capacities=claims).run(graph)
        self.assertEqual(backend.submitted, ["0", "20", "2", "10", "11"])

    def test_denied_representative_advances_both_queues(self):
        for first, second in (("x", "y"), ("y", "x")):
            with self.subTest(first=first):
                graph = TaskGraph()
                graph.add(Task("hold", Lane.COMPUTE, lambda c: None, priority=5, resources={"slot": 1}))
                graph.add(Task("start", Lane.COMPUTE, lambda c: None, priority=4, resources={"slot": 1}))
                for key, priority, resource in (("gated", 3, "x"), (first, 2, first),
                                                (second, 1, second), ("last", 0, "y")):
                    graph.add(Task(key, Lane.COMPUTE, lambda c: None, priority=priority,
                                   resources={"slot": 1, resource: 1}))
                backend = _GatedBackend()
                Executor(backend, capacities={"slot": 1, "x": 1, "y": 1}).run(graph)
                self.assertEqual(backend.submitted, ["hold", "start", first, "gated", second, "last"])
                self.assertEqual(backend.checked["gated"], 2)

    def test_repeated_requests_are_prepared_once_and_invalidated_on_change(self):
        graph = TaskGraph()
        for key in ("a", "b", "c", "d"):
            resources = {"r": 1, "s": 1} if key in ("a", "c") else {"s": 1, "r": 1}
            graph.add(Task(key, Lane.COMPUTE, lambda c: None, resources=resources))
        backend = _Backend()
        executor = Executor(backend, capacities={"r": 1, "s": 1})
        executor.run(graph)
        plan = graph.execution_plan()
        self.assertEqual(set(plan.shared_resource_requests), set(graph.tasks))
        reordered = TaskGraph()
        for task in graph.tasks.values():
            reordered.add(replace(task, resources={"s": 1, "r": 1}))
        self.assertEqual(reordered.execution_plan(), plan)
        with self.assertRaises(TypeError):
            plan.shared_resource_requests["a"] = ()
        with patch("tierweave.runtime.executor.sorted", side_effect=AssertionError("warm sort"), create=True), \
                patch("tierweave.core.graph.sorted", side_effect=AssertionError("warm sort"), create=True):
            executor.run(graph)
        self.assertIs(graph.execution_plan(), plan)
        graph.tasks["b"] = replace(graph.tasks["b"], resources={"s": 1})
        self.assertNotIn("b", graph.execution_plan().shared_resource_requests)
        executor.run(graph)
        self.assertEqual(backend.submitted, list("abcd") * 3)

    def test_resource_amounts_do_not_have_to_be_hashable(self):
        class Units(int):
            __hash__ = None

        graph = TaskGraph()
        for key in ("a", "b", "c", "d"):
            graph.add(Task(key, Lane.COMPUTE, lambda c: None, resources={"r": Units(1), "s": 1}))
        backend = _Backend()
        Executor(backend, capacities={"r": 1, "s": 1}).run(graph)
        self.assertEqual(backend.submitted, list("abcd"))

    def test_partial_release_skips_large_requests_and_refills_all_free_slots(self):
        backend = _Backend({"slow": 4, "first": 2})
        graph = TaskGraph()
        graph.add(Task("slow", Lane.COMPUTE, lambda c: None, priority=6, resources={"r": 1}))
        graph.add(Task("fast", Lane.COMPUTE, lambda c: None, priority=5, resources={"r": 2}))
        graph.add(Task("large", Lane.COMPUTE,
                       lambda c: self.assertTrue(backend.handles["slow"].ready),
                       priority=4, resources={"r": 3}))
        graph.add(Task("first", Lane.COMPUTE, lambda c: None, priority=3, resources={"r": 1}))

        def second(context):
            self.assertFalse(backend.handles["slow"].ready)
            self.assertFalse(backend.handles["first"].ready)

        graph.add(Task("second", Lane.H2D, second, priority=2, resources={"r": 1}))
        Executor(backend, capacities={"r": 3}, poll_seconds=0).run(graph)
        self.assertEqual(backend.submitted, ["slow", "fast", "first", "second", "large"])

    def test_denied_heads_leave_capacity_for_the_next_waiter(self):
        backend = _GatedBackend({"source": 4})
        graph = TaskGraph()
        graph.add(Task("source", Lane.D2H, lambda c: 3, priority=6))
        graph.add(Task("hold", Lane.COMPUTE, lambda c: None, priority=5, resources={"r": 1}))
        graph.add(Task("host", Lane.CPU, lambda c: c.get("source"), ("source",),
                       priority=4, resources={"r": 1}))
        graph.add(Task("gated", Lane.COMPUTE, lambda c: None, priority=3, resources={"r": 1}))
        graph.add(Task("other", Lane.COMPUTE, lambda c: None, resources={"r": 1}))
        result = Executor(backend, capacities={"r": 1}, poll_seconds=0).run(graph, outputs=("host",))
        self.assertEqual(backend.submitted, ["source", "hold", "other", "gated", "host"])
        self.assertEqual(result.outputs["host"], 3)
        self.assertEqual((backend.checked["host"], backend.checked["gated"]), (2, 2))

    def test_new_arrival_can_outrank_an_awakened_head_across_polls(self):
        graph = TaskGraph()
        for order, key in enumerate(("start", "next")):
            graph.add(Task(key, Lane.CPU_COMM, lambda c: None, priority=10,
                           resources={"r": 1}, communication_order=order))
        graph.add(Task("urgent", Lane.COMPUTE, lambda c: None, ("next",), priority=8, resources={"r": 1}))
        graph.add(Task("fill", Lane.COMPUTE, lambda c: None, ("next",), priority=7))
        for key, duration in (("b", 1), ("a", 1), ("z", 2)):
            graph.add(Task(key, Lane.COMPUTE, lambda c: None, estimated_seconds=duration, resources={"r": 1}))
        backend = _Backend()
        executor = Executor(backend, capacities={"r": 1}, max_in_flight=1)
        for _ in range(2):
            backend.submitted.clear()
            executor.run(graph)
            self.assertEqual(backend.submitted, ["start", "next", "fill", "urgent", "z", "a", "b"])

    def test_occupied_ordinary_slots_do_not_hide_a_cpu_collective_waiter(self):
        backend = _Backend({"slow": 3, "fill": 3})
        graph = TaskGraph()
        graph.add(Task("hold", Lane.COMPUTE, lambda c: None, priority=10, resources={"r": 1}))
        graph.add(Task("fill", Lane.CPU, lambda c: None, ("hold",), priority=9))
        graph.add(Task("ordinary", Lane.COMPUTE, lambda c: None, priority=8, resources={"r": 1}))
        graph.add(Task("other", Lane.COMPUTE, lambda c: None, priority=7, resources={"r": 1}))
        graph.add(Task("collective", Lane.CPU_COMM, lambda c: None, priority=6,
                       resources={"r": 1}, communication_order=0))
        graph.add(Task("slow", Lane.COMPUTE, lambda c: None))
        Executor(backend, capacities={"r": 1}, max_in_flight=2, poll_seconds=0).run(graph)
        self.assertEqual(backend.submitted, ["hold", "slow", "fill", "collective", "ordinary", "other"])

    def test_identical_claims_keep_separate_cpu_collective_progress(self):
        backend = _Backend({"slow": 5, "fill": 5})
        graph = TaskGraph()
        claims = {"slot": 1, "buffer": 2}
        graph.add(Task("hold", Lane.COMPUTE, lambda c: None, priority=4, resources=claims))
        graph.add(Task("fill", Lane.CPU, lambda c: None, ("hold",), priority=3))
        for index in range(2):
            graph.add(Task(f"work{index}", Lane.COMPUTE, lambda c: None, priority=2, resources=claims))
            graph.add(Task(f"comm{index}", Lane.CPU_COMM, lambda c: None, priority=1,
                           resources=claims, communication_order=index))
        graph.add(Task("slow", Lane.COMPUTE, lambda c: None))
        Executor(backend, capacities=claims, max_in_flight=2, poll_seconds=0).run(graph)
        self.assertEqual(backend.submitted, ["hold", "slow", "fill", "comm0", "comm1", "work0", "work1"])

    def test_profile_keeps_each_observed_blocker_on_partial_release(self):
        backend = _Backend({"slow": 4, "take": 2})
        backend.profiler = RuntimeProfiler()
        graph = TaskGraph()
        for key, priority, resources in (("fast", 4, {"b": 1}), ("slow", 3, {"b": 1}),
                                         ("x", 2, {"a": 1, "b": 2}), ("y", 2, {"a": 1, "b": 2}),
                                         ("take", 1, {"a": 1})):
            graph.add(Task(key, Lane.COMPUTE, lambda c: None, priority=priority, resources=resources))
        result = Executor(backend, capacities={"a": 1, "b": 2}, poll_seconds=0).run(graph)
        waits = [span.metadata["observed_waits"] for span in result.runtime_spans if span.task_id in {"x", "y"}]
        self.assertEqual(waits, [["resource:a", "resource:b"]] * 2)

    def test_completion_error_does_not_release_capacity_to_waiters(self):
        class Backend(_Backend):
            def _poll_completed(self, pending):
                for key, handle in pending:
                    if key == "first":
                        raise RuntimeError("completion failed")
                    if handle.done():
                        yield key

        backend = Backend()
        graph = TaskGraph()
        for key in ("first", "second", "third"):
            graph.add(Task(key, Lane.COMPUTE, lambda c: None, resources={"r": 1}))
        executor = Executor(backend, capacities={"r": 1})
        with self.assertRaisesRegex(RuntimeError, "completion failed"):
            executor.run(graph)
        self.assertEqual(backend.submitted, ["first"])
        with self.assertRaisesRegex(RuntimeError, "Backend execution failed"):
            executor.run(graph)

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
