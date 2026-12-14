import threading
import unittest
from concurrent.futures import Future
from unittest.mock import patch

from tierweave.core import Lane, Task, TaskGraph, TaskValue
from tierweave.runtime import Executor, ThreadBackend
from tierweave.runtime.executor import _FutureCompletion
from tierweave.benchmarking import simulate


class GraphTests(unittest.TestCase):
    def test_coalesced_tasks_require_certification_even_in_serial_mode(self):
        graph = TaskGraph(communication_concurrency=False)
        task = Task("batch", Lane.COMM, lambda ctx: None, communication_order=0,
                    communication_queue="world", coalesced=(0, 1))
        graph.add(task)
        with ThreadBackend() as backend:
            with self.assertRaisesRegex(ValueError, "Coalesced communication requires certification"):
                Executor(backend).run(graph)
            graph.fused_certificate = graph.execution_signature()
            with self.assertRaisesRegex(ValueError, "ThreadBackend does not support coalesced"):
                Executor(backend).run(graph)
            with self.assertRaisesRegex(ValueError, "ThreadBackend does not support coalesced"):
                backend.submit(task, {})

    def test_task_snapshot_and_input_validation(self):
        dependencies = ["parent"]
        resources = {"pinned": 4}
        task = Task("child", Lane.CPU, lambda c: None, dependencies,
                    resources=resources)
        dependencies.append("not-a-dependency")
        resources["pinned"] = 99
        self.assertEqual(task.dependencies, ("parent",))
        self.assertEqual(task.resources["pinned"], 4)
        with self.assertRaises(TypeError):
            task.resources["pinned"] = 8
        for bad_duration in (float("nan"), float("inf"), -1, True):
            with self.subTest(duration=bad_duration), self.assertRaises(ValueError):
                Task("invalid", Lane.CPU, lambda c: None, estimated_seconds=bad_duration)
        for bad_resource in (0, -1, .5, True):
            with self.subTest(resource=bad_resource), self.assertRaises(ValueError):
                Task("invalid", Lane.CPU, lambda c: None, resources={"x": bad_resource})
        with self.assertRaises(ValueError):
            Task("invalid", Lane.CPU, lambda c: None, communication_order=0)
        with self.assertRaises(ValueError):
            Task("invalid", Lane.COMM, lambda c: None, communication_order=-1)

    def test_rejects_cycle_missing_dependencies_and_duplicate_ids(self):
        graph = TaskGraph()
        graph.add(Task("a", Lane.CPU, lambda c: None, ("b",)))
        with self.assertRaisesRegex(ValueError, "missing"):
            graph.validate()
        graph.add(Task("b", Lane.CPU, lambda c: None, ("a",)))
        with self.assertRaisesRegex(ValueError, "cycle"):
            graph.validate()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            graph.add(Task("a", Lane.CPU, lambda c: None))

    def test_communication_order_cannot_reverse_data_dependencies(self):
        graph = TaskGraph()
        graph.add(Task("later", Lane.COMM, lambda c: None, communication_order=1))
        graph.add(Task("early", Lane.COMM, lambda c: None, ("later",), communication_order=0))
        with self.assertRaisesRegex(ValueError, "Communication order conflicts"):
            graph.validate()

    def test_implicit_communication_dependencies_are_used_in_critical_path(self):
        graph = TaskGraph()
        graph.add(Task("first", Lane.COMM, lambda c: 1,
                       estimated_seconds=2, communication_order=0))
        graph.add(Task("second", Lane.COMM, lambda c: 2,
                       estimated_seconds=3, communication_order=1))
        self.assertEqual(graph.effective_dependencies()["second"], ("first",))
        self.assertEqual(graph.critical_paths()["first"], 5)

    def test_duplicate_communication_numbers_are_rejected(self):
        graph = TaskGraph()
        for key in ("a", "b"):
            graph.add(Task(key, Lane.COMM, lambda c: None, communication_order=0))
        with self.assertRaisesRegex(ValueError, "unique"):
            graph.validate()

    def test_cpu_consumers_observe_completed_dependencies(self):
        graph = TaskGraph()
        graph.add(Task("load", Lane.H2D, lambda c: 7))
        graph.add(Task("compute", Lane.COMPUTE, lambda c: c.get("load") * 3, ("load",)))
        graph.add(Task("copy", Lane.D2H, lambda c: c.get("compute"), ("compute",)))
        graph.add(Task("apply", Lane.CPU, lambda c: c.get("copy") + 2, ("copy",)))
        with ThreadBackend() as backend:
            result = Executor(backend).run(graph, outputs=("apply",))
        self.assertEqual(result.outputs["apply"], 23)
        self.assertEqual(len(result.spans), 4)

    def test_independent_tasks_can_overlap(self):
        rendezvous = threading.Barrier(2, timeout=3)
        graph = TaskGraph()
        for key, lane in (("compute", Lane.COMPUTE), ("load", Lane.H2D)):
            graph.add(Task(key, lane, lambda c: rendezvous.wait()))
        with ThreadBackend(workers=2) as backend:
            result = Executor(backend).run(graph)
        self.assertEqual(len(result.spans), 2)

    def test_resource_capacity_is_held_until_completion(self):
        lock = threading.Lock()
        state = {"active": 0, "peak": 0}

        def action(context):
            import time
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            time.sleep(0.002)
            with lock:
                state["active"] -= 1

        graph = TaskGraph()
        for index in range(5):
            graph.add(Task(str(index), Lane.CPU, action, resources={"slot": 1}))
        with ThreadBackend() as backend:
            Executor(backend, capacities={"slot": 1}).run(graph)
        self.assertEqual(state["peak"], 1)

    def test_failure_propagates_before_dependent_action(self):
        graph = TaskGraph()
        called = []

        def fail(context):
            raise ArithmeticError("originating failure")

        graph.add(Task("fail", Lane.CPU, fail))
        graph.add(Task("child", Lane.CPU, lambda c: called.append(True), ("fail",)))
        with ThreadBackend() as backend:
            with self.assertRaisesRegex(ArithmeticError, "originating failure"):
                Executor(backend).run(graph)
        self.assertEqual(called, [])

    def test_context_metadata_and_tracked_work_completion(self):
        waited = []

        class Work:
            def wait(self):
                waited.append(True)

        def communicate(context):
            self.assertEqual(context.lane, Lane.COMM)
            self.assertEqual(context.communication_order, 4)
            context.track_work(Work())
            return 7

        def consume(context):
            self.assertEqual(waited, [True])
            return context.get("comm")

        graph = TaskGraph()
        graph.add(Task("comm", Lane.COMM, communicate, communication_order=4))
        graph.add(Task("consumer", Lane.CPU, consume, ("comm",)))
        with ThreadBackend() as backend:
            result = Executor(backend).run(graph, outputs=("consumer",))
        self.assertEqual(result.outputs["consumer"], 7)

    @patch("tierweave.runtime.fused._unconfirmed_workers", new_callable=list)
    def test_failed_action_drains_all_work_and_preserves_original_error(self, retained):
        waited = []
        action_error = ArithmeticError("action failed after launch")

        class Work:
            def __init__(self, name, error=None):
                self.name = name
                self.error = error

            def wait(self):
                waited.append(self.name)
                if self.error is not None:
                    raise self.error

        def communicate(context):
            context.track_work(Work("first", RuntimeError("cleanup failed")))
            context.track_work(Work("second"))
            raise action_error

        graph = TaskGraph()
        graph.add(Task("comm", Lane.CPU_COMM, communicate, communication_order=0))
        graph.add(Task("consumer", Lane.CPU,
                       lambda c: self.fail("failed work must not reach a consumer"), ("comm",)))
        backend = ThreadBackend()
        retired = []
        backend.retire_on_close(lambda: retired.append(True))
        with self.assertRaises(ArithmeticError) as raised:
            Executor(backend).run(graph)
        self.assertIs(raised.exception, action_error)
        with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
            backend.close()
        self.assertEqual(waited, ["first", "second"])
        self.assertFalse(retired)
        self.assertTrue(retained)

    @patch("tierweave.runtime.fused._unconfirmed_workers", new_callable=list)
    def test_close_drains_remaining_work_after_a_wait_failure(self, retained):
        waited = []
        first_error = RuntimeError("first wait failed")

        class Work:
            def __init__(self, name, error=None):
                self.name = name
                self.error = error

            def wait(self):
                waited.append(self.name)
                if self.error is not None:
                    raise self.error

        def communicate(context):
            context.track_work(Work("first", first_error))
            context.track_work(Work("second", ValueError("second wait failed")))
            context.track_work(Work("third"))
            return 7

        backend = ThreadBackend()
        backend.submit(Task("comm", Lane.COMM, communicate, communication_order=0), {})
        for _ in range(2):
            with self.assertRaises(RuntimeError) as raised:
                backend.close()
            self.assertIs(raised.exception, first_error)
        self.assertEqual(waited, ["first", "second", "third"])
        self.assertTrue(retained)

    def test_last_consumer_keeps_output_alive_until_action_finishes(self):
        import gc
        import weakref

        references = []

        class Payload:
            pass

        def produce(context):
            value = Payload()
            references.append(weakref.ref(value))
            return value

        def consume(context):
            self.assertIs(context.get("producer"), references[0]())
            return 1

        graph = TaskGraph()
        graph.add(Task("producer", Lane.CPU, produce))
        graph.add(Task("a", Lane.CPU, consume, ("producer",)))
        graph.add(Task("b", Lane.CPU, consume, ("producer",)))
        with ThreadBackend() as backend:
            Executor(backend).run(graph)
        gc.collect()
        self.assertIsNone(references[0]())

    def test_task_value_releases_projection_after_last_consumer_during_execution(self):
        import gc
        import weakref

        class Payload:
            pass

        def consume(context):
            value = context.get("projection")
            self.assertIsInstance(value, Payload)
            return weakref.ref(value)

        def check(context):
            gc.collect()
            self.assertIsNone(context.get("consumer")())

        graph = TaskGraph()
        graph.add(Task("source", Lane.CPU, lambda ctx: (Payload(),)))
        graph.add(Task("projection", Lane.CPU, TaskValue("source", item=0), ("source",)))
        graph.add(Task("consumer", Lane.CPU, consume, ("projection",)))
        graph.add(Task("check", Lane.CPU, check, ("consumer",)))
        # A single worker ensures the consumer has released its context before check runs.
        with ThreadBackend(workers=1) as backend:
            Executor(backend).run(graph)

    def test_graph_membership_is_snapshotted_before_actions(self):
        graph = TaskGraph()

        def mutate_original(context):
            graph.add(Task("later", Lane.CPU, lambda c: self.fail("not in this execution")))

        graph.add(Task("original", Lane.CPU, mutate_original))
        with ThreadBackend() as backend:
            result = Executor(backend).run(graph)
        self.assertEqual([span.task_id for span in result.spans], ["original"])
        self.assertIn("later", graph.tasks)

    def test_executor_cannot_be_reentered_from_action(self):
        graph = TaskGraph()
        with ThreadBackend() as backend:
            executor = Executor(backend)

            def nested(context):
                with self.assertRaisesRegex(RuntimeError, "not reentrant"):
                    executor.run(TaskGraph())

            graph.add(Task("outer", Lane.CPU, nested))
            executor.run(graph)

    def test_communication_sequence_overrides_priority(self):
        seen = []
        graph = TaskGraph()
        graph.add(Task("first", Lane.COMM, lambda c: seen.append(1), communication_order=0))
        graph.add(Task("second", Lane.COMM, lambda c: seen.append(2), priority=100,
                       communication_order=1))
        with ThreadBackend() as backend:
            Executor(backend).run(graph)
        self.assertEqual(seen, [1, 2])

    def test_capacity_rejected_before_actions(self):
        graph = TaskGraph()
        graph.add(Task("oversized", Lane.H2D, lambda c: self.fail("must not execute"),
                       resources={"pinned": 9}))
        with ThreadBackend() as backend:
            with self.assertRaisesRegex(ValueError, "exceeds capacity"):
                Executor(backend, capacities={"pinned": 8}).run(graph)

    def test_invalid_executor_configuration_and_closed_backend(self):
        with ThreadBackend() as backend:
            for limits in ({"x": 0}, {"x": .5}, {"x": True}, {"": 1}):
                with self.assertRaises(ValueError):
                    Executor(backend, capacities=limits)
            with self.assertRaises(ValueError):
                Executor(backend, poll_seconds=float("nan"))
        with self.assertRaisesRegex(RuntimeError, "closed"):
            backend.submit(Task("x", Lane.CPU, lambda c: None), {})

    def test_pending_future_can_be_retired_without_losing_failure(self):
        future = Future()
        completion = _FutureCompletion(future)
        completion.discard_value()
        self.assertFalse(completion.done())
        future.set_result(object())
        self.assertTrue(completion.done())
        self.assertIsNone(completion.wait())
        with self.assertRaisesRegex(RuntimeError, "retired"):
            completion.value()
        failed_future = Future()
        failed = _FutureCompletion(failed_future)
        failed.discard_value()
        failed_future.set_exception(ArithmeticError("still delivered"))
        with self.assertRaisesRegex(ArithmeticError, "still delivered"):
            failed.done()

    def test_close_reports_an_unobserved_direct_submission_failure_once(self):
        backend = ThreadBackend()

        def fail(context):
            raise ArithmeticError("direct submission")

        backend.submit(Task("failure", Lane.CPU, fail), {})
        with self.assertRaisesRegex(ArithmeticError, "direct submission"):
            backend.close()
        backend.close()

    def test_failed_retirement_cannot_be_acknowledged_or_replayed(self):
        backend = ThreadBackend()
        retired = []
        failure = RuntimeError("retirement failed")

        def fail():
            retired.append("failed")
            raise failure

        backend.retire_on_close(fail)
        backend.retire_on_close(lambda: retired.append("other"))
        for _ in range(2):
            with self.assertRaises(RuntimeError) as raised:
                backend.close()
            self.assertIs(raised.exception, failure)
        self.assertCountEqual(retired, ["failed", "other"])

    def test_failed_retirement_does_not_accumulate_callers_or_completed_callbacks(self):
        import gc
        import weakref

        backend = ThreadBackend()
        failure = RuntimeError("retirement failed")

        def fail():
            raise failure

        def attempt():
            caller = threading.Event()
            try:
                backend.close()
            except RuntimeError as error:
                self.assertIs(error, failure)
                return weakref.ref(caller)
            self.fail("Failed retirement was acknowledged")

        completed = threading.Event()
        reference = weakref.ref(completed)
        backend.retire_on_close(completed.set)
        backend.retire_on_close(fail)
        del completed
        callers = [attempt() for _ in range(6)]
        gc.collect()
        # The original failure and the latest raise can still have live frames.
        self.assertTrue(all(ref() is None for ref in callers[1:-1]))
        self.assertIsNone(reference())


class SimulationTests(unittest.TestCase):
    def test_same_lane_serializes_and_zero_duration_finishes(self):
        graph = TaskGraph()
        graph.add(Task("zero", Lane.H2D, lambda c: None))
        graph.add(Task("a", Lane.COMPUTE, lambda c: None, estimated_seconds=3))
        graph.add(Task("b", Lane.COMPUTE, lambda c: None, estimated_seconds=4))
        result = simulate(graph)
        self.assertEqual(result.makespan, 7)
        spans = {span.task_id: span for span in result.spans}
        self.assertTrue(spans["a"].end <= spans["b"].start or
                        spans["b"].end <= spans["a"].start)
        self.assertEqual(spans["zero"].start, spans["zero"].end)

    def test_bad_capacity_is_rejected_even_when_unused(self):
        with self.assertRaises(ValueError):
            simulate(TaskGraph(), {"link": -1})

    def test_overlap_and_dependency_critical_path(self):
        graph = TaskGraph()
        graph.add(Task("fwd", Lane.COMPUTE, lambda c: None, estimated_seconds=5))
        graph.add(Task("prefetch", Lane.H2D, lambda c: None, estimated_seconds=3))
        graph.add(Task("next", Lane.COMPUTE, lambda c: None,
                       ("fwd", "prefetch"), estimated_seconds=2))
        result = simulate(graph)
        self.assertEqual(result.makespan, 7)

    def test_shared_link_contention_prevents_fictional_overlap(self):
        graph = TaskGraph()
        graph.add(Task("h2d", Lane.H2D, lambda c: None, estimated_seconds=3,
                       resources={"pcie": 1}))
        graph.add(Task("a2a", Lane.COMM, lambda c: None, estimated_seconds=4,
                       resources={"pcie": 1}, communication_order=0))
        self.assertEqual(simulate(graph, {"pcie": 1}).makespan, 7)
        self.assertEqual(simulate(graph, {"pcie": 2}).makespan, 4)


if __name__ == "__main__":
    unittest.main()
