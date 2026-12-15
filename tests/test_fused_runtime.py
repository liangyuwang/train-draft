"""Fused scheduling/completion contract definitions, without numerical kernels.

These tests use explicit event and worker fixtures. They do not establish CUDA
or remote-protocol correctness and are not executed by source-only validation.
"""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
import gc
from threading import Barrier, Event
from types import MappingProxyType, ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

from tierweave.compiler import certify_distributed_graphs
from tierweave.core import (
    CommunicationCall, FusedOpContract, Lane, ParallelMesh, SchedulingPolicy, Task, TaskGraph,
)
from tierweave.benchmarking import simulate
from tierweave.runtime import Executor, FusedImplementation, ThreadBackend, TorchBackend
from tierweave.runtime.backends.torch import _FutureCompletion
from tierweave.runtime.fused import _ExecutionLease


def contract(*, ordering="completion", protocol="test.fused.v1", domain="test.domain"):
    return FusedOpContract(protocol, "world", "float32[4]",
                           ordering=ordering, launch_domain=domain if ordering == "launch" else None)


def certified(tasks, *, capacities=None, max_in_flight=64):
    graph = TaskGraph(scheduling=SchedulingPolicy(capacities or {}, max_in_flight))
    for task in tasks:
        graph.add(task)
    manifest = tuple(CommunicationCall(task.communication_order, "world", "fused", (), "fused",
                                       fused=task.fused)
                     for task in sorted(tasks, key=lambda task: task.communication_order))
    return certify_distributed_graphs(ParallelMesh(1, 1), {0: graph}, {0: manifest})[0]


class _Event:
    def __init__(self, log, remaining=0):
        self.log = log
        self.remaining = remaining
        self.ready = remaining == 0

    def record(self, stream):
        self.log.append(("record", stream.lane))

    def query(self):
        if self.remaining is not None and self.remaining > 0:
            self.remaining -= 1
            self.ready = self.remaining == 0
        return self.ready

    def synchronize(self):
        self.log.append(("synchronize",))
        self.ready = True


class _Stream:
    def __init__(self, lane, log):
        self.lane, self.log = lane, log

    def wait_event(self, event):
        self.log.append(("wait_event", self.lane, event))


class _Cuda:
    def __init__(self, log, delays=()):
        self.log, self.delays = log, list(delays)
        self.events = []

    def device(self, device):
        return nullcontext()

    def stream(self, stream):
        return nullcontext()

    def Event(self):
        event = _Event(self.log, self.delays.pop(0) if self.delays else 0)
        self.events.append(event)
        return event


def backend_fixture(implementations=(), *, device="cuda", delays=()):
    """Build the backend's control-plane state without importing torch."""
    backend = object.__new__(TorchBackend)
    log = []
    cuda = _Cuda(log, delays)
    backend.torch = SimpleNamespace(cuda=cuda)
    backend.device = SimpleNamespace(type=device)
    backend._streams = {lane: _Stream(lane, log) for lane in Lane if lane not in {Lane.CPU, Lane.CPU_COMM}}
    backend._execution_lease = _ExecutionLease()
    backend._pool = backend._execution_lease.worker_pool(2, "test-cpu")
    backend._communication_pools = {
        domain: backend._execution_lease.worker_pool(1, f"test-{domain}-comm")
        for domain in ("cpu", "device")
    }
    backend._pending = []
    backend._last_cpu_communication = {}
    backend._fused_implementations = MappingProxyType({item.protocol: item for item in implementations})
    return backend, cuda, log


class FusedRuntimeTests(unittest.TestCase):
    @patch("tierweave.runtime.fused._unconfirmed_workers", new_callable=list)
    def test_false_wait_blocks_consumers_and_keeps_worker_storage(self, retained):
        class Payload:
            pass

        for create in (ThreadBackend, lambda: backend_fixture(device="cpu")[0]):
            for caught in (False, True):
                backend = create()
                with self.subTest(backend=type(backend).__name__, caught=caught):
                    log, references = [], []

                    def incomplete():
                        log.append("incomplete")
                        return False

                    def action(ctx):
                        payload, output = Payload(), Payload()
                        references.extend((weakref.ref(payload), weakref.ref(output)))
                        ctx.retain(payload)
                        ctx.track_work(SimpleNamespace(wait=incomplete))
                        if caught:
                            try:
                                ctx.join_works()
                            except RuntimeError:
                                pass
                        ctx.track_work(SimpleNamespace(wait=lambda: log.append("remaining")))
                        return output

                    graph = TaskGraph()
                    graph.add(Task("produce", Lane.CPU, action))
                    graph.add(Task("use", Lane.CPU, lambda ctx: log.append("use"), ("produce",)))
                    backend.retire_on_close(lambda: log.append("retire"))
                    with self.assertRaisesRegex(RuntimeError, "False") as raised:
                        Executor(backend).run(graph)
                    for _ in range(2):
                        with self.assertRaises(RuntimeError) as closed:
                            backend.close()
                        self.assertIs(closed.exception, raised.exception)
                    self.assertEqual(log, ["incomplete", "remaining"])
                    gc.collect()
                    self.assertTrue(all(reference() is not None for reference in references))
                    self.assertIs(retained[-1][1], references[1]())

    @patch("tierweave.runtime.fused._unconfirmed_workers", new_callable=list)
    def test_unobserved_worker_failure_remains_visible_when_its_wait_also_fails(self, retained):
        for backend in (ThreadBackend(), backend_fixture(device="cpu")[0]):
            original = ArithmeticError("launch failed")

            def action(ctx):
                ctx.track_work(SimpleNamespace(wait=lambda: False))
                raise original

            backend.submit(Task("direct", Lane.CPU, action), {})
            with self.assertRaisesRegex(RuntimeError, "False") as raised:
                backend.close()
            self.assertIs(raised.exception.__cause__, original)
            self.assertTrue(retained)

    def test_work_failure_survives_local_cuda_event_and_keeps_device_claim(self):
        for outcome in (False, TimeoutError("remote wait timed out")):
            trace = []

            def wait():
                trace.append("wait")
                if outcome is False:
                    return False
                raise outcome

            def action(ctx):
                ctx.retain(storage)
                ctx.track_work(SimpleNamespace(wait=wait))
                ctx.track_work(SimpleNamespace(wait=lambda: trace.append("remaining")))

            def finalize(ctx):
                ctx.track_work(SimpleNamespace(wait=lambda: trace.append("final")))

            storage = object()
            implementation = FusedImplementation("test.fused.v1", finalize)
            backend, cuda, _ = backend_fixture((implementation,), delays=(None,))
            backend.retire_on_close(lambda: trace.append("retire"))
            task = Task("fused", Lane.COMPUTE, action, communication_order=0, fused=contract())
            with self.subTest(outcome=outcome), patch.object(backend, "_release_device") as release:
                with self.assertRaises((RuntimeError, TimeoutError)) as raised:
                    backend.submit(task, {})
                if outcome is not False:
                    self.assertIs(raised.exception, outcome)
                for _ in range(2):
                    with self.assertRaises(type(raised.exception)) as closed:
                        backend.close()
                    self.assertIs(closed.exception, raised.exception)
                self.assertEqual(trace, ["wait", "remaining", "final"])
                self.assertTrue(cuda.events[0].ready)
                completion, = backend._pending
                self.assertFalse(completion._completed)
                self.assertTrue(any(storage in getattr(item, "retained", ()) for item in completion._retained))
                release.assert_not_called()

    def test_direct_worker_cannot_wait_for_its_own_backend_to_close(self):
        for backend in (ThreadBackend(), backend_fixture(device="cpu")[0]):
            with self.subTest(backend=type(backend).__name__), backend:
                for lane in (Lane.CPU, Lane.CPU_COMM, Lane.COMM):
                    submitted = Event()

                    def action(ctx):
                        self.assertTrue(submitted.wait(5))
                        with self.assertRaisesRegex(RuntimeError, "worker"):
                            ctx.backend.close()

                    task = Task("direct", lane, action, communication_order=None if lane is Lane.CPU else 0)
                    completion = backend.submit(task, {})
                    # Intercept a self-wait so a regression fails instead of hanging.
                    wait = completion.wait
                    with patch.object(completion, "wait", side_effect=AssertionError("worker waited on itself")):
                        submitted.set()
                        wait()
                Executor(backend).run(TaskGraph())

    def test_concurrent_close_cannot_acknowledge_unfinished_work_or_retirement(self):
        for backend in (ThreadBackend(), backend_fixture(device="cpu")[0]):
            with self.subTest(backend=type(backend).__name__), ThreadPoolExecutor(1) as callers:
                waiting, finish, retired = Event(), Event(), Event()

                def retire():
                    with self.assertRaisesRegex(RuntimeError, "close.*in progress"):
                        backend.close()
                    retired.set()

                def action(ctx):
                    if not finish.wait(5):
                        raise AssertionError("Test did not release its blocked action")
                    # A worker submitted before close may still acquire a lease.
                    ctx.backend.retire_on_close(retire)

                task = Task("direct", Lane.CPU, action)
                completion = backend.submit(task, {})
                wait = completion.wait

                def blocked_wait():
                    waiting.set()
                    return wait()

                with patch.object(completion, "wait", blocked_wait):
                    closing = callers.submit(backend.close)
                    try:
                        self.assertTrue(waiting.wait(5))
                        with self.assertRaisesRegex(RuntimeError, "close.*in progress"):
                            backend.close()
                        with self.assertRaisesRegex(RuntimeError, "closed"):
                            backend.submit(task, {})
                        self.assertFalse(retired.is_set())
                    finally:
                        finish.set()
                    closing.result(5)
                self.assertTrue(retired.is_set())
                with self.assertRaisesRegex(RuntimeError, "drained"):
                    backend.retire_on_close(retire)
                backend.close()

    def test_overlapping_close_does_not_mask_unconfirmed_native_completion(self):
        backend, cuda, _ = backend_fixture(delays=(None,))
        retired, waiting, finish = Event(), Event(), Event()
        backend.retire_on_close(retired.set)
        completion = backend.submit(Task("direct", Lane.COMPUTE, lambda ctx: None), {})
        failure = RuntimeError("native completion failed")

        def synchronize():
            waiting.set()
            if not finish.wait(5):
                raise AssertionError("Test did not release synchronization")
            raise failure

        with patch.object(cuda.events[0], "synchronize", synchronize), ThreadPoolExecutor(1) as callers:
            closing = callers.submit(backend.close)
            try:
                self.assertTrue(waiting.wait(5))
                with self.assertRaisesRegex(RuntimeError, "close.*in progress"):
                    backend.close()
            finally:
                finish.set()
            self.assertIs(closing.exception(5), failure)
        with self.assertRaises(RuntimeError) as raised:
            backend.close()
        self.assertIs(raised.exception, failure)
        self.assertEqual(backend._pending, [completion])
        self.assertTrue(completion._retained)
        self.assertFalse(retired.is_set())

    def test_backend_ownership_rejects_parallel_executors_and_foreign_submissions(self):
        started, finish = Event(), Event()
        seen = []

        def action(ctx):
            seen.append("first")
            started.set()
            if not finish.wait(5):
                raise AssertionError("Test did not release its blocked action")

        implementation = FusedImplementation("test.fused.v1", lambda ctx: None)
        graph = certified([Task("first", Lane.COMPUTE, action,
                                communication_order=0, fused=contract())])
        other = certified([Task("other", Lane.COMPUTE, lambda ctx: seen.append("other"),
                                communication_order=0, fused=contract())])
        with backend_fixture((implementation,))[0] as backend:
            with ThreadPoolExecutor(max_workers=1) as callers:
                running = callers.submit(Executor(backend).run, graph)
                try:
                    self.assertTrue(started.wait(5))
                    with self.assertRaisesRegex(RuntimeError, "active execution"):
                        Executor(backend).run(other)
                    with self.assertRaisesRegex(RuntimeError, "active execution"):
                        backend.close()
                    with self.assertRaisesRegex(RuntimeError, "execution owner"):
                        backend.submit(other.tasks["other"], {})
                finally:
                    finish.set()
                running.result(timeout=5)
            Executor(backend).run(other)
        self.assertEqual(seen, ["first", "other"])

    def test_nested_executor_is_rejected_without_disrupting_owner(self):
        implementation = FusedImplementation("test.fused.v1", lambda ctx: None)

        def action(ctx):
            with self.assertRaisesRegex(RuntimeError, "active execution"):
                Executor(ctx.backend).run(TaskGraph())
            return 3

        graph = certified([Task("first", Lane.COMPUTE, action,
                                communication_order=0, fused=contract())])
        with backend_fixture((implementation,))[0] as backend:
            for _ in range(2):
                self.assertEqual(Executor(backend).run(graph, outputs=("first",)).outputs["first"], 3)

    def test_validation_rejection_releases_backend_ownership(self):
        seen = []
        implementation = FusedImplementation("test.fused.v1", lambda ctx: None)
        graph = certified([Task("first", Lane.COMPUTE, lambda ctx: seen.append(True),
                                communication_order=0, fused=contract())])
        invalid = graph.copy()
        invalid.fused_certificate = None
        with backend_fixture((implementation,))[0] as backend:
            executor = Executor(backend)
            with self.assertRaisesRegex(ValueError, "certification"):
                executor.run(invalid)
            with self.assertRaisesRegex(ValueError, "Unknown output"):
                executor.run(graph, outputs=("missing",))
            executor.run(graph)
        self.assertEqual(seen, [True])

    def test_execution_failure_blocks_new_graphs_until_close_drains_pending(self):
        seen = []

        def fail(ctx):
            raise ArithmeticError("original failure")

        implementation = FusedImplementation("test.fused.v1", lambda ctx: None)
        failed = certified([Task("failure", Lane.COMPUTE, fail,
                                 communication_order=0, fused=contract())])
        later = certified([Task("later", Lane.COMPUTE, lambda ctx: seen.append(True),
                                communication_order=0, fused=contract())])
        backend, cuda, log = backend_fixture((implementation,), delays=(None,))
        with backend:
            with self.assertRaisesRegex(ArithmeticError, "original failure"):
                Executor(backend).run(failed)
            self.assertFalse(cuda.events[0].ready)
            self.assertTrue(backend._pending[0]._retained)
            with self.assertRaisesRegex(RuntimeError, "Backend execution failed"):
                Executor(backend).run(later)
            with self.assertRaisesRegex(RuntimeError, "Backend execution failed"):
                backend.submit(later.tasks["later"], {})
            self.assertEqual(seen, [])
        self.assertTrue(cuda.events[0].ready)
        self.assertIn(("synchronize",), log)

    def test_prior_direct_work_must_finish_before_executor_takes_ownership(self):
        backend, cuda, _ = backend_fixture(delays=(None,))
        with backend:
            backend.submit(Task("direct", Lane.COMPUTE, lambda ctx: None), {})
            with self.assertRaisesRegex(RuntimeError, "prior backend work is unfinished"):
                Executor(backend).run(TaskGraph())
            cuda.events[0].ready = True
            Executor(backend).run(TaskGraph())

    def test_cpu_worker_can_read_stream_but_cannot_start_another_executor(self):
        backend, _, _ = backend_fixture()

        def worker(ctx):
            self.assertIs(ctx.backend.stream(Lane.COMPUTE), backend._streams[Lane.COMPUTE])
            with self.assertRaisesRegex(RuntimeError, "active execution"):
                Executor(ctx.backend).run(TaskGraph())

        graph = TaskGraph()
        graph.add(Task("worker", Lane.CPU, worker))
        with backend:
            Executor(backend).run(graph)

    def test_thread_backend_also_rejects_another_executor_inside_its_worker(self):
        graph = TaskGraph()

        def worker(ctx):
            with self.assertRaisesRegex(RuntimeError, "active execution"):
                Executor(ctx.backend).run(TaskGraph())

        graph.add(Task("worker", Lane.CPU, worker))
        with ThreadBackend(workers=1) as backend:
            Executor(backend).run(graph)
            Executor(backend).run(TaskGraph())

    def test_scheduled_independent_cpu_tasks_run_on_two_workers(self):
        # A completion FIFO would strand the first worker at this rendezvous;
        # neither action can finish until both have actually started running.
        rendezvous = Barrier(2, timeout=5)
        graph = TaskGraph(scheduling=SchedulingPolicy(max_in_flight=2))

        def work(ctx):
            rendezvous.wait()
            return ctx.task_id

        for key in ("stage_a", "stage_b"):
            graph.add(Task(key, Lane.CPU, work))
        with backend_fixture()[0] as backend:
            result = Executor(backend, max_in_flight=2).run(
                graph, outputs=("stage_a", "stage_b"))
        self.assertEqual(dict(result.outputs), {"stage_a": "stage_a", "stage_b": "stage_b"})

    def test_cpu_data_dependency_waits_for_worker_completion(self):
        graph = TaskGraph(scheduling=SchedulingPolicy(max_in_flight=2))
        completed = Event()

        def accumulate(ctx):
            completed.set()
            return 3

        def consume(ctx):
            self.assertTrue(completed.is_set())
            return ctx.get("accumulate") + 4

        graph.add(Task("accumulate", Lane.CPU, accumulate))
        graph.add(Task("consume", Lane.CPU, consume, ("accumulate",)))
        with backend_fixture()[0] as backend:
            result = Executor(backend, max_in_flight=2).run(graph, outputs=("consume",))
        self.assertEqual(result.outputs["consume"], 7)

    def test_fused_custom_backend_must_provide_execution_ownership_hooks(self):
        graph = certified([Task("first", Lane.COMPUTE, lambda ctx: self.fail("must not run"),
                                communication_order=0, fused=contract())])
        backend = SimpleNamespace(validate_graph=lambda graph: None)
        with self.assertRaisesRegex(ValueError, "execution ownership hooks"):
            Executor(backend).run(graph)

    def test_registrations_are_snapshotted_and_duplicate_protocols_are_rejected(self):
        lanes = [Lane.COMPUTE]
        implementation = FusedImplementation("test.fused.v1", lambda ctx: None, lanes=lanes)
        lanes.append(Lane.COMM)
        self.assertEqual(implementation.lanes, (Lane.COMPUTE,))
        registrations = [implementation]
        tensor_module = ModuleType("torch")
        tensor_module.device = lambda name: SimpleNamespace(type="cpu")
        tensor_module.Tensor = type("Tensor", (), {})
        tensor_module.get_rng_state = lambda: None
        tensor_module.set_rng_state = lambda state: None
        tensor_module.random = SimpleNamespace(fork_rng=lambda **kwargs: nullcontext())
        with patch.dict("sys.modules", {"torch": tensor_module}):
            with TorchBackend("cpu", fused_implementations=registrations) as backend:
                registrations.clear()
                self.assertIs(backend.fused_implementations[implementation.protocol], implementation)
                with self.assertRaises(TypeError):
                    backend.fused_implementations["other"] = implementation
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                TorchBackend("cpu", fused_implementations=(implementation, implementation))

    def test_backend_support_is_checked_for_the_entire_graph_before_actions(self):
        seen = []
        supported = FusedImplementation("test.fused.v1", lambda ctx: None)
        tasks = [
            Task("first", Lane.COMPUTE, lambda ctx: seen.append("first"), communication_order=0, fused=contract()),
            Task("missing", Lane.AUX_COMPUTE, lambda ctx: seen.append("missing"), communication_order=1,
                 fused=contract(protocol="missing.v1")),
        ]
        with backend_fixture((supported,))[0] as backend:
            with self.assertRaisesRegex(ValueError, "no registered fused implementation"):
                Executor(backend).run(certified(tasks))
        self.assertEqual(seen, [])

    def test_missing_communication_order_rejects_before_any_action_and_on_direct_submit(self):
        for lane in (Lane.COMM, Lane.CPU_COMM):
            with self.subTest(lane=lane), backend_fixture(device="cpu")[0] as backend:
                seen = []
                graph = TaskGraph()
                graph.add(Task("first", Lane.CPU, lambda ctx: seen.append("first")))
                task = Task("comm", lane, lambda ctx: seen.append("comm"), ("first",))
                ordered = replace(task, communication_order=0)
                graph.add(ordered)
                backend.validate_graph(graph)
                graph.tasks["comm"] = task
                executor = Executor(backend)
                with self.assertRaisesRegex(ValueError, "communication_order"):
                    executor.run(graph)
                self.assertEqual(seen, [])
                with self.assertRaisesRegex(ValueError, "communication_order"):
                    backend.submit(replace(task, dependencies=()), {})

                graph.tasks["comm"] = ordered
                executor.run(graph)
                self.assertEqual(seen, ["first", "comm"])

    def test_absent_or_stale_certificate_rejects_before_action(self):
        seen = []
        task = Task("fused", Lane.COMPUTE, lambda ctx: seen.append(True),
                    communication_order=0, fused=contract())
        implementation = FusedImplementation("test.fused.v1", lambda ctx: None)
        for mutate in (lambda graph: setattr(graph, "fused_certificate", None),
                       lambda graph: graph.tasks.update(fused=replace(task, priority=9))):
            graph = certified([task])
            mutate(graph)
            with backend_fixture((implementation,))[0] as backend:
                with self.assertRaisesRegex(ValueError, "certification"):
                    Executor(backend).run(graph)
        self.assertEqual(seen, [])

    def test_certified_admission_limits_must_match_executor(self):
        seen = []
        task = Task("fused", Lane.COMPUTE, lambda ctx: seen.append(True),
                    resources={"network": 1}, communication_order=0, fused=contract())
        graph = certified([task], capacities={"network": 1}, max_in_flight=2)
        implementation = FusedImplementation("test.fused.v1", lambda ctx: None)
        for capacities, limit in (({"network": 2}, 2), ({"network": 1}, 1)):
            with backend_fixture((implementation,))[0] as backend:
                with self.assertRaisesRegex(ValueError, "scheduling policy"):
                    Executor(backend, capacities=capacities, max_in_flight=limit).run(graph)
        self.assertEqual(seen, [])

    def test_unknown_backend_and_thread_backend_cannot_run_fused_actions(self):
        task = Task("fused", Lane.COMPUTE, lambda ctx: self.fail("must not run"),
                    communication_order=0, fused=contract())
        graph = certified([task])
        with self.assertRaisesRegex(ValueError, "explicitly validate"):
            Executor(SimpleNamespace()).run(graph)
        with ThreadBackend() as backend:
            with self.assertRaisesRegex(ValueError, "does not implement"):
                Executor(backend).run(graph)

    def test_launch_domain_and_cpu_launch_support_require_explicit_registration(self):
        task = Task("fused", Lane.COMPUTE, lambda ctx: self.fail("must not run"),
                    communication_order=0, fused=contract(ordering="launch"))
        graph = certified([task])
        for device, domain in (("cuda", None), ("cuda", "different"), ("cpu", "test.domain")):
            implementation = FusedImplementation("test.fused.v1", lambda ctx: None, launch_domain=domain)
            with backend_fixture((implementation,), device=device)[0] as backend:
                with self.assertRaises(ValueError):
                    Executor(backend).run(graph)

    def test_registered_lane_is_enforced(self):
        task = Task("fused", Lane.AUX_COMPUTE, lambda ctx: self.fail("must not run"),
                    communication_order=0, fused=contract())
        implementation = FusedImplementation("test.fused.v1", lambda ctx: None, lanes=(Lane.COMPUTE,))
        with backend_fixture((implementation,))[0] as backend:
            with self.assertRaisesRegex(ValueError, "does not support lane"):
                Executor(backend).run(certified([task]))

    def test_launch_edge_is_not_a_value_or_device_completion_wait(self):
        implementation = FusedImplementation("test.fused.v1", lambda ctx: None, launch_domain="test.domain")
        backend, cuda, log = backend_fixture((implementation,), delays=(None, 0))

        def second(ctx):
            self.assertEqual(dict(ctx.values), {})
            self.assertFalse(cuda.events[0].ready)
            cuda.events[0].ready = True
            return 2

        tasks = [
            Task("first", Lane.COMPUTE, lambda ctx: 1, communication_order=0, fused=contract(ordering="launch")),
            Task("second", Lane.AUX_COMPUTE, second, communication_order=1, fused=contract(ordering="launch")),
        ]
        with backend:
            result = Executor(backend, poll_seconds=0).run(certified(tasks), outputs=("second",))
        self.assertEqual(result.outputs["second"], 2)
        self.assertFalse(any(item[0] == "wait_event" for item in log))

    def test_same_stream_launches_preserve_order_without_redundant_event_wait(self):
        implementation = FusedImplementation("test.fused.v1", lambda ctx: None, launch_domain="test.domain")
        tasks = [Task(name, Lane.COMPUTE, lambda ctx: None, communication_order=index,
                      fused=contract(ordering="launch")) for index, name in enumerate(("first", "second"))]
        backend, cuda, log = backend_fixture((implementation,))
        with backend:
            Executor(backend).run(certified(tasks))
        self.assertEqual([item for item in log if item[0] == "record"],
                         [("record", Lane.COMPUTE), ("record", Lane.COMPUTE)])
        self.assertFalse(any(item[0] == "wait_event" for item in log))

    def test_resource_reservation_lasts_until_actual_event_completion(self):
        implementation = FusedImplementation("test.fused.v1", lambda ctx: None, launch_domain="test.domain")
        backend, cuda, _ = backend_fixture((implementation,), delays=(8, 0))

        def second(ctx):
            self.assertTrue(cuda.events[0].ready)

        tasks = [
            Task("first", Lane.COMPUTE, lambda ctx: None, resources={"network": 1},
                 communication_order=0, fused=contract(ordering="launch")),
            Task("second", Lane.AUX_COMPUTE, second, resources={"network": 1},
                 communication_order=1, fused=contract(ordering="launch")),
        ]
        with backend:
            Executor(backend, capacities={"network": 1}, poll_seconds=0).run(
                certified(tasks, capacities={"network": 1}))

    def test_finalizer_and_all_work_joins_precede_event_including_action_failure(self):
        for fail in (False, True):
            log = []

            class Work:
                def __init__(self, name):
                    self.name = name

                def wait(self):
                    log.append(self.name)

            def action(ctx):
                log.append("action")
                ctx.track_work(Work("action_work"))
                if fail:
                    raise ArithmeticError("original action failure")
                return 7

            def finalize(ctx):
                self.assertIsNotNone(ctx.fused)
                log.append("finalize")
                ctx.track_work(Work("finalizer_work"))
                if fail:
                    raise ValueError("later cleanup failure")

            implementation = FusedImplementation("test.fused.v1", finalize)
            backend, cuda, _ = backend_fixture((implementation,))
            cuda.log = log
            task = Task("fused", Lane.COMPUTE, action, communication_order=0, fused=contract())
            failure = self.assertRaisesRegex(ValueError, "later cleanup failure") if fail else nullcontext()
            with failure, backend:
                if fail:
                    with self.assertRaisesRegex(ArithmeticError, "original action failure"):
                        backend.submit(task, {})
                    self.assertTrue(backend._pending[0]._retained)
                else:
                    self.assertEqual(backend.submit(task, {}).wait(), 7)
            self.assertEqual(log[:5], ["action", "action_work", "finalize", "finalizer_work",
                                      ("record", Lane.COMPUTE)])

    def test_cpu_completion_finalizes_before_future_becomes_ready(self):
        seen = []
        implementation = FusedImplementation("test.fused.v1", lambda ctx: seen.append("finalized"))
        task = Task("fused", Lane.COMPUTE, lambda ctx: seen.append("action"),
                    communication_order=0, fused=contract())
        with backend_fixture((implementation,), device="cpu")[0] as backend:
            backend.submit(task, {}).wait()
        self.assertEqual(seen, ["action", "finalized"])

    def test_cpu_compute_lane_communication_waits_for_previous_worker_completion(self):
        implementation = FusedImplementation("test.fused.v1", lambda ctx: None)
        task = Task("fused", Lane.COMPUTE, lambda ctx: self.fail("must not run"),
                    communication_order=1, fused=contract())
        with backend_fixture((implementation,), device="cpu")[0] as backend:
            previous = Future()
            backend._last_cpu_communication[task.communication_domain] = _FutureCompletion(previous)
            self.assertFalse(backend.can_submit(task, ()))
            previous.set_result(None)
            self.assertTrue(backend.can_submit(task, ()))

    def test_simulation_observes_launch_edges_without_inventing_completion_edges(self):
        tasks = [
            Task("first", Lane.COMPUTE, lambda ctx: None, estimated_seconds=5,
                 communication_order=0, fused=contract(ordering="launch")),
            Task("second", Lane.AUX_COMPUTE, lambda ctx: None, estimated_seconds=3, priority=100,
                 communication_order=1, fused=contract(ordering="launch")),
        ]
        result = simulate(certified(tasks))
        self.assertEqual(result.makespan, 5)
        self.assertEqual({span.start for span in result.spans}, {0})
        serial = simulate(certified([tasks[0], replace(tasks[1], lane=Lane.COMPUTE)]))
        self.assertEqual(serial.makespan, 8)


if __name__ == "__main__":
    unittest.main()
