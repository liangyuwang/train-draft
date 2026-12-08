"""Ordered CUDA completion polling without requiring native CUDA execution."""
from concurrent.futures import Future
import gc
import importlib.util
import unittest
from unittest.mock import Mock
import weakref

from tierweave.core import Lane, Task, TaskGraph
from tierweave.runtime import Executor
from tierweave.runtime.backends.torch import TorchBackend, _CudaCompletion, _FutureCompletion
from tierweave.runtime.fused import _ExecutionLease


class _Stream:
    """Different wrappers can name the same device and native stream handle."""

    def __init__(self, handle, device="cuda:0"):
        self.handle, self.device = handle, device

    def __eq__(self, other):
        return isinstance(other, _Stream) and (self.handle, self.device) == (other.handle, other.device)

    def __hash__(self):
        return hash((self.handle, self.device))


class _Event:
    def __init__(self, ready=False):
        self.ready = ready
        self.queries = 0
        self.waits = 0
        self.query_error = self.wait_error = None

    def query(self):
        self.queries += 1
        if self.query_error is not None:
            raise self.query_error
        return self.ready

    def synchronize(self):
        self.waits += 1
        if self.wait_error is not None:
            raise self.wait_error
        self.ready = True

    def record(self, stream):
        pass


def _completion(stream=None, *, ready=False, error=None, timing=None):
    return _CudaCompletion(_Event(ready), "cuda:0", object(), [object()],
                           error=error, timing=timing, stream=stream)


class CudaCompletionPollingTests(unittest.TestCase):
    def setUp(self):
        self.backend = object.__new__(TorchBackend)

    def poll(self, *completions):
        return list(self.backend._poll_completed((str(index), value)
                                                for index, value in enumerate(completions)))

    def test_blocked_stream_queries_only_its_first_pending_event_each_sweep(self):
        stream = _Stream(1)
        completions = [_completion(stream) for _ in range(32)]
        for _ in range(3):
            self.assertEqual(self.poll(*completions), [])
        self.assertEqual([item.event.queries for item in completions], [3] + [0] * 31)
        self.assertTrue(all(item._retained for item in completions))
        self.assertTrue(all(item.event.waits == 0 for item in completions))

        completions[0].event.ready = True
        self.assertEqual(self.poll(*completions), ["0"])
        self.assertFalse(completions[0]._retained)
        self.assertEqual(completions[1].event.queries, 1)
        self.assertTrue(all(item._retained for item in completions[1:]))

        for item in completions[1:]:
            item.event.ready = True
        self.assertEqual(self.poll(*completions), [str(index) for index in range(32)])
        self.assertEqual(completions[0].event.queries, 4)
        self.assertTrue(all(item._completed and not item._retained for item in completions))

    def test_native_stream_identity_includes_device_and_accepts_distinct_wrappers(self):
        first = _completion(_Stream(7))
        alias = _completion(_Stream(7))
        other_handle = _completion(_Stream(8), ready=True)
        other_device = _completion(_Stream(7, "cuda:1"), ready=True)
        self.assertIsNot(first._stream, alias._stream)
        self.assertEqual(self.poll(first, alias, other_handle, other_device), ["2", "3"])
        self.assertEqual([item.event.queries for item in (first, alias, other_handle, other_device)],
                         [1, 0, 1, 1])

    def test_independent_cpu_future_and_unknown_completion_progress(self):
        blocked = _completion(_Stream(1))
        future = Future()
        future.set_result(42)
        cpu = _FutureCompletion(future)
        unknown = Mock()
        unknown.done.return_value = True
        self.assertEqual(self.poll(blocked, cpu, unknown), ["1", "2"])
        self.assertEqual(cpu.value(), 42)
        unknown.done.assert_called_once_with()
        unknown.wait.assert_not_called()
        self.assertTrue(blocked._retained)

    def test_subclasses_and_missing_stream_keep_their_own_readiness_checks(self):
        class CustomCompletion(_CudaCompletion):
            def done(self):
                self.checked += 1
                return True

        stream = _Stream(1)
        blocked = _completion(stream)
        custom = CustomCompletion(_Event(), "cuda:0", None, [], stream=stream)
        custom.checked = 0
        unbound = _completion(ready=True)
        self.assertEqual(self.poll(blocked, custom, unbound), ["1", "2"])
        self.assertEqual(custom.checked, 1)
        self.assertEqual(unbound.event.queries, 1)

    def test_overridden_backend_submission_keeps_per_completion_polling(self):
        class CustomSubmit(TorchBackend):
            def submit(self, task, dependencies):
                raise AssertionError("No submission is needed for this test")

        class CustomInternalSubmit(TorchBackend):
            def _submit(self, task, dependencies, *, ready=False):
                raise AssertionError("No submission is needed for this test")

        class CustomReadySubmit(TorchBackend):
            def _submit_ready(self, task, dependencies):
                raise AssertionError("No submission is needed for this test")

        for backend_type, override in ((CustomSubmit, None), (CustomInternalSubmit, None),
                                       (CustomReadySubmit, None), (TorchBackend, "submit"),
                                       (TorchBackend, "_submit"), (TorchBackend, "_submit_ready")):
            with self.subTest(backend=backend_type.__name__, override=override):
                backend = object.__new__(backend_type)
                if override is not None:
                    setattr(backend, override, Mock())
                stream = _Stream(1)
                first, second = _completion(stream), _completion(stream)
                self.assertEqual(list(backend._poll_completed((("first", first), ("second", second)))), [])
                self.assertEqual((first.event.queries, second.event.queries), (1, 1))

    def test_stored_action_error_is_not_hidden_behind_a_blocked_stream(self):
        stream = _Stream(1)
        blocked = _completion(stream)
        failure = ValueError("failed native action")
        failed = _completion(stream, error=failure)
        with self.assertRaises(ValueError) as caught:
            self.poll(blocked, failed)
        self.assertIs(caught.exception, failure)
        self.assertTrue(failed._error_observed)
        self.assertEqual(failed.event.queries, 0)
        self.assertTrue(blocked._retained and failed._retained)

    def test_cpu_failure_is_not_hidden_by_an_unfinished_cuda_event(self):
        future = Future()
        future.set_exception(ValueError("CPU producer failed"))
        with self.assertRaisesRegex(ValueError, "CPU producer failed"):
            self.poll(_completion(_Stream(1)), _FutureCompletion(future))

    def test_query_and_drain_failures_keep_unconfirmed_storage(self):
        completion = _completion(_Stream(1))
        completion.event.query_error = RuntimeError("query failed")
        with self.assertRaisesRegex(RuntimeError, "query failed"):
            self.poll(completion)
        self.assertFalse(completion._completed)
        self.assertTrue(completion._retained)

        backend = self.backend
        backend._closed = False
        backend._drain_error = None
        backend._execution_lease = _ExecutionLease()
        backend._pending = [completion]
        backend._pool = Mock()
        backend._communication_pools = {"cpu": Mock(), "device": Mock()}
        backend._release_device = Mock()
        completion.event.wait_error = RuntimeError("drain failed")
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "drain failed"):
                backend.close()
            self.assertTrue(completion._retained)
            self.assertEqual(backend._pending, [completion])
            backend._release_device.assert_not_called()
        self.assertEqual(completion.event.waits, 1)

    def test_completed_prefix_records_timing_and_retires_discarded_storage_once(self):
        stream = _Stream(1)
        profiler, start = Mock(), Mock()
        start.elapsed_time.return_value = 2.5
        first = _completion(stream, ready=True, timing=(profiler, "copy", "d2h", start))
        tail = _completion(stream)
        first.discard_value()
        self.assertTrue(first._retained)
        self.assertEqual(self.poll(first, tail), ["0"])
        self.assertEqual(self.poll(first, tail), ["0"])
        self.assertIsNone(first.wait())
        start.elapsed_time.assert_called_once_with(first.event)
        profiler.record_device.assert_called_once_with("copy", "d2h", 0.0025)
        self.assertEqual(first.event.queries, 1)
        self.assertEqual(first.event.waits, 0)
        self.assertFalse(first._retained)
        self.assertTrue(tail._retained)

    def test_stream_lifetime_covers_consumers_after_event_completion(self):
        stream = _Stream(1)
        reference = weakref.ref(stream)
        completion = _completion(stream, ready=True)
        del stream
        self.poll(completion)
        gc.collect()
        self.assertIs(reference(), completion._stream)
        del completion
        gc.collect()
        self.assertIsNone(reference())

    def test_executor_releases_ready_prefix_without_waiting_for_same_stream_tail(self):
        from tests.test_fused_runtime import backend_fixture

        backend, cuda, _ = backend_fixture()
        events = [_Event(), _Event(), _Event(ready=True)]
        cuda.Event = Mock(side_effect=events)
        progressed = set()

        def tail(context):
            events[0].ready = True

        def progress(name):
            self.assertTrue(events[0].ready)
            self.assertFalse(events[1].ready)
            progressed.add(name)
            if len(progressed) == 2:
                events[1].ready = True
            return 9

        graph = TaskGraph()
        graph.add(Task("first", Lane.COMPUTE, lambda ctx: 3,
                       priority=30, resources={"slot": 1}))
        graph.add(Task("tail", Lane.COMPUTE, tail, ("first",), priority=20))
        graph.add(Task("cpu", Lane.CPU, lambda ctx: progress("cpu"), ("first",), priority=40))
        graph.add(Task("reuse", Lane.H2D, lambda ctx: progress("resource"),
                       priority=10, resources={"slot": 1}))
        with backend:
            result = Executor(backend, capacities={"slot": 1}, poll_seconds=0).run(graph, outputs=("cpu",))
        self.assertEqual(result.outputs["cpu"], 9)
        self.assertEqual(progressed, {"cpu", "resource"})
        self.assertTrue(all(event.waits == 0 for event in events))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class NativeCudaCompletionTests(unittest.TestCase):
    def test_same_stream_chain_cross_stream_copy_and_cpu_read(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("NVIDIA GPU execution is unavailable")
        source = torch.arange(1024, dtype=torch.float32, pin_memory=True)
        target = torch.empty_like(source, pin_memory=True)
        graph = TaskGraph()
        graph.add(Task("load", Lane.H2D, lambda ctx: source.to("cuda", non_blocking=True)))
        graph.add(Task("first", Lane.COMPUTE, lambda ctx: ctx.get("load") * 2, ("load",)))
        graph.add(Task("second", Lane.COMPUTE, lambda ctx: ctx.get("first") + 1, ("first",)))

        def copy(context):
            context.retain(target)
            target.copy_(context.get("second"), non_blocking=True)
            return target

        graph.add(Task("copy", Lane.D2H, copy, ("second",)))
        graph.add(Task("read", Lane.CPU, lambda ctx: ctx.get("copy").clone(), ("copy",)))
        with TorchBackend("cuda") as backend:
            result = Executor(backend).run(graph, outputs=("read",))
        torch.testing.assert_close(result.outputs["read"], source * 2 + 1)


if __name__ == "__main__":
    unittest.main()
