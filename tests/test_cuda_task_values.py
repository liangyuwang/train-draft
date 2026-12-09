"""Native completion routing for logical values, with optional GPU numerics.

The event/stream fixture exercises ordering without importing Torch. It does
not measure device performance or establish overlap on actual hardware.
"""
from concurrent.futures import ThreadPoolExecutor
import gc
import importlib.util
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

from tierweave.core import Lane, SchedulingPolicy, Task, TaskGraph
from tierweave.core.task_values import TaskValue
from tierweave.runtime import Executor, TorchBackend
from tests.test_fused_runtime import backend_fixture


class _Payload:
    pass


class CudaTaskValueRoutingTests(unittest.TestCase):
    def run_pending_source(self, graph, backend, cuda, consumer_entered):
        """Allow cleanup if a regression incorrectly waits before the consumer."""
        with ThreadPoolExecutor(max_workers=1) as caller:
            running = caller.submit(Executor(backend, poll_seconds=0).run, graph, outputs=("consumer",))
            progressed = consumer_entered.wait(5)
            if not progressed:
                for event in cuda.events:
                    event.ready = True
            result = running.result(timeout=5)
        self.assertTrue(progressed, "device consumer waited on the host for its source")
        return result

    def test_long_alias_chain_forwards_native_wait_without_host_polling(self):
        backend, cuda, log = backend_fixture(delays=(None,))
        marker = object()
        entered = threading.Event()
        observed = {}
        graph = TaskGraph(scheduling=SchedulingPolicy())
        graph.add(Task("source", Lane.H2D, lambda context: marker))
        previous = "source"
        for index in range(32):
            current = f"alias{index:02}"
            graph.add(Task(current, Lane.COMPUTE, TaskValue(previous), (previous,)))
            previous = current

        def consume(context):
            observed["pending"] = not cuda.events[0].ready
            observed["queries_before_consumer"] = cuda.events[0].query.call_count
            observed["value"] = context.get(previous)
            entered.set()
            cuda.events[0].ready = True
            return context.get(previous)

        graph.add(Task("consumer", Lane.D2H, consume, (previous,)))
        original_event = cuda.Event

        def make_event():
            event = original_event()
            event.query = Mock(wraps=event.query)
            return event

        with backend, patch.object(cuda, "Event", side_effect=make_event):
            result = self.run_pending_source(graph, backend, cuda, entered)
        self.assertIs(result.outputs["consumer"], marker)
        self.assertIs(observed["value"], marker)
        self.assertTrue(observed["pending"])
        self.assertEqual(observed["queries_before_consumer"], 0)
        self.assertEqual(len(cuda.events), 2)
        self.assertEqual(cuda.events[0].query.call_count, 1)
        self.assertEqual([entry for entry in log if entry[0] == "record"],
                         [("record", Lane.H2D), ("record", Lane.D2H)])
        self.assertEqual([entry for entry in log if entry[0] == "wait_event"],
                         [("wait_event", Lane.D2H, cuda.events[0])])

    def test_effective_lane_fifo_preserves_wait_through_logical_node(self):
        backend, cuda, log = backend_fixture(delays=(None,))
        entered = threading.Event()
        observed = {}
        graph = TaskGraph(scheduling=SchedulingPolicy())
        graph.add(Task("a.source", Lane.H2D, lambda context: 5))
        graph.add(Task("b.value", Lane.COMPUTE, TaskValue("a.source"), ("a.source",)))

        def consume(context):
            observed["pending"] = not cuda.events[0].ready
            observed["inherited"] = context.get("b.value")
            entered.set()
            cuda.events[0].ready = True
            return 7

        # The certified lane FIFO, rather than a declared data edge, orders
        # this real operation after the logical COMPUTE node.
        graph.add(Task("consumer", Lane.COMPUTE, consume))
        self.assertEqual(graph.tasks["consumer"].dependencies, ())
        self.assertIn("b.value", graph.execution_plan().dependencies["consumer"])
        with backend:
            result = self.run_pending_source(graph, backend, cuda, entered)
        self.assertEqual(result.outputs["consumer"], 7)
        self.assertTrue(observed["pending"])
        self.assertEqual(observed["inherited"], 5)
        self.assertEqual(len(cuda.events), 2)
        self.assertIn(("wait_event", Lane.COMPUTE, cuda.events[0]), log)

    def test_cpu_join_keeps_all_actual_completion_dependencies(self):
        backend, cuda, log = backend_fixture(delays=(0, 8))
        observed = []
        graph = TaskGraph(scheduling=SchedulingPolicy())
        graph.add(Task("a", Lane.H2D, lambda context: 2))
        graph.add(Task("b", Lane.D2H, lambda context: 3))
        graph.add(Task("join", Lane.CPU, TaskValue(), ("a", "b")))

        def consume(context):
            observed.append(tuple(event.ready for event in cuda.events))
            return context.get("join")

        graph.add(Task("consumer", Lane.CPU, consume, ("join",)))
        with backend, patch.object(backend._pool, "submit", wraps=backend._pool.submit) as submit:
            result = Executor(backend, poll_seconds=0).run(graph, outputs=("consumer",))
            self.assertEqual(submit.call_count, 1)
        self.assertEqual(observed, [(True, True)])
        self.assertIsNone(result.outputs["consumer"])
        self.assertEqual(len(cuda.events), 2)
        self.assertNotIn(("synchronize",), log)

    def test_projection_failure_retains_submitted_storage_until_drain(self):
        backend, cuda, log = backend_fixture(delays=(None,))
        references = []
        downstream = Mock()

        def source(context):
            payload = _Payload()
            references.append(weakref.ref(payload))
            context.retain(payload)
            return (payload,)

        graph = TaskGraph(scheduling=SchedulingPolicy())
        graph.add(Task("source", Lane.H2D, source))
        graph.add(Task("missing", Lane.COMPUTE, TaskValue("source", item=1), ("source",)))
        graph.add(Task("consumer", Lane.COMPUTE, downstream, ("missing",)))
        try:
            with self.assertRaises(IndexError):
                Executor(backend).run(graph)
            self.assertEqual(len(cuda.events), 1)
            self.assertFalse(cuda.events[0].ready)
            self.assertIsNotNone(references[0]())
            self.assertTrue(backend._pending[0]._retained)
            downstream.assert_not_called()
        finally:
            backend.close()
        gc.collect()
        self.assertTrue(cuda.events[0].ready)
        self.assertEqual(backend._pending, [])
        self.assertIsNone(references[0]())
        self.assertIn(("synchronize",), log)

    def test_cuda_graph_without_explicit_lane_policy_keeps_native_node(self):
        backend, cuda, log = backend_fixture(delays=(None,))
        graph = TaskGraph()
        graph.add(Task("source", Lane.H2D, lambda context: 13))
        graph.add(Task("alias", Lane.COMPUTE, TaskValue("source"), ("source",)))

        def consume(context):
            cuda.events[0].ready = True
            return context.get("alias")

        graph.add(Task("consumer", Lane.D2H, consume, ("alias",)))
        with backend:
            result = Executor(backend).run(graph, outputs=("consumer",))
        self.assertEqual(result.outputs["consumer"], 13)
        self.assertEqual(len(cuda.events), 3)
        self.assertEqual([entry for entry in log if entry[0] == "record"],
                         [("record", Lane.H2D), ("record", Lane.COMPUTE), ("record", Lane.D2H)])
        self.assertIn(("wait_event", Lane.COMPUTE, cuda.events[0]), log)
        self.assertIn(("wait_event", Lane.D2H, cuda.events[1]), log)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed (no installation attempted)")
class ExistingCudaTaskValueTests(unittest.TestCase):
    def test_warm_pinned_transfer_alias_compute_and_host_read(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("NVIDIA GPU execution is unavailable")
        graph = TaskGraph(scheduling=SchedulingPolicy())

        def upload(context):
            source = context.bindings.source
            context.retain(source)
            return source.to(context.backend.device, non_blocking=True)

        def download(context):
            target = context.bindings.target
            context.retain(target)
            target.copy_(context.get("output"), non_blocking=True)
            return target

        graph.add(Task("upload", Lane.H2D, upload))
        graph.add(Task("input", Lane.COMPUTE, TaskValue("upload"), ("upload",)))
        graph.add(Task("compute", Lane.COMPUTE,
                       lambda context: (context.get("input") * 3 + 2,), ("input",)))
        graph.add(Task("output", Lane.COMPUTE, TaskValue("compute", item=0), ("compute",)))
        graph.add(Task("download", Lane.D2H, download, ("output",)))
        graph.add(Task("host", Lane.CPU, lambda context: context.get("download").clone(), ("download",)))
        plan = graph.execution_plan()
        with TorchBackend("cuda") as backend:
            executor = Executor(backend)
            for offset in (0, 11):
                source = torch.arange(512, dtype=torch.float32, pin_memory=True)
                source.add_(offset)
                target = torch.empty_like(source, pin_memory=True)
                bound = graph.bind(SimpleNamespace(source=source, target=target))
                self.assertIs(bound.execution_plan(), plan)
                result = executor.run(bound, outputs=("host",))
                torch.testing.assert_close(result.outputs["host"], source * 3 + 2)


if __name__ == "__main__":
    unittest.main()
