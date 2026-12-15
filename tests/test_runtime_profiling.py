"""Runtime measurements preserve task attribution and do not synchronize CUDA."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import threading
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tierweave.core import Lane, Task, TaskGraph
from tierweave.runtime import Executor, ThreadBackend, profile_lock, profile_span
from tierweave.runtime.backends.torch import _CudaCompletion
from tierweave.runtime.profiling import RuntimeProfiler, profile_task
from tierweave.training.state.store import GradientTransfer, ParameterStore
from test_fused_runtime import backend_fixture


class _TimingEvent:
    def __init__(self, log, *, enable_timing=False):
        self.log, self.enabled = log, enable_timing
        self.ready = False

    def record(self, stream):
        self.log.append(("timing_record", stream.lane, self.enabled))

    def query(self):
        self.ready = True
        return True

    def synchronize(self):
        self.log.append(("synchronize",))
        self.ready = True

    def elapsed_time(self, end):
        if not self.enabled or not end.enabled or not end.ready:
            raise AssertionError("Timing must use enabled, completed events")
        self.log.append(("elapsed",))
        return 2.5


class RuntimeProfilingTests(unittest.TestCase):
    def test_disabled_hooks_do_not_read_clock_and_preserve_lock(self):
        lock = threading.Lock()
        self.assertIs(profile_lock(lock, "lock"), lock)
        with patch("tierweave.runtime.profiling.time.monotonic", side_effect=AssertionError("clock")):
            with profile_span("copy", "cpu_copy", bytes=16), profile_lock(lock, "lock"):
                self.assertTrue(lock.locked())
        self.assertFalse(lock.locked())

    def test_lock_wait_excludes_critical_section_and_unlocks_on_error(self):
        collector = RuntimeProfiler()
        lock = threading.Lock()
        with profile_task(collector, "task", "cpu"):
            with patch("tierweave.runtime.profiling.time.monotonic", side_effect=[1.0, 3.0, 7.0, 11.0]):
                with self.assertRaisesRegex(ValueError, "copy failed"):
                    with profile_lock(lock, "pool", group="weights"):
                        with profile_span("copy", "cpu_copy", bytes=32):
                            raise ValueError("copy failed")
        spans, _ = collector.snapshot()
        self.assertEqual([(s.category, s.started, s.completed) for s in spans],
                         [("lock_wait", 1.0, 3.0), ("cpu_copy", 7.0, 11.0)])
        self.assertEqual(spans[1].metadata, {"bytes": 32})
        self.assertFalse(lock.locked())

    def test_worker_contexts_are_isolated_and_profiles_reset_per_execution(self):
        barrier = threading.Barrier(2, timeout=3)
        graph = TaskGraph()

        def work(ctx):
            with profile_span(ctx.task_id + ".copy", "cpu_copy", bytes=8):
                barrier.wait()
            return ctx.task_id

        for key in ("a", "b"):
            graph.add(Task(key, Lane.CPU, work))
        with ThreadBackend(workers=2, profile=True) as backend:
            executor = Executor(backend)
            first = executor.run(graph)
            second = executor.run(graph)
        for result in (first, second):
            spans = [span for span in result.runtime_spans if span.category == "cpu_copy"]
            self.assertEqual({s.task_id for s in spans}, {"a", "b"})
            self.assertEqual(len({s.thread_id for s in spans}), 2)
            self.assertTrue(all(0 <= s.started <= s.completed <= result.elapsed_seconds for s in spans))
            self.assertEqual(result.device_timings, ())
        with profile_span("outside", "cpu_copy"):
            pass
        self.assertEqual(len(backend.profiler.snapshot()[0]), 4)

    def test_default_backend_keeps_only_existing_host_observed_spans(self):
        graph = TaskGraph()
        graph.add(Task("copy", Lane.CPU, lambda ctx: profile_span("unused", "cpu_copy")))
        with ThreadBackend() as backend:
            result = Executor(backend).run(graph)
        self.assertEqual(len(result.spans), 1)
        self.assertEqual(result.runtime_spans, ())
        self.assertEqual(result.device_timings, ())

    def test_admission_wait_reports_observed_dependency_without_calling_it_slot_wait(self):
        observed = threading.Event()

        class ObservedBackend(ThreadBackend):
            def can_submit(self, task, dependencies):
                allowed = super().can_submit(task, dependencies)
                if task.id == "reserve" and not allowed:
                    observed.set()
                return allowed

        def release(ctx):
            if not observed.wait(3):
                raise AssertionError("Executor did not observe the blocked reserve task")

        graph = TaskGraph()
        graph.add(Task("release", Lane.CPU, release))
        graph.add(Task("reserve", Lane.CPU, lambda ctx: None, ("release",)))
        with ObservedBackend(workers=2, profile=True) as backend:
            result = Executor(backend).run(graph)
        wait = next(span for span in result.runtime_spans
                    if span.task_id == "reserve" and span.category == "admission_wait")
        self.assertEqual(wait.metadata["dependencies"], ["release"])
        self.assertEqual(wait.metadata["observed_waits"], ["dependency:release"])
        self.assertGreaterEqual(wait.completed, wait.started)

    def test_cuda_lane_events_follow_dependencies_and_do_not_synchronize(self):
        backend, cuda, log = backend_fixture()
        backend.profiler = RuntimeProfiler()
        cuda.Event = lambda **kwargs: _TimingEvent(log, **kwargs)
        graph = TaskGraph()
        graph.add(Task("compute", Lane.COMPUTE, lambda ctx: log.append(("compute",))))
        graph.add(Task("upload", Lane.H2D, lambda ctx: log.append(("upload",)), ("compute",)))
        try:
            result = Executor(backend).run(graph)
            self.assertEqual([(item.task_id, item.lane, item.seconds) for item in result.device_timings],
                             [("upload", "h2d", .0025)])
            wait_index = next(i for i, item in enumerate(log) if item[0] == "wait_event")
            starts = [i for i, item in enumerate(log) if item == ("timing_record", Lane.H2D, True)]
            self.assertLess(wait_index, starts[0])
            self.assertEqual(len(starts), 2)
            self.assertNotIn(("synchronize",), log)
            self.assertEqual(log.count(("elapsed",)), 1)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "trace.json"
                result.write_trace(path)
                trace = json.loads(path.read_text())
            self.assertEqual(trace["deviceTimings"][0]["source"], "cuda_event_lane")
            self.assertTrue(all(event["cat"] != "cuda_event_lane" for event in trace["traceEvents"]))
        finally:
            backend.close()

    def test_timing_collected_once_and_only_after_event_completes(self):
        collector = RuntimeProfiler()
        log = []
        start, end = _TimingEvent(log, enable_timing=True), _TimingEvent(log, enable_timing=True)
        end.query = lambda: end.ready
        completion = _CudaCompletion(end, "cuda", None, [], timing=(collector, "copy", "d2h", start))
        self.assertFalse(completion.done())
        self.assertEqual(collector.snapshot()[1], ())
        end.ready = True
        self.assertTrue(completion.done())
        self.assertTrue(completion.done())
        completion.wait()
        self.assertEqual(len(collector.snapshot()[1]), 1)
        self.assertEqual(log.count(("elapsed",)), 1)

    def test_profile_option_is_boolean(self):
        with self.assertRaisesRegex(ValueError, "profile"):
            ThreadBackend(profile="yes")

    def test_gradient_accumulation_hooks_and_failed_add_retire_receive_storage(self):
        for shared in (False, True):
            for failed in (False, True):
                with self.subTest(shared=shared, failed=failed):
                    store = object.__new__(ParameterStore)
                    store.weights = SimpleNamespace(lock=threading.Lock())
                    store._gradient_version = 7
                    add = Mock(side_effect=ValueError("add failed") if failed else None)
                    store.entries = {"weight": SimpleNamespace(gradient=SimpleNamespace(add_=add))}
                    arena_lock = threading.Lock()
                    arena = SimpleNamespace(lock=lambda: arena_lock, read_version=Mock(return_value=-1),
                                            write_version=Mock(), tensor=SimpleNamespace(zero_=Mock()))
                    store._gradient_arenas = {"weight": arena} if shared else {}
                    host = SimpleNamespace(released=False)

                    def release():
                        host.released = True

                    host.release = release
                    contribution = object()
                    transfer = GradientTransfer(7, ("weight",), host, {"weight": contribution})
                    transfer._for_target(store, transfer.keys)
                    graph = TaskGraph()
                    graph.add(Task("gradient.accumulate", Lane.CPU,
                                   lambda ctx: store.accumulate_cpu_gradients(transfer)))
                    with patch.dict("sys.modules", {"torch": SimpleNamespace(no_grad=nullcontext)}):
                        with ThreadBackend(profile=True) as backend:
                            if failed:
                                with self.assertRaisesRegex(ValueError, "add failed"):
                                    Executor(backend).run(graph)
                                spans = backend.profiler.snapshot()[0]
                            else:
                                spans = Executor(backend).run(graph).runtime_spans
                    expected = {("gradients.arena" if shared else "gradients.store", "lock_wait"),
                                ("gradients.accumulate", "cpu_accumulate")}
                    if shared:
                        expected.add(("gradients.ensure_version", "cpu_epoch"))
                        arena.read_version.assert_called_once_with()
                        arena.tensor.zero_.assert_called_once_with()
                        arena.write_version.assert_called_once_with(7)
                    measured = [span for span in spans if span.name.startswith("gradients.")]
                    self.assertEqual({(span.name, span.category) for span in measured}, expected)
                    self.assertTrue(all(span.task_id == "gradient.accumulate" for span in measured))
                    self.assertTrue(all(span.metadata == {"parameter": "weight"} for span in measured))
                    add.assert_called_once_with(contribution)
                    self.assertTrue(host.released)
                    self.assertEqual(transfer.gradients, {})
                    self.assertFalse(arena_lock.locked())
                    self.assertFalse(store.lock.locked())


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed (no installation attempted)")
class ExistingCudaProfilingTests(unittest.TestCase):
    def test_real_h2d_d2h_timings_preserve_copy_results(self):
        import torch
        from tierweave.runtime import TorchBackend

        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        source = torch.arange(128, dtype=torch.float32, pin_memory=True)
        target = torch.empty_like(source, pin_memory=True)
        graph = TaskGraph()
        graph.add(Task("upload", Lane.H2D, lambda ctx: source.to("cuda", non_blocking=True)))

        def download(ctx):
            target.copy_(ctx.get("upload"), non_blocking=True)
            ctx.retain(target)

        graph.add(Task("download", Lane.D2H, download, ("upload",)))
        with TorchBackend("cuda", profile=True) as backend:
            result = Executor(backend).run(graph)
        torch.testing.assert_close(source, target)
        self.assertEqual({item.lane for item in result.device_timings}, {"h2d", "d2h"})
        self.assertTrue(all(item.seconds >= 0 for item in result.device_timings))


if __name__ == "__main__":
    unittest.main()
