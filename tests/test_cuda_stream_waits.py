"""Native-stream dependency decisions without requiring a CUDA installation."""
import gc
import unittest
import weakref

from tierweave.core import Lane, Task
from tierweave.runtime import FusedImplementation
from tierweave.runtime.backends.torch import _CudaCompletion
from tests.test_fused_runtime import _Event, _Stream, backend_fixture, contract


class _NativeStream(_Stream):
    """Model Torch's device-and-handle equality, including alias wrappers."""

    def __init__(self, lane, log, *, device="cuda:0", handle=7):
        super().__init__(lane, log)
        self.device, self.cuda_stream = device, handle

    def __eq__(self, other):
        return (isinstance(other, _NativeStream)
                and (self.device, self.cuda_stream) == (other.device, other.cuda_stream))

    def __hash__(self):
        return hash((self.device, self.cuda_stream))


class CudaStreamWaitTests(unittest.TestCase):
    def test_same_stream_chain_preserves_values_without_wait_or_host_sync(self):
        backend, cuda, log = backend_fixture(delays=(None, None))
        with backend:
            first = backend.submit(Task("first", Lane.COMPUTE, lambda ctx: 3), {})
            second = backend.submit(Task("second", Lane.COMPUTE,
                                         lambda ctx: ctx.get("first") + 4), {"first": first})
            self.assertEqual(second.value(), 7)
            self.assertFalse(first.done())
            self.assertFalse(second.done())
            self.assertEqual(len(cuda.events), 2, "Each task still owns its completion event")
            self.assertEqual(log, [("record", Lane.COMPUTE), ("record", Lane.COMPUTE)])

    def test_alias_wrappers_across_lanes_reuse_actual_stream_order(self):
        backend, _, log = backend_fixture(delays=(None, None))
        producer = _NativeStream(Lane.COMPUTE, log)
        consumer = _NativeStream(Lane.AUX_COMPUTE, log)
        self.assertIsNot(producer, consumer)
        backend._streams[Lane.COMPUTE] = producer
        backend._streams[Lane.AUX_COMPUTE] = consumer
        with backend:
            first = backend.submit(Task("first", Lane.COMPUTE, lambda ctx: 5), {})
            second = backend.submit(Task("second", Lane.AUX_COMPUTE,
                                         lambda ctx: ctx.get("first") * 2), {"first": first})
            self.assertEqual(second.value(), 10)
            self.assertFalse(any(item[0] in ("wait_event", "synchronize") for item in log))

    def test_different_native_streams_on_same_communication_lane_keep_wait(self):
        backend, _, log = backend_fixture(delays=(None, None))
        backend._communication_streams = {
            "left": _NativeStream("left", log, handle=7),
            "right": _NativeStream("right", log, handle=8),
        }
        backend._graph_communication_concurrency = True
        with backend:
            first = backend.submit(Task("first", Lane.COMM, lambda ctx: 5,
                                         communication_order=0, communication_queue="left"), {})
            backend.submit(Task("second", Lane.COMM, lambda ctx: ctx.get("first"),
                                communication_order=1, communication_queue="right"), {"first": first})
            self.assertEqual([item for item in log if item[0] == "wait_event"],
                             [("wait_event", "right", first.event)])

    def test_identical_native_handle_on_different_devices_keeps_wait(self):
        backend, _, log = backend_fixture(delays=(None,))
        consumer = _NativeStream(Lane.COMPUTE, log, device="cuda:0", handle=7)
        producer = _NativeStream("external", log, device="cuda:1", handle=7)
        backend._streams[Lane.COMPUTE] = consumer
        event = _Event(log, remaining=None)
        source = _CudaCompletion(event, "cuda:1", 5, [], stream=producer)
        with backend:
            backend.submit(Task("consume", Lane.COMPUTE, lambda ctx: ctx.get("source")),
                           {"source": source})
            self.assertEqual([item for item in log if item[0] == "wait_event"],
                             [("wait_event", Lane.COMPUTE, event)])

    def test_unknown_and_custom_completion_stream_contracts_keep_wait(self):
        class CustomCompletion(_CudaCompletion):
            pass

        for custom in (False, True):
            with self.subTest(custom=custom):
                backend, _, log = backend_fixture(delays=(None,))
                event = _Event(log, remaining=None)
                source = (CustomCompletion(event, backend.device, 5, [],
                                           stream=backend.stream(Lane.COMPUTE)) if custom
                          else _CudaCompletion(event, backend.device, 5, []))
                with backend:
                    backend.submit(Task("consume", Lane.COMPUTE, lambda ctx: ctx.get("source")),
                                   {"source": source})
                    self.assertEqual([item for item in log if item[0] == "wait_event"],
                                     [("wait_event", Lane.COMPUTE, event)])

    def test_eliding_gpu_wait_does_not_admit_cpu_or_release_retained_storage_early(self):
        class Payload:
            pass

        references = []

        def produce(ctx):
            payload = Payload()
            references.append(weakref.ref(payload))
            ctx.retain(payload)

        backend, cuda, log = backend_fixture(delays=(None, None))
        with backend:
            first = backend.submit(Task("first", Lane.COMPUTE, produce), {})
            backend.submit(Task("second", Lane.COMPUTE, lambda ctx: None), {"first": first})
            cpu = Task("cpu", Lane.CPU, lambda ctx: ctx.get("first"))
            self.assertFalse(backend.can_submit(cpu, (first,)))
            with self.assertRaisesRegex(RuntimeError, "unavailable CPU dependencies"):
                backend.submit(cpu, {"first": first})
            gc.collect()
            self.assertIsNotNone(references[0]())
            self.assertFalse(any(item[0] in ("wait_event", "synchronize") for item in log))
            cuda.events[0].ready = True
            self.assertTrue(backend.can_submit(cpu, (first,)))
            gc.collect()
            self.assertIsNone(references[0]())
            self.assertIsNone(backend.submit(cpu, {"first": first}).wait())

    def test_fused_failure_still_joins_all_work_before_recording_completion(self):
        backend, cuda, log = backend_fixture(delays=(None, None))

        class Work:
            def __init__(self, name):
                self.name = name

            def wait(self):
                log.append(self.name)

        def fail(ctx):
            log.append("action")
            ctx.track_work(Work("action_work"))
            raise ArithmeticError("original action failure")

        def finalize(ctx):
            log.append("finalize")
            ctx.track_work(Work("finalizer_work"))
            raise ValueError("later finalizer failure")

        from types import MappingProxyType

        backend._fused_implementations = MappingProxyType({
            "test.fused.v1": FusedImplementation("test.fused.v1", finalize),
        })
        with self.assertRaisesRegex(ValueError, "later finalizer failure"), backend:
            first = backend.submit(Task("first", Lane.COMPUTE, lambda ctx: None), {})
            log.clear()
            with self.assertRaisesRegex(ArithmeticError, "original action failure"):
                backend.submit(Task("failed", Lane.COMPUTE, fail, communication_order=0,
                                    fused=contract()), {"first": first})
            self.assertEqual(log, ["action", "action_work", "finalize", "finalizer_work",
                                   ("record", Lane.COMPUTE)])
            self.assertTrue(backend._pending[-1]._retained)
            self.assertFalse(cuda.events[-1].ready)
        self.assertTrue(cuda.events[-1].ready)
        failed, = backend._pending
        self.assertTrue(failed._retained)
        self.assertFalse(first._retained)


if __name__ == "__main__":
    unittest.main()
