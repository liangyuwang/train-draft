"""Backend completion contracts plus optional tests in an existing torch env."""
from concurrent.futures import Future
from contextlib import contextmanager
import importlib.util
import unittest
from unittest import mock

from tierweave.core import Lane, Task, TaskContext
from tierweave.runtime.backends.torch import TorchBackend, _CudaCompletion, _FutureCompletion
from tierweave.runtime.fused import _ExecutionLease


class _Event:
    def __init__(self):
        self.ready = False
        self.waited = False

    def query(self):
        return self.ready

    def synchronize(self):
        self.waited = True
        self.ready = True


class CompletionTests(unittest.TestCase):
    def test_cpu_result_cannot_be_read_early(self):
        future = Future()
        completion = _FutureCompletion(future)
        self.assertFalse(completion.done())
        with self.assertRaisesRegex(RuntimeError, "not ready"):
            completion.value()
        future.set_result(7)
        self.assertTrue(completion.done())
        self.assertEqual(completion.value(), 7)
        completion.discard_value()
        with self.assertRaisesRegex(RuntimeError, "discarded"):
            completion.value()
        self.assertIsNone(completion.wait())

    def test_cpu_errors_propagate_during_polling(self):
        future = Future()
        future.set_exception(ValueError("worker failed"))
        completion = _FutureCompletion(future)
        with self.assertRaisesRegex(ValueError, "worker failed"):
            completion.done()

    def test_discarded_cuda_output_keeps_dma_storage_until_completion(self):
        event = _Event()
        output = object()
        retained = [output]
        completion = _CudaCompletion(event, "cuda:0", output, retained)
        self.assertIs(completion.value(), output)
        completion.discard_value()
        self.assertFalse(completion.done())
        self.assertEqual(len(retained), 1)
        self.assertIsNone(completion.wait())
        self.assertEqual(retained, [])
        self.assertTrue(event.waited)


class CloseDrainTests(unittest.TestCase):
    """Native event substitutes exercise cleanup without importing Torch."""

    def backend(self, *completions):
        backend = object.__new__(TorchBackend)
        backend._execution_lease = _ExecutionLease()
        backend._pending = list(completions)
        backend._pool = mock.Mock()
        backend._communication_pools = {"cpu": mock.Mock(), "device": mock.Mock()}
        backend._release_device = mock.Mock()
        return backend

    def test_record_failure_after_a_transfer_keeps_the_stream_and_lease_until_drain(self):
        from test_fused_runtime import backend_fixture

        for failed_drain in (False, True):
            with self.subTest(failed_drain=failed_drain):
                backend, cuda, _ = backend_fixture()
                stream = backend._streams[Lane.D2H]
                stream.synchronize = mock.Mock(side_effect=RuntimeError("stream drain failed") if failed_drain else None)
                event, retired, storage = mock.Mock(), mock.Mock(), object()
                event.record.side_effect = RuntimeError("event record failed")
                cuda.Event = lambda: event
                backend._release_device = mock.Mock()

                def launch(ctx):
                    ctx.retain(storage)
                    backend.retire_on_close(retired)

                with self.assertRaisesRegex(RuntimeError, "event record failed"):
                    backend.submit(Task("download", Lane.D2H, launch), {})
                completion, = backend._pending
                context = next(value for value in completion._retained if isinstance(value, TaskContext))
                self.assertIn(storage, context.retained)
                stream.synchronize.assert_not_called()
                if failed_drain:
                    with self.assertRaisesRegex(RuntimeError, "stream drain failed"):
                        backend.close()
                    self.assertEqual(backend._pending, [completion])
                    self.assertIn(context, completion._retained)
                    retired.assert_not_called()
                    backend._release_device.assert_not_called()
                else:
                    backend.close()
                    self.assertEqual(backend._pending, [])
                    self.assertFalse(completion._retained)
                    retired.assert_called_once()
                stream.synchronize.assert_called_once()
                event.synchronize.assert_not_called()

    def test_cuda_scope_exit_failure_keeps_the_event_and_preserves_launch_errors(self):
        from test_fused_runtime import backend_fixture

        for scope in ("stream", "device"):
            for failed_work in (False, True):
                with self.subTest(scope=scope, failed_work=failed_work):
                    backend, cuda, _ = backend_fixture(delays=(None,))
                    backend._release_device = mock.Mock()
                    retired, storage, output = mock.Mock(), object(), object()
                    restore_error = RuntimeError("scope restore failed")
                    action_error = ValueError("action failed")

                    @contextmanager
                    def fail_restore(_):
                        yield
                        raise restore_error

                    setattr(cuda, scope, fail_restore)

                    def launch(ctx):
                        ctx.retain(storage)
                        backend.retire_on_close(retired)
                        if failed_work:
                            work = mock.Mock()
                            work.wait.return_value = False
                            ctx.track_work(work)
                            raise action_error
                        return output

                    expected = action_error if failed_work else restore_error
                    with self.assertRaises(type(expected)) as caught:
                        backend.submit(Task("download", Lane.D2H, launch), {})
                    self.assertIs(caught.exception, expected)
                    completion, = backend._pending
                    self.assertIs(completion.event, cuda.events[-1])
                    self.assertFalse(completion.event.ready)
                    context = next(value for value in completion._retained if isinstance(value, TaskContext))
                    self.assertIn(storage, context.retained)
                    if failed_work:
                        with self.assertRaisesRegex(RuntimeError, "False"):
                            backend.close()
                        self.assertEqual(backend._pending, [completion])
                        self.assertIn(context, completion._retained)
                        retired.assert_not_called()
                        backend._release_device.assert_not_called()
                    else:
                        self.assertIn(output, completion._retained)
                        backend.close()
                        self.assertFalse(completion._retained)
                        retired.assert_called_once()
                        backend._release_device.assert_called_once()
                    self.assertTrue(completion.event.ready)

    def test_observed_action_failure_cannot_hide_new_event_drain_failure(self):
        action_error = ValueError("action failed")
        drain_error = RuntimeError("event synchronization failed")
        event = mock.Mock()
        event.synchronize.side_effect = drain_error
        retained = [object()]
        completion = _CudaCompletion(event, "cuda:0", None, retained, error=action_error)
        with self.assertRaisesRegex(ValueError, "action failed"):
            completion.done()
        backend = self.backend(completion)
        retire = mock.Mock()
        backend.retire_on_close(retire)

        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "event synchronization failed") as caught:
                backend.close()
            self.assertIs(caught.exception, drain_error)
            self.assertEqual(backend._pending, [completion])
            self.assertEqual(len(retained), 1)
            backend._release_device.assert_not_called()
            retire.assert_not_called()
        event.synchronize.assert_called_once()
        backend._pool.shutdown.assert_called_once_with(wait=True, cancel_futures=False)

    def test_observed_action_failure_is_suppressed_only_after_successful_drain(self):
        retained = [object()]
        completion = _CudaCompletion(_Event(), "cuda:0", None, retained, error=ValueError("action failed"))
        with self.assertRaisesRegex(ValueError, "action failed"):
            completion.done()
        backend = self.backend(completion)
        backend.close()
        backend.close()
        self.assertTrue(completion._completed)
        self.assertEqual(retained, [])
        self.assertEqual(backend._pending, [])
        backend._release_device.assert_called_once()

    def test_unobserved_action_error_still_propagates_after_successful_drain(self):
        retained = [object()]
        completion = _CudaCompletion(_Event(), "cuda:0", None, retained, error=ValueError("action failed"))
        backend = self.backend(completion)
        abandoned, committed = mock.Mock(), mock.Mock()
        backend.retire_on_close(abandoned)
        cancel = backend.retire_on_close(committed)
        cancel()
        with self.assertRaisesRegex(ValueError, "action failed"):
            backend.close()
        self.assertEqual(retained, [])
        self.assertEqual(backend._pending, [])
        backend._release_device.assert_called_once()
        backend.close()
        abandoned.assert_called_once_with()
        committed.assert_not_called()

    def test_drain_failure_takes_precedence_and_keeps_only_unfinished_resources(self):
        future = Future()
        future.set_exception(ValueError("unobserved CPU action failed"))
        cpu = _FutureCompletion(future)
        safe = _CudaCompletion(_Event(), "cuda:0", None, [object()])
        event = mock.Mock()
        event.synchronize.side_effect = RuntimeError("event not drained")
        unsafe = _CudaCompletion(event, "cuda:0", None, [object()])
        backend = self.backend(cpu, safe, unsafe)
        with self.assertRaisesRegex(RuntimeError, "event not drained"):
            backend.close()
        self.assertEqual(backend._pending, [unsafe])
        self.assertEqual(safe._retained, [])
        self.assertEqual(len(unsafe._retained), 1)
        backend._release_device.assert_not_called()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed (no installation attempted)")
class ExistingTorchEnvironmentTests(unittest.TestCase):
    def test_cpu_backend_dependency_and_error(self):
        from tierweave.runtime import TorchBackend

        with TorchBackend("cpu") as backend:
            parent = backend.submit(Task("source", Lane.CPU, lambda ctx: 6), {})
            parent.wait()
            child = backend.submit(Task("consumer", Lane.COMPUTE, lambda ctx: ctx.get("source") * 7), {"source": parent})
            self.assertEqual(child.wait(), 42)

    def test_pinned_copy_compute_copy_roundtrip(self):
        import torch
        from tierweave.runtime import TorchBackend

        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        source = torch.arange(128, dtype=torch.float32, pin_memory=True)
        target = torch.empty_like(source, pin_memory=True)
        with TorchBackend("cuda") as backend:
            upload = backend.submit(Task("upload", Lane.H2D, lambda ctx: source.to("cuda", non_blocking=True)), {})
            compute = backend.submit(Task("compute", Lane.COMPUTE, lambda ctx: ctx.get("upload") * 2), {"upload": upload})

            def download(ctx):
                ctx.retain(target)
                target.copy_(ctx.get("compute"), non_blocking=True)
                return target

            copied = backend.submit(Task("download", Lane.D2H, download), {"compute": compute})
            copied.wait()
            consumer = backend.submit(Task("cpu_read", Lane.CPU, lambda ctx: ctx.get("download").clone()), {"download": copied})
            torch.testing.assert_close(consumer.wait(), source * 2)


if __name__ == "__main__":
    unittest.main()
