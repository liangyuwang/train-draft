"""Backend completion contracts plus optional tests in an existing torch env."""
from concurrent.futures import Future
import importlib.util
import unittest

from tierweave.core import Lane, Task
from tierweave.runtime.backends.torch import _CudaCompletion, _FutureCompletion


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
