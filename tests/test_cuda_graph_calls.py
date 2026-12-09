"""Prepared replay owns scratch and drains before storage retirement.

CPU tests double only the native graph/stream operations. CUDA-gated tests
exercise actual capture, changing operands, gradients and output lifetimes.
"""
from contextlib import contextmanager, ExitStack, nullcontext
import gc
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

from tierweave.runtime.backends.graphs import prepare_cuda_graph


class _Stream:
    def __init__(self, name, log):
        self.name, self.log, self.fail = name, log, False

    def wait_stream(self, stream):
        self.log.append(("wait_stream", self.name, stream.name))

    def wait_event(self, event):
        self.log.append(("wait_event", self.name, event))

    def synchronize(self):
        self.log.append(("synchronize", self.name))
        if self.fail:
            raise RuntimeError("native drain failed")


class _Event:
    def __init__(self, log):
        self.log = log

    def record(self, stream):
        self.log.append(("record", stream.name))

    def synchronize(self):
        self.log.append(("event_sync",))


class _Native:
    def __init__(self):
        self.log = []
        self.current = _Stream("caller", self.log)
        self.capturing = None
        self.fail_replay = False

    @contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous

    @contextmanager
    def graph(self, graph, *, stream):
        self.capturing = graph
        try:
            yield
        finally:
            self.capturing = None

    def CUDAGraph(self):
        graph = SimpleNamespace(run=None)

        def replay():
            self.log.append(("replay",))
            if self.fail_replay:
                raise RuntimeError("native replay failed")
            graph.run()

        graph.replay = replay
        return graph


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class PreparedCudaGraphTests(unittest.TestCase):
    @contextmanager
    def native(self):
        import torch

        native = _Native()
        # Native mechanics run on real CPU tensors under a narrow CUDA double.
        # Operand CUDA admission itself is exercised separately, without this patch.
        def spec(value, library):
            if not isinstance(value, torch.Tensor):
                raise TypeError("expected tensor")
            return tuple(value.shape), tuple(value.stride()), value.dtype, value.device, value.requires_grad

        with ExitStack() as stack:
            stack.enter_context(patch("tierweave.runtime.backends.graphs._spec", spec))
            stack.enter_context(patch("tierweave.runtime.backends.rng.prepare_rng",
                                      return_value=SimpleNamespace(fork=lambda: torch.random.fork_rng(devices=[]))))
            replacements = dict(device=lambda device: nullcontext(),
                                Stream=lambda **kwargs: _Stream("preparation", native.log),
                                Event=lambda: _Event(native.log),
                                current_stream=lambda device=None: native.current,
                                stream=native.stream, graph=native.graph, CUDAGraph=native.CUDAGraph)
            for name, value in replacements.items():
                stack.enter_context(patch.object(torch.cuda, name, value))
            stack.enter_context(patch.object(torch.Tensor, "record_stream",
                                            lambda value, stream: native.log.append(("retain_input", stream.name))))
            yield torch, native

    def test_cuda_and_tensor_admission_precedes_native_allocation(self):
        import torch

        with patch("torch.cuda.Stream") as stream:
            for args in ((), [torch.ones(2)], (3,), (torch.ones(2),)):
                with self.subTest(args=type(args)), self.assertRaises((TypeError, ValueError)):
                    prepare_cuda_graph(lambda x: x, args)
            stream.assert_not_called()

    def test_private_inputs_current_values_and_owned_outputs(self):
        with self.native() as (torch, native), torch.no_grad():
            calls = []

            def calculate(value, weight):
                calls.append(1)
                output = value * weight
                if native.capturing is not None:
                    native.capturing.run = lambda: output.copy_(value * weight)
                return output, None

            source, weight = torch.arange(4.), torch.full((4,), 2.)
            references = weakref.ref(source), weakref.ref(weight)
            prepared = prepare_cuda_graph(calculate, (source, weight))
            self.addCleanup(prepared.close)
            self.assertEqual(len(calls), 4)
            self.assertGreater(prepared.nbytes, 0)
            first, empty = prepared(source, weight)
            self.assertIsNone(empty)
            torch.testing.assert_close(first, source * weight)
            source.add_(10)
            weight.fill_(3)
            second, _ = prepared(source, weight)
            torch.testing.assert_close(first, torch.arange(4.) * 2)
            torch.testing.assert_close(second, source * weight)
            self.assertEqual(len(calls), 4, "Replay must not invoke the supplied Python callable")
            del source, weight
            gc.collect()
            self.assertTrue(all(ref() is None for ref in references))
            self.assertFalse(any(item[0] == "wait_event" for item in native.log))
            prepared.close()
            self.assertEqual(prepared.nbytes, 0)
            torch.testing.assert_close(second, (torch.arange(4.) + 10) * 3)

    def test_layout_alias_and_context_miss_does_not_replay(self):
        with self.native() as (torch, native), torch.no_grad():
            source = torch.arange(4.)
            prepared = prepare_cuda_graph(lambda x: x + 1, (source,))
            self.addCleanup(prepared.close)
            for args in ((source[:2],), (source.double(),), (source, source)):
                self.assertFalse(prepared.matches(args))
                with self.assertRaisesRegex(ValueError, "execution context changed"):
                    prepared(*args)
            with torch.enable_grad():
                self.assertFalse(prepared.matches((source,)))
            with self.assertRaisesRegex(ValueError, "share storage"):
                prepare_cuda_graph(lambda x, y: x + y, (source, source[:]))
            self.assertFalse(any(item[0] == "replay" for item in native.log))
            prepared.close()

    def test_cross_stream_reuse_waits_for_previous_output_copy(self):
        with self.native() as (torch, native), torch.no_grad():
            source = torch.ones(2)

            def calculate(x):
                output = x + 1
                if native.capturing:
                    native.capturing.run = lambda: output.copy_(x + 1)
                return output

            prepared = prepare_cuda_graph(calculate, (source,))
            self.addCleanup(prepared.close)
            prepared(source)
            native.current = _Stream("other", native.log)
            prepared(source)
            waits = [item for item in native.log if item[0] == "wait_event"]
            self.assertEqual(len(waits), 1)
            self.assertEqual(waits[0][1], "other")
            self.assertLess(native.log.index(waits[0]), len(native.log) - 2)
            prepared.close()

    def test_mutating_math_only_touches_scratch_and_failed_drain_retains_it(self):
        with self.native() as (torch, native), torch.no_grad():
            source = torch.ones(3)
            with self.assertRaisesRegex(ValueError, "read-only operands"):
                prepare_cuda_graph(lambda x: x.add_(1), (source,))
            torch.testing.assert_close(source, torch.ones(3))
            prepared = prepare_cuda_graph(lambda x: x + 1, (source,))
            native.fail_replay = native.current.fail = True
            with self.assertRaisesRegex(RuntimeError, "native replay failed"):
                prepared(source)
            before = prepared.nbytes
            with self.assertRaisesRegex(RuntimeError, "native drain failed"):
                prepared.close()
            self.assertGreater(before, 0)
            self.assertEqual(prepared.nbytes, before)
            with self.assertRaisesRegex(RuntimeError, "closed or failed"):
                prepared.matches((source,))
            native.current.fail = False
            prepared.close()
            self.assertEqual(prepared.nbytes, 0)
            with self.assertRaisesRegex(RuntimeError, "closed or failed"):
                prepared(source)

    def test_preparation_preserves_rng_and_does_not_retain_callable(self):
        with self.native() as (torch, native), torch.no_grad():
            before = torch.get_rng_state().clone()

            class Calculation:
                def __call__(self, value):
                    return value + torch.rand_like(value)

            call = Calculation()
            reference = weakref.ref(call)
            prepared = prepare_cuda_graph(call, (torch.ones(4),))
            self.addCleanup(prepared.close)
            torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
            del call
            gc.collect()
            self.assertIsNone(reference())
            prepared.close()

    def test_static_outputs_do_not_retain_preparation_autograd_contexts(self):
        with self.native() as (torch, native), torch.enable_grad():
            references = []

            class Payload:
                pass

            class Calculation(torch.autograd.Function):
                @staticmethod
                def forward(ctx, value, payload):
                    ctx.payload = payload
                    return value * 2

                @staticmethod
                def backward(ctx, gradient):
                    return gradient * 2, None

            def calculate(value):
                payload = Payload()
                references.append(weakref.ref(payload))
                return Calculation.apply(value, payload)

            prepared = prepare_cuda_graph(calculate, (torch.ones(3, requires_grad=True),))
            self.addCleanup(prepared.close)
            self.assertTrue(all(value.grad_fn is None and not value.requires_grad
                                for value in prepared._outputs))
            gc.collect()
            self.assertEqual(len(references), 4)
            self.assertTrue(all(reference() is None for reference in references))
            prepared.close()

    def test_failed_preparation_keeps_unconfirmed_native_storage(self):
        from tierweave.runtime.backends.graphs import _quarantined_graphs

        with self.native() as (torch, native), torch.no_grad():
            before = len(_quarantined_graphs)
            observed = []

            def fail(value):
                observed.append(weakref.ref(value))
                native.current.fail = True
                raise ArithmeticError("calculation preparation failed")

            try:
                with self.assertRaisesRegex(ArithmeticError, "preparation failed") as caught:
                    prepare_cuda_graph(fail, (torch.ones(3),))
                self.assertIsInstance(caught.exception.__cause__, RuntimeError)
                self.assertEqual(len(_quarantined_graphs), before + 1)
                pending = _quarantined_graphs[-1]
                self.assertGreater(pending.nbytes, 0)
                gc.collect()
                self.assertIsNotNone(observed[0]())
            finally:
                for pending in _quarantined_graphs[before:]:
                    pending._stream.fail = False
                    pending.close()
                self.assertEqual(len(_quarantined_graphs), before)

    def test_owner_construction_cleanup_failure_keeps_graph_until_retry(self):
        from tierweave.runtime.backends.graphs import _quarantined_graphs

        with self.native() as (torch, native), torch.no_grad():
            before = len(_quarantined_graphs)
            prepared = prepare_cuda_graph(lambda x: x + 1, (torch.ones(3),))
            reference = weakref.ref(prepared)
            prepared._stream.fail = True
            with self.assertRaisesRegex(RuntimeError, "native drain failed"):
                prepared.close()
            with self.assertRaisesRegex(RuntimeError, "native drain failed"):
                prepared.close()
            self.assertEqual(len(_quarantined_graphs), before + 1)
            del prepared
            gc.collect()
            self.assertIsNotNone(reference(), "Failed construction must not release in-flight storage")
            retained = reference()
            retained._stream.fail = False
            retained.close()
            self.assertEqual(len(_quarantined_graphs), before)
            self.assertEqual(retained.nbytes, 0)
            del retained
            gc.collect()
            self.assertIsNone(reference())


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class NativeCudaGraphTests(unittest.TestCase):
    def setUp(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("Requires NVIDIA GPU")
        self.torch = torch

    def test_changing_operands_atomic_gradients_and_independent_outputs(self):
        torch = self.torch

        def calculate(x, weight, dy):
            output = (x @ weight).sin()
            dx, dw = torch.autograd.grad(output, (x, weight), dy)
            return output.detach(), dx, dw

        x = torch.randn(3, 4, device="cuda", requires_grad=True)
        weight = torch.randn(4, 5, device="cuda", requires_grad=True)
        dy = torch.randn(3, 5, device="cuda")
        prepared = prepare_cuda_graph(calculate, (x, weight, dy))
        self.addCleanup(prepared.close)
        previous = None
        for _ in range(3):
            x = torch.randn_like(x, requires_grad=True)
            weight = torch.randn_like(weight, requires_grad=True)
            expected = calculate(x, weight, dy)
            actual = prepared(x, weight, dy)
            for left, right in zip(actual, expected):
                torch.testing.assert_close(left, right)
            if previous is not None:
                for left, right in zip(previous[0], previous[1]):
                    torch.testing.assert_close(left, right)
            previous = actual, tuple(value.clone() for value in actual)

    def test_inference_replay_across_streams_and_close(self):
        torch = self.torch
        with torch.inference_mode():
            source = torch.randn(16, device="cuda")
            prepared = prepare_cuda_graph(lambda x: x.cos(), (source,))
            first = prepared(source)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                second = prepared(source + 1)
            prepared.close()
            torch.testing.assert_close(first, source.cos())
            torch.testing.assert_close(second, (source + 1).cos())


if __name__ == "__main__":
    unittest.main()
