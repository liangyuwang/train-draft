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
                self.assertIsNone(prepared(*args, allow_miss=True))
                with self.assertRaisesRegex(ValueError, "execution context changed"):
                    prepared(*args)
            with torch.enable_grad():
                self.assertIsNone(prepared(source, allow_miss=True))
            with self.assertRaisesRegex(ValueError, "share storage"):
                prepare_cuda_graph(lambda x, y: x + y, (source, source[:]))
            self.assertFalse(any(item[0] == "replay" for item in native.log))
            prepared.close()

    def test_borrowed_buffers_reuse_storage_and_current_values_without_copies(self):
        with self.native() as (torch, native), torch.no_grad():
            arena = torch.arange(12.)
            left, right, scratch = arena[:4], arena[2:6], arena[8:12]
            source = torch.ones(4)

            def calculate(query, first, second):
                scratch.copy_(query + first + second)
                if native.capturing:
                    native.capturing.run = lambda: scratch.copy_(query + first + second)
                return scratch

            prepared = prepare_cuda_graph(calculate, (source, left, right),
                                          borrowed_inputs=(1, 2), resources=(scratch,))
            self.addCleanup(prepared.close)
            self.assertEqual(prepared._inputs[1].data_ptr(), left.data_ptr())
            self.assertEqual(prepared._inputs[2].data_ptr(), right.data_ptr())
            self.assertEqual(prepared.nbytes, source.numel() * source.element_size())
            first = prepared(source, left, right)
            expected = source + left + right
            prepared.wait()
            arena[:6].add_(10)
            source.add_(1)
            destinations = []
            original_copy = torch.Tensor.copy_

            def copy(target, value, *args, **kwargs):
                destinations.append(target.data_ptr())
                return original_copy(target, value, *args, **kwargs)

            with patch.object(torch.Tensor, "copy_", copy):
                second = prepared(source, left.detach(), right.detach())
            self.assertNotIn(left.data_ptr(), destinations)
            self.assertNotIn(right.data_ptr(), destinations)
            torch.testing.assert_close(first, expected)
            torch.testing.assert_close(second, source + left + right)
            self.assertFalse(prepared.matches((source, left.clone(), right)))
            self.assertFalse(prepared.matches((source, left, arena[3:7])))
            with self.assertRaisesRegex(ValueError, "execution context changed"):
                prepared(source, left.clone(), right)
            prepared.close()

    def test_mutable_resource_binding_changes_cannot_replay(self):
        with self.native() as (torch, native), torch.no_grad():
            source, resource = torch.ones(4), torch.zeros(4)

            def calculate(value):
                resource.copy_(value + 1)
                if native.capturing:
                    native.capturing.run = lambda: resource.copy_(value + 1)
                return resource

            prepared = prepare_cuda_graph(calculate, (source,), resources=(resource,))
            self.addCleanup(prepared.close)
            prepared(source)
            self.assertIsNone(prepared(resource, allow_miss=True))
            prepared.wait()
            resource.set_(torch.zeros(4))
            self.assertFalse(prepared.matches((source,)))
            before = len([item for item in native.log if item[0] == "replay"])
            with self.assertRaisesRegex(ValueError, "execution context changed"):
                prepared(source)
            self.assertEqual(len([item for item in native.log if item[0] == "replay"]), before)
            prepared.close()

    def test_pooled_borrowed_weights_allow_disjoint_copied_bias(self):
        with self.native() as (torch, native), torch.no_grad():
            arena = torch.arange(12.)
            weight, bias, scratch = arena[:4], arena[4:8], arena[8:12]
            source = torch.ones(4)

            def calculate(query, weight, bias):
                scratch.copy_(query * weight + bias)
                if native.capturing:
                    native.capturing.run = lambda: scratch.copy_(query * weight + bias)
                return scratch

            prepared = prepare_cuda_graph(calculate, (source, weight, bias),
                                          borrowed_inputs=(1,), resources=(scratch,))
            self.addCleanup(prepared.close)
            self.assertEqual(prepared._inputs[1].data_ptr(), weight.data_ptr())
            self.assertNotEqual(prepared._inputs[2].data_ptr(), bias.data_ptr())
            torch.testing.assert_close(prepared(source, weight, bias), source * weight + bias)
            prepared.wait()
            bias.add_(1)
            torch.testing.assert_close(prepared(source, weight, bias), source * weight + bias)
            self.assertFalse(prepared.matches((source, weight, arena[2:6])))
            with self.assertRaisesRegex(ValueError, "must not overlap"):
                prepare_cuda_graph(calculate, (source, weight, arena[2:6]), borrowed_inputs=(1,))
            with self.assertRaisesRegex(ValueError, "must not share storage"):
                prepare_cuda_graph(calculate, (source, weight, bias))
            prepared.close()

    def test_borrowed_inference_tensor_has_no_copy_or_autograd_retention(self):
        with self.native() as (torch, native), torch.no_grad():
            with torch.inference_mode():
                borrowed = torch.arange(4.)

            def calculate(query, weight):
                output = query * weight
                if native.capturing:
                    native.capturing.run = lambda: output.copy_(query * weight)
                return output

            source = torch.ones(4)
            prepared = prepare_cuda_graph(calculate, (source, borrowed), borrowed_inputs=(1,))
            self.addCleanup(prepared.close)
            self.assertEqual(prepared._inputs[1].data_ptr(), borrowed.data_ptr())
            self.assertFalse(prepared._inputs[1].is_inference())
            torch.testing.assert_close(prepared(source, borrowed), borrowed)
            prepared.close()

    def test_borrowed_and_mutable_resource_admission_precedes_native_allocation(self):
        with self.native() as (torch, native), torch.no_grad():
            source, scratch = torch.ones(4), torch.zeros(4)
            for indices in ([0], (-1,), (1,), (0, 0), (True,)):
                with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, "borrowed_inputs"):
                    prepare_cuda_graph(lambda x: x + 1, (source,), borrowed_inputs=indices)
            with self.assertRaisesRegex(ValueError, "must not overlap"):
                prepare_cuda_graph(lambda x: x + 1, (source,), borrowed_inputs=(0,), resources=(source,))
            with self.assertRaisesRegex(ValueError, "must not overlap"):
                prepare_cuda_graph(lambda x: x + 1, (source,), resources=(scratch, scratch))
            self.assertFalse(native.log, "Invalid resource declarations must not allocate native streams")

    def test_warm_replay_checks_layout_and_records_stable_storage_on_stream_changes(self):
        with self.native() as (torch, native), torch.no_grad():
            source, bias = torch.ones(2, 2), torch.zeros(2, 2)
            weight, scratch = torch.arange(4.).reshape(2, 2), torch.empty(2, 2)

            def calculate(query, bias, weight):
                scratch.copy_(query @ weight + bias)
                if native.capturing:
                    native.capturing.run = lambda: scratch.copy_(query @ weight + bias)
                return scratch

            args = source, bias, weight
            prepared = prepare_cuda_graph(calculate, args, borrowed_inputs=(2,), resources=(scratch,))
            self.addCleanup(prepared.close)
            for stream, expected_count in ((native.current, 4), (native.current, 2), (_Stream("other", native.log), 4)):
                native.current = stream
                native.log.clear()
                torch.testing.assert_close(prepared(*args), source @ weight + bias)
                self.assertEqual(native.log.count(("retain_input", stream.name)), expected_count)

            prepared.wait()
            native.log.clear()
            for tensor in (weight, scratch):
                pointer = tensor.data_ptr()
                tensor.t_()
                self.assertEqual(tensor.data_ptr(), pointer)
                self.assertFalse(prepared.matches(args))
                self.assertIsNone(prepared(*args, allow_miss=True))
                tensor.t_()
            self.assertIsNone(prepared(source, None, weight, allow_miss=True))
            self.assertNotIn(("replay",), native.log)
            torch.testing.assert_close(prepared(*args), source @ weight + bias)
            prepared.close()

    def test_warm_replay_releases_borrowed_tensor_autograd_history(self):
        with self.native() as (torch, native), torch.no_grad():
            with torch.enable_grad():
                leaf = torch.ones(2, requires_grad=True)
                weight = leaf * 2
            refs = weakref.ref(weight), weakref.ref(leaf)

            def calculate(value):
                result = value + 1
                if native.capturing:
                    native.capturing.run = lambda: result.copy_(value + 1)
                return result

            prepared = prepare_cuda_graph(calculate, (weight,), borrowed_inputs=(0,))
            self.addCleanup(prepared.close)
            torch.testing.assert_close(prepared(weight), weight + 1)
            del weight, leaf
            gc.collect()
            self.assertTrue(all(ref() is None for ref in refs))
            prepared.close()

    def test_borrowed_admission_checks_flags_allocation_and_copied_resource_overlap(self):
        with self.native() as (torch, native), torch.no_grad():
            weight = torch.ones(2, 2, dtype=torch.complex64)
            arena = torch.zeros(8, dtype=torch.complex64)
            scratch, source = arena[:4].view(2, 2), arena[4:].view(2, 2)

            def calculate(query, weight):
                scratch.copy_(query + weight)
                if native.capturing:
                    native.capturing.run = lambda: scratch.copy_(query + weight)
                return scratch

            prepared = prepare_cuda_graph(calculate, (source, weight), borrowed_inputs=(1,), resources=(scratch,))
            self.addCleanup(prepared.close)
            torch.testing.assert_close(prepared(source, weight.detach()), source + weight)
            native.log.clear()
            for args in ((source, weight.view(torch.int64)), (source, weight.conj()),
                         (source, weight.detach().requires_grad_()),
                         (source, torch.from_dlpack(weight)), (torch.from_dlpack(scratch), weight),
                         (arena[2:6].view(2, 2), weight)):
                self.assertFalse(prepared.matches(args))
                self.assertIsNone(prepared(*args, allow_miss=True))
            # Both the caller and the static view can see a resized allocation.
            prepared.wait()
            weight.untyped_storage().resize_(64)
            self.assertIsNone(prepared(source, weight, allow_miss=True))
            self.assertNotIn(("replay",), native.log)
            prepared.close()

    def test_unmaterialized_zero_operands_can_be_copied_but_not_borrowed(self):
        with self.native() as (torch, native), torch.no_grad():
            with torch.enable_grad():
                leaf = torch.ones(4, requires_grad=True)
                zeros = tuple(torch.autograd.grad(leaf.sgn().sum(), leaf)[0] for _ in range(2))
            if any(value.data_ptr() for value in zeros):
                self.skipTest("Requires a Torch sgn backward with unmaterialized zeros")
            weight = torch.ones(4)

            def calculate(left, right, weight):
                result = left + right + weight
                if native.capturing:
                    native.capturing.run = lambda: result.copy_(left + right + weight)
                return result

            args = (*zeros, weight)
            for options in (dict(borrowed_inputs=(0,)), dict(resources=(zeros[0],))):
                with self.assertRaisesRegex(ValueError, "addressable storage"):
                    prepare_cuda_graph(calculate, args, **options)
            self.assertFalse(native.log)
            prepared = prepare_cuda_graph(calculate, args, borrowed_inputs=(2,))
            self.addCleanup(prepared.close)
            torch.testing.assert_close(prepared(*args), weight)
            self.assertEqual(native.log.count(("retain_input", "caller")), 1)
            prepared.close()

    def test_wait_orders_external_updates_and_keeps_failed_work_and_owner_alive(self):
        from tierweave.runtime.backends.graphs import _quarantined_graphs

        with self.native() as (torch, native), torch.no_grad():
            source, resource = torch.ones(4), torch.zeros(4)

            class Calculation:
                def __call__(self, value):
                    resource.copy_(value + 1)
                    if native.capturing:
                        native.capturing.run = lambda: resource.copy_(value + 1)
                    return resource

            call = Calculation()
            reference = weakref.ref(call)
            prepared = prepare_cuda_graph(call, (source,), resources=(resource,))
            self.addCleanup(prepared.close)
            del call
            gc.collect()
            self.assertIsNotNone(reference(), "Persistent native owner must survive capture")
            prepared(source)
            native.current = _Stream("planning", native.log)
            native.log.clear()
            prepared.wait()
            self.assertEqual([item[0] for item in native.log], ["wait_event"])
            prepared.wait()
            self.assertEqual([item[0] for item in native.log], ["wait_event"],
                             "An ordered current stream must not wait twice")
            # Simulate failed external planning before a replay was submitted.
            native.current.fail = True
            with self.assertRaisesRegex(RuntimeError, "native drain failed"):
                prepared.close()
            self.assertIn(prepared, _quarantined_graphs)
            self.assertIsNotNone(reference())
            native.current.fail = False
            prepared.close()
            gc.collect()
            self.assertIsNone(reference())
            self.assertEqual(prepared.nbytes, 0)

    def test_wait_failure_invalidates_replay(self):
        with self.native() as (torch, native), torch.no_grad():
            source = torch.ones(4)

            def calculate(value):
                output = value + 1
                if native.capturing:
                    native.capturing.run = lambda: output.copy_(value + 1)
                return output

            prepared = prepare_cuda_graph(calculate, (source,))
            self.addCleanup(prepared.close)
            prepared(source)
            native.current = _Stream("other", native.log)
            with patch.object(native.current, "wait_event", side_effect=RuntimeError("dependency failed")):
                with self.assertRaisesRegex(RuntimeError, "dependency failed"):
                    prepared.wait()
            with self.assertRaisesRegex(RuntimeError, "closed or failed"):
                prepared(source)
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
                prepared(source, allow_miss=True)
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
                prepared(source, allow_miss=True)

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
        from tierweave.runtime.backends.device import IncompleteNativeCompletion
        from tierweave.runtime.backends.graphs import _quarantined_graphs

        with self.native() as (torch, native), torch.no_grad():
            before = len(_quarantined_graphs)
            observed = []
            source = torch.ones(3)
            source_ref = weakref.ref(source)

            def fail(value):
                observed.append(weakref.ref(value))
                native.current.fail = True
                raise ArithmeticError("calculation preparation failed")

            try:
                with self.assertRaisesRegex(IncompleteNativeCompletion, "calculation preparation failed") as caught:
                    prepare_cuda_graph(fail, (source,))
                self.assertIsInstance(caught.exception.__cause__, RuntimeError)
                self.assertIsInstance(caught.exception.__cause__.__context__, ArithmeticError)
                self.assertEqual(len(_quarantined_graphs), before + 1)
                pending = _quarantined_graphs[-1]
                self.assertGreater(pending.nbytes, 0)
                self.assertIs(pending._preparation_inputs[0], source)
                del source
                gc.collect()
                self.assertIsNotNone(source_ref())
                self.assertIsNotNone(observed[0]())
            finally:
                for pending in _quarantined_graphs[before:]:
                    pending._stream.fail = False
                    pending.close()
                    self.assertEqual(pending._preparation_inputs, ())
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

    def test_stable_borrowed_storage_and_declared_workspace(self):
        torch = self.torch
        with torch.no_grad():
            arena = torch.zeros(32, device="cuda")
            cache, workspace = arena[:16], arena[16:]
            source = torch.arange(16., device="cuda")

            def calculate(value, current_cache):
                return torch.add(value, current_cache, out=workspace)

            prepared = prepare_cuda_graph(calculate, (source, cache),
                                          borrowed_inputs=(1,), resources=(workspace,))
            self.addCleanup(prepared.close)
            first = prepared(source, cache)
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                prepared.wait()
                cache.fill_(3)
                second = prepared(source, cache)
            prepared.close()
            torch.testing.assert_close(first, source)
            torch.testing.assert_close(second, source + 3)


if __name__ == "__main__":
    unittest.main()
