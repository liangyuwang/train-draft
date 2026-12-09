"""Prepared device mechanics preserve transfer ownership and native stream waits.

The fake CUDA provider checks calls and lifetimes; it does not establish GPU
numerical behavior, DMA completion, or throughput.
"""
from contextlib import nullcontext
from dataclasses import FrozenInstanceError, dataclass
import gc
from types import SimpleNamespace
import unittest
import weakref
from unittest.mock import Mock, call, patch

from tierweave.core import TaskContext, TaskGraph
from tierweave.runtime.backends.device import device_operations_for, get_device_capabilities, prepare_device_operations
from tierweave.training.compilation.bindings import StepBindings, bind_step_graph
from tierweave.training.compilation.blocks import FunctionalStageLowerer


@dataclass(frozen=True)
class _Device:
    type: str
    index: int | None = None


def _device(value, index=None):
    if isinstance(value, _Device):
        return value
    kind, _, suffix = value.partition(":")
    return _Device(kind, int(suffix) if suffix else index)


class _Tensor:
    def __init__(self, device="cpu", *, dtype="float32", pinned=False, shape=(1,)):
        self.device, self.dtype, self.shape = _device(device), dtype, shape
        self.pinned = pinned
        self.is_pinned = Mock(return_value=pinned)
        self.pin_memory = Mock(side_effect=lambda: _Tensor(self.device, dtype=self.dtype, pinned=True,
                                                          shape=self.shape))
        self.to = Mock(side_effect=lambda device, **_: _Tensor(device, dtype=self.dtype, shape=self.shape))
        self.copy_ = Mock(return_value=self)
        self.reshape = Mock(side_effect=lambda shape: _Tensor(self.device, dtype=self.dtype,
                                                              pinned=self.pinned, shape=shape))


def _torch():
    event = SimpleNamespace(query=Mock(side_effect=AssertionError("unexpected event query")),
                            synchronize=Mock(side_effect=AssertionError("unexpected host wait")))
    stream = SimpleNamespace(record_event=Mock(return_value=event), wait_event=Mock(),
                             device=_Device("cuda", 2), cuda_stream=101,
                             synchronize=Mock(side_effect=AssertionError("unexpected stream synchronization")))
    cuda = SimpleNamespace(current_device=Mock(side_effect=AssertionError("explicit device")),
                           current_stream=Mock(return_value=stream),
                           get_rng_state=Mock(), set_rng_state=Mock(),
                           synchronize=Mock(side_effect=AssertionError("unexpected device synchronization")))
    tensor_module = SimpleNamespace(device=_device, Tensor=_Tensor, cuda=cuda,
        get_rng_state=Mock(), set_rng_state=Mock(),
        random=SimpleNamespace(fork_rng=Mock(return_value=nullcontext())),
        empty=Mock(side_effect=lambda shape, *, dtype, device, pin_memory:
                   _Tensor(device, dtype=dtype, pinned=pin_memory, shape=shape)))
    return tensor_module, stream, event


class DeviceOperationsTests(unittest.TestCase):
    def test_device_capabilities_are_inert_immutable_and_reject_unknown_types(self):
        with patch.dict("sys.modules", {"torch": None}):
            cpu, cuda = get_device_capabilities("cpu"), get_device_capabilities("cuda")
            self.assertEqual((cpu.device_type, cpu.pin_host_memory, cpu.host_transfer_kinds),
                             ("cpu", False, ()))
            self.assertEqual((cuda.device_type, cuda.pin_host_memory, cuda.host_transfer_kinds),
                             ("cuda", True, ("h2d", "d2h")))
            self.assertIs(get_device_capabilities("cuda"), cuda)
            with self.assertRaises(FrozenInstanceError):
                cuda.pin_host_memory = False
            for invalid in (None, True, 0, [], "", "cuda:0", "unknown"):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    get_device_capabilities(invalid)

    def test_cpu_preparation_and_staging_do_not_touch_cuda_or_pin_inputs(self):
        torch, _, _ = _torch()
        operations = prepare_device_operations("cpu", torch_module=torch)
        self.assertFalse(operations.pin_host_memory)
        self.assertIsNone(operations.record_external_event)
        self.assertIsNone(operations.wait_external_event)
        self.assertIsNone(operations.complete_external_event)
        tensor, marker = _Tensor(), object()
        for value in (tensor, marker, None):
            self.assertIs(operations.stage_input(value), value)
        tensor.is_pinned.assert_not_called()
        tensor.pin_memory.assert_not_called()
        torch.cuda.current_device.assert_not_called()
        torch.cuda.current_stream.assert_not_called()
        torch.get_rng_state.assert_not_called()
        torch.empty.assert_not_called()

    def test_cuda_staging_pins_only_unpinned_cpu_tensors(self):
        torch, _, _ = _torch()
        operations = prepare_device_operations("cuda:2", torch_module=torch)
        source = _Tensor()
        staged = operations.stage_input(source)
        self.assertTrue(staged.pinned)
        source.pin_memory.assert_called_once_with()
        for value in (staged, _Tensor("cuda:2")):
            self.assertIs(operations.stage_input(value), value)
            value.pin_memory.assert_not_called()
        marker = object()
        self.assertIs(operations.stage_input(marker), marker)
        copied = operations.copy_input(staged)
        self.assertEqual(copied.device, _Device("cuda", 2))
        staged.to.assert_called_once_with(_Device("cuda", 2), non_blocking=True)
        self.assertIs(operations.copy_input(marker), marker)
        torch.cuda.current_device.assert_not_called()
        torch.cuda.current_stream.assert_not_called()

    def test_event_callbacks_use_current_streams_and_pass_native_event_unchanged(self):
        torch, external_stream, event = _torch()
        consumer_stream = SimpleNamespace(wait_event=Mock())
        operations = prepare_device_operations("cuda:2", torch_module=torch)
        external_stream.record_event.assert_not_called()
        torch.cuda.get_rng_state.assert_not_called()
        torch.cuda.current_stream.side_effect = [external_stream, consumer_stream]
        recorded = operations.record_external_event()
        self.assertIs(recorded, event)
        operations.wait_external_event(recorded, TaskContext("begin", {}, None))
        consumer_stream.wait_event.assert_called_once_with(event)
        self.assertEqual(torch.cuda.current_stream.call_args_list,
                         [call(_Device("cuda", 2)), call(_Device("cuda", 2))])
        external_stream.record_event.assert_called_once_with()
        event.query.assert_not_called()
        event.synchronize.assert_not_called()
        torch.cuda.synchronize.assert_not_called()

    def test_explicit_completion_waits_only_for_its_event_and_propagates_failure(self):
        for native in (True, False):
            with self.subTest(native=native):
                torch, stream, event = _torch()
                operations = (prepare_device_operations("cuda:2", torch_module=torch) if native else
                              device_operations_for(SimpleNamespace(device=_Device("cuda", 2))))
                event.synchronize.side_effect = None
                with patch.dict("sys.modules", {"torch": None}):
                    operations.complete_external_event(event)
                event.synchronize.assert_called_once_with()
                event.query.assert_not_called()
                stream.record_event.assert_not_called()
                stream.wait_event.assert_not_called()
                torch.cuda.current_stream.assert_not_called()
                torch.cuda.synchronize.assert_not_called()
                event.synchronize.side_effect = RuntimeError("unconfirmed native completion")
                with self.assertRaisesRegex(RuntimeError, "unconfirmed native completion"):
                    operations.complete_external_event(event)
                event.synchronize.side_effect = None
                operations.complete_external_event(event)

    def test_failed_completion_retains_preparation_owner_until_successful_retry(self):
        from tierweave.runtime.backends.device import _quarantined_preparations

        class Owner:
            pass

        torch, _, event = _torch()
        operations = prepare_device_operations("cuda:2", torch_module=torch)
        before = len(_quarantined_preparations)
        owner = Owner()
        reference = weakref.ref(owner)
        event.synchronize.side_effect = RuntimeError("setup drain failed")
        with self.assertRaisesRegex(RuntimeError, "setup drain failed"):
            operations.complete_external_event(event, resources=(owner,))
        del owner
        gc.collect()
        self.assertIsNotNone(reference())
        self.assertEqual(len(_quarantined_preparations), before + 1)
        with self.assertRaisesRegex(RuntimeError, "setup drain failed"):
            operations.complete_external_event(event)
        self.assertIsNotNone(reference())
        self.assertEqual(len(_quarantined_preparations), before + 1)
        event.synchronize.side_effect = None
        operations.complete_external_event(event)
        gc.collect()
        self.assertIsNone(reference())
        self.assertEqual(len(_quarantined_preparations), before)

    def test_setup_stream_completion_needs_no_event_and_retries_by_native_handle(self):
        from tierweave.runtime.backends.device import _quarantined_preparations

        for native in (True, False):
            with self.subTest(native=native):
                torch, stream, _ = _torch()
                operations = (prepare_device_operations("cuda:2", torch_module=torch) if native else
                              device_operations_for(SimpleNamespace(device=_Device("cuda", 2))))
                before = len(_quarantined_preparations)
                stream.synchronize.side_effect = RuntimeError("setup stream failed")
                with patch.dict("sys.modules", {"torch": torch}):
                    with self.assertRaisesRegex(RuntimeError, "setup stream failed"):
                        operations.complete_external_event(resources=(object(),))
                    self.assertEqual(len(_quarantined_preparations), before + 1)
                    replacement = SimpleNamespace(device=stream.device, cuda_stream=stream.cuda_stream,
                                                  synchronize=Mock())
                    torch.cuda.current_stream.return_value = replacement
                    operations.complete_external_event()
                replacement.synchronize.assert_called_once_with()
                self.assertEqual(len(_quarantined_preparations), before)
                stream.record_event.assert_not_called()
                torch.cuda.synchronize.assert_not_called()

    def test_unknown_setup_stream_retains_resources_after_unrelated_completion(self):
        from tierweave.runtime.backends.device import _quarantined_preparations

        class Owner:
            pass

        for native in (True, False):
            with self.subTest(native=native):
                torch, stream, _ = _torch()
                operations = (prepare_device_operations("cuda:2", torch_module=torch) if native else
                              device_operations_for(SimpleNamespace(device=_Device("cuda", 2))))
                before = len(_quarantined_preparations)
                owner = Owner()
                reference = weakref.ref(owner)
                torch.cuda.current_stream.side_effect = RuntimeError("stream lookup failed")
                try:
                    with patch.dict("sys.modules", {"torch": torch}):
                        with self.assertRaisesRegex(RuntimeError, "stream lookup failed"):
                            operations.complete_external_event(resources=(owner,))
                        del owner
                        gc.collect()
                        self.assertIsNotNone(reference())
                        self.assertEqual(len(_quarantined_preparations), before + 1)
                        torch.cuda.current_stream.side_effect = None
                        stream.synchronize.side_effect = None
                        operations.complete_external_event()
                        self.assertIsNotNone(reference(), "A new current stream cannot certify the unknown stream")
                        self.assertEqual(len(_quarantined_preparations), before + 1)
                finally:
                    # Only fake native calls ran; remove this test's retention.
                    del _quarantined_preparations[before:]

    def test_scalar_download_retains_both_ends_and_cpu_scalar_needs_no_allocation(self):
        for device, pinned in (("cpu", False), ("cuda:2", True)):
            with self.subTest(device=device):
                torch, _, _ = _torch()
                operations = prepare_device_operations(device, torch_module=torch)
                source = _Tensor("cuda:2", dtype="float64")
                ctx = TaskContext("loss_host", {}, None)
                host = operations.copy_scalar_to_host(source, ctx)
                torch.empty.assert_called_once_with((), dtype="float64", device="cpu", pin_memory=pinned)
                self.assertEqual(ctx.retained, [source, host])
                source.reshape.assert_called_once_with(())
                host.copy_.assert_called_once()
                self.assertEqual(host.copy_.call_args.kwargs, {"non_blocking": True})
                torch.empty.reset_mock()
                cpu, cpu_ctx = _Tensor(), TaskContext("loss_host", {}, None)
                scalar = operations.copy_scalar_to_host(cpu, cpu_ctx)
                self.assertEqual(scalar.shape, ())
                self.assertEqual(cpu_ctx.retained, [])
                torch.empty.assert_not_called()

    def test_generic_host_copy_preserves_shape_and_requested_dtype_even_for_cpu_source(self):
        for native in (True, False):
            for device in ("cpu", "cuda:2"):
                with self.subTest(native=native, device=device):
                    torch, _, _ = _torch()
                    operations = (prepare_device_operations(device, torch_module=torch) if native else
                                  device_operations_for(SimpleNamespace(device=_device(device))))
                    for dtype in (None, "float32"):
                        source = _Tensor(dtype="float64", shape=(2,))
                        ctx = TaskContext("statistics_host", {}, None)
                        torch.empty.reset_mock()
                        with patch.dict("sys.modules", {"torch": torch}):
                            host = operations.copy_to_host(source, ctx, dtype=dtype)
                        torch.empty.assert_called_once_with((2,), dtype=dtype or "float64", device="cpu",
                                                            pin_memory=device != "cpu")
                        host.copy_.assert_called_once_with(source, non_blocking=True)
                        self.assertEqual(ctx.retained, [source, host])

    def test_metadata_fallback_defers_import_and_uses_backend_for_native_event_wait(self):
        owner = SimpleNamespace(device=_Device("cuda", 2))
        torch, stream, event = _torch()
        with patch.dict("sys.modules", {"torch": None}):
            operations = device_operations_for(owner)
            operations.wait_external_event(event, TaskContext("begin", {}, SimpleNamespace(torch=torch)))
        stream.wait_event.assert_called_once_with(event)
        with patch.dict("sys.modules", {"torch": torch}):
            source = _Tensor()
            staged = operations.stage_input(source)
            operations.copy_input(staged)
            staged.to.assert_called_once_with(owner.device, non_blocking=True)
            ctx = TaskContext("loss_host", {}, None)
            device_scalar = _Tensor("cuda:2")
            host = operations.copy_scalar_to_host(device_scalar, ctx)
            self.assertEqual(ctx.retained, [device_scalar, host])
            self.assertIs(operations.record_external_event(), event)

    def test_native_owner_binding_reused_and_cpu_metadata_can_run_identity_without_torch(self):
        torch, _, _ = _torch()
        operations = prepare_device_operations("cpu", torch_module=torch)
        owner = SimpleNamespace(device_operations=operations)
        self.assertIs(device_operations_for(owner), operations)
        marker = object()
        with patch.dict("sys.modules", {"torch": None}):
            fallback = device_operations_for(SimpleNamespace(device=_Device("cpu")))
            self.assertIs(fallback.stage_input(marker), marker)
        self.assertIsNone(fallback.record_external_event)
        self.assertIsNone(fallback.complete_external_event)

    def test_compiled_upload_keeps_staging_owner_and_uses_fresh_bindings(self):
        torch, stream, event = _torch()
        operations = prepare_device_operations("cuda:2", torch_module=torch)
        store = SimpleNamespace(device=operations.device, device_operations=operations, entries={},
                                begin_step=Mock())
        initial = SimpleNamespace(input=_Tensor(), target=None)
        with patch.dict("sys.modules", {"torch": None}):
            lowerer = FunctionalStageLowerer(store, (), (initial,), version=0, prefetch_depth=1,
                loss_fn=None, prefix="step", dynamic_step=True)
            template = TaskGraph()
            lowerer.setup(template)
            lowerer.input(template, "input", 0, ())
        self.assertEqual(tuple(template.tasks), ("step/begin", "step/mb0/input_stage", "input"))
        stream.record_event.assert_not_called()
        for version in (3, 4):
            batch = SimpleNamespace(input=_Tensor(), target=None)
            bound = bind_step_graph(template, StepBindings(version, (batch,), None, 1.0, event))
            bound.tasks["step/begin"].action(TaskContext("step/begin", {}, None))
            store.begin_step.assert_called_with(version)
            staged = bound.tasks["step/mb0/input_stage"].action(TaskContext("step/mb0/input_stage", {}, None))
            ctx = TaskContext("input", {"step/mb0/input_stage": staged}, None)
            result = bound.tasks["input"].action(ctx)
            self.assertEqual(result.device, operations.device)
            self.assertEqual(ctx.retained, [staged])
            batch.input.pin_memory.assert_called_once_with()
        self.assertEqual(stream.wait_event.call_args_list, [call(event), call(event)])
        stream.record_event.assert_not_called()
        torch.cuda.synchronize.assert_not_called()


if __name__ == "__main__":
    unittest.main()
