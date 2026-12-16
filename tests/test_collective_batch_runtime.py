"""NCCL batch protocol and failure handling without a CUDA installation."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import dataclass, replace
import gc
import math
import pickle
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

from tierweave.communication.backends.nccl import communication_validation
from tierweave.core import CommunicationCall, GroupSpec, Lane, Task, TaskContext
from tierweave.runtime import Communicator
from tierweave.runtime.coalescing import probe_coalescing_capability, submit_collective_batch
from test_fused_runtime import backend_fixture


@dataclass(frozen=True)
class _Device:
    type: str
    index: int | None = None

    def __str__(self):
        return self.type if self.index is None else f"{self.type}:{self.index}"


def _device(value, index=None):
    if isinstance(value, _Device):
        return value
    if ":" in value:
        kind, ordinal = value.split(":")
        return _Device(kind, int(ordinal))
    return _Device(value, index)


class _Tensor:
    def __init__(self, pointer, *, shape=(4,), dtype="float32", device="cuda:0", contiguous=True):
        self.shape = shape
        self.dtype = f"torch.{dtype}"
        self.device = _device(device)
        self.pointer = pointer
        self.contiguous = contiguous

    def is_contiguous(self):
        return self.contiguous

    def numel(self):
        return math.prod(self.shape)

    def data_ptr(self):
        return self.pointer

    def element_size(self):
        return 4


class _Handle:
    backend = "nccl"

    def _start_coalescing(self, device):
        pass

    def _end_coalescing(self, device):
        pass

    def allreduce_coalesced(self, *args):
        pass


class CollectiveBatchRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.failure_at = None
        self.exit_failure = False
        self.log_calls = 0
        self.torch = ModuleType("torch")
        self.dist = ModuleType("torch.distributed")
        self.c10d = ModuleType("torch.distributed.distributed_c10d")
        self.torch.__version__ = "2.5.1"
        self.torch.Tensor = _Tensor
        self.torch.device = _device
        self.torch.cuda = SimpleNamespace(is_available=lambda: True, current_device=lambda: 0,
                                         nccl=SimpleNamespace(version=lambda: (2, 20, 5)))
        self.torch.distributed = self.dist
        self.dist.distributed_c10d = self.c10d
        self.dist.is_available = lambda: True
        self.dist.is_initialized = lambda: True
        self.dist.get_backend = lambda handle: handle.backend
        self.dist.ReduceOp = SimpleNamespace(SUM="sum", MAX="max")
        test = self

        class Aggregate:
            def wait(self):
                test.log.append(("aggregate_wait",))

        class Individual:
            def wait(self):
                raise AssertionError("Individual work must not be joined inside a coalesced batch")

        @contextmanager
        def manager(group=None, device=None, async_ops=False):
            self.log.append(("enter", group, device, async_ops))
            yield Aggregate()
            self.log.append(("exit",))
            if self.exit_failure:
                raise RuntimeError("exit failed")

        self.c10d._coalescing_manager = manager

        def submit(operation, tensor, **kwargs):
            self.log_calls += 1
            self.log.append((operation, tensor, kwargs))
            if self.log_calls == self.failure_at:
                raise RuntimeError("submission failed")
            return Individual()

        for operation in ("reduce", "broadcast", "all_reduce"):
            setattr(self.dist, operation, lambda tensor, op_name=operation, **kwargs: submit(op_name, tensor, **kwargs))
        self.handle = _Handle()
        spec = GroupSpec("world", "world", (0, 1))
        self.groups = SimpleNamespace(rank=0, specs={"world": spec}, handles={"world": self.handle}, _closed=False)

        def resolve(name, *, cpu=False):
            if self.groups._closed:
                raise RuntimeError("Process groups are closed")
            return self.groups.specs[name], self.groups.handles[name]

        self.groups.resolve = resolve
        modules = {"torch": self.torch, "torch.distributed": self.dist,
                   "torch.distributed.distributed_c10d": self.c10d}
        patcher = patch.dict("sys.modules", modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.communicator = Communicator(self.groups)
        self.communicator.configure_coalescing("cuda:0", enabled=True)

    def fixture(self, operation="reduce"):
        calls = tuple(CommunicationCall(
            index, "world", operation, (4,), "float32", root=index if operation in {"reduce", "broadcast"} else None,
            communication_queue="world",
        ) for index in range(2))
        tensors = (_Tensor(1024), _Tensor(2048))
        context = TaskContext("batch", {}, SimpleNamespace(device=_device("cuda:0")), lane=Lane.COMM,
                              communication_order=0, communication_queue="world")
        context.coalesced = (0, 1)
        return context, tensors, calls

    def test_homogeneous_operations_preserve_order_roots_and_aggregate_completion(self):
        for operation in ("reduce", "broadcast", "all_reduce_sum", "all_reduce_max"):
            with self.subTest(operation=operation):
                self.log.clear()
                context, tensors, calls = self.fixture(operation)
                result = self.communicator.collective_batch(context, tensors, calls=calls)
                self.assertEqual(result, tensors)
                self.assertEqual(context.retained, list(tensors))
                self.assertEqual(len(context.works), 1)
                device = tensors[0].device if operation in {"reduce", "broadcast"} else None
                self.assertEqual(self.log[0], ("enter", self.handle, device, True))
                self.assertEqual(self.log[-1], ("exit",))
                self.assertNotIn(("aggregate_wait",), self.log)
                records = self.log[1:3]
                self.assertEqual([record[1] for record in records], list(tensors))
                for index, record in enumerate(records):
                    self.assertTrue(record[2]["async_op"])
                    self.assertIs(record[2]["group"], self.handle)
                    if operation in {"reduce", "broadcast"}:
                        self.assertEqual(record[2]["dst" if operation == "reduce" else "src"], index)
                    if operation != "broadcast":
                        self.assertEqual(record[2]["op"], "max" if operation == "all_reduce_max" else "sum")
                context.works[0].wait()
                self.assertEqual(self.log[-1], ("aggregate_wait",))

    def test_unsupported_homogeneous_operation_or_dtype_never_enters_the_manager(self):
        for kind, dtype in (("all_to_all", "float32"), ("all_reduce_sum", "int16")):
            with self.subTest(kind=kind, dtype=dtype):
                context, tensors, calls = self.fixture(kind)
                for tensor in tensors:
                    tensor.dtype = "torch." + dtype
                calls = tuple(replace(call, dtype=dtype) for call in calls)
                with self.assertRaisesRegex(ValueError, "operation|dtype"):
                    self.communicator.collective_batch(context, tensors, calls=calls)
                self.assertEqual(self.log, [])
                self.assertEqual(context.works, [])

    def test_invalid_later_tensor_prevents_every_submission(self):
        for invalid in (_Tensor(2048, shape=(5,)), _Tensor(2048, dtype="float16"),
                        _Tensor(2048, device="cpu"), _Tensor(2048, device="cuda:1"),
                        _Tensor(2048, contiguous=False), _Tensor(1028), object()):
            with self.subTest(invalid=invalid):
                context, tensors, calls = self.fixture()
                with self.assertRaises(ValueError):
                    self.communicator.collective_batch(context, (tensors[0], invalid), calls=calls)
                self.assertEqual(self.log, [])
                self.assertEqual(context.works, [])

    def test_invalid_later_call_prevents_every_submission(self):
        context, tensors, calls = self.fixture()
        for invalid in (replace(calls[1], root=2), replace(calls[1], root=None),
                        replace(calls[1], operation="broadcast"), replace(calls[1], dtype="float16"),
                        replace(calls[1], order=0), replace(calls[1], communication_queue=None)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.communicator.collective_batch(context, tensors, calls=(calls[0], invalid))
            self.assertEqual(self.log, [])

    def test_task_ordinals_queue_lane_and_backend_device_are_checked(self):
        for name, value in (("coalesced", (0, 2)), ("communication_queue", None),
                            ("communication_order", 1), ("lane", Lane.CPU_COMM),
                            ("backend", SimpleNamespace(device=_device("cuda:1")))):
            with self.subTest(name=name):
                context, tensors, calls = self.fixture()
                setattr(context, name, value)
                with self.assertRaises(ValueError):
                    self.communicator.collective_batch(context, tensors, calls=calls)
                self.assertEqual(self.log, [])

    def test_submission_failure_exits_manager_and_tracks_aggregate(self):
        for exit_failure in (False, True):
            with self.subTest(exit_failure=exit_failure):
                self.log.clear()
                self.log_calls = 0
                self.failure_at, self.exit_failure = 2, exit_failure
                context, tensors, calls = self.fixture()
                with self.assertRaisesRegex(RuntimeError, "submission failed"):
                    self.communicator.collective_batch(context, tensors, calls=calls)
                self.assertEqual(self.log[-1], ("exit",))
                self.assertEqual(len(context.works), 1)
                if exit_failure:
                    with self.assertRaisesRegex(RuntimeError, "exit failed"):
                        context.join_works()
                else:
                    context.join_works()
                self.assertEqual(self.log[-1], ("aggregate_wait",))

    def test_exit_failure_is_preserved_and_aggregate_stays_tracked(self):
        self.exit_failure = True
        context, tensors, calls = self.fixture()
        with self.assertRaisesRegex(RuntimeError, "exit failed"):
            self.communicator.collective_batch(context, tensors, calls=calls)
        self.assertEqual(len(context.works), 1)

    def test_existing_work_is_joined_before_opening_the_batch(self):
        context, tensors, calls = self.fixture()
        context.track_work(SimpleNamespace(wait=lambda: self.log.append(("previous_wait",))))
        self.communicator.collective_batch(context, tensors, calls=calls)
        self.assertEqual(self.log[0], ("previous_wait",))
        self.assertEqual(self.log[1][0], "enter")
        self.assertEqual(len(context.works), 2)

    def test_cuda_batch_keeps_inputs_until_event_and_only_consumers_wait(self):
        backend, cuda, stream_log = backend_fixture(delays=(None, 0, 0))
        backend.device = _device("cuda:0")
        _, _, calls = self.fixture()
        references = []

        def batch(ctx):
            tensors = (_Tensor(1024), _Tensor(2048))
            references.extend(weakref.ref(tensor) for tensor in tensors)
            self.communicator.collective_batch(ctx, tensors, calls=calls)
            # No result alias keeps these inputs alive on the caller's behalf.
            return None

        try:
            completion = backend.submit(Task("batch", Lane.COMM, batch, communication_order=0,
                                             communication_queue="world", coalesced=(0, 1)), {})
            self.log.clear()  # The mock's call log must not retain the tensors.
            gc.collect()
            self.assertFalse(completion.done())
            self.assertTrue(all(reference() is not None for reference in references))
            backend.submit(Task("independent", Lane.COMPUTE, lambda ctx: None), {})
            self.assertFalse(any(entry[0] == "wait_event" for entry in stream_log))
            backend.submit(Task("consumer", Lane.COMPUTE, lambda ctx: None), {"batch": completion})
            completion.discard_value()
            waits = [entry for entry in stream_log if entry[0] == "wait_event"]
            self.assertEqual(len(waits), 1)
            self.assertIs(waits[0][2], completion.event)
            self.assertEqual(len(waits), 1)
            self.assertIs(waits[0][2], completion.event)
            self.assertFalse(any(entry[0] == "synchronize" for entry in stream_log))
            cuda.events[0].ready = True
            self.assertTrue(completion.done())
            gc.collect()
            self.assertTrue(all(reference() is None for reference in references))
        finally:
            backend.close()

    def test_cuda_partial_failure_keeps_inputs_until_close_drains_event(self):
        backend, _, stream_log = backend_fixture(delays=(None,))
        backend.device = _device("cuda:0")
        _, _, calls = self.fixture()
        self.failure_at = 2
        references = []

        def batch(ctx):
            tensors = (_Tensor(1024), _Tensor(2048))
            references.extend(weakref.ref(tensor) for tensor in tensors)
            self.communicator.collective_batch(ctx, tensors, calls=calls)

        try:
            with self.assertRaisesRegex(RuntimeError, "submission failed"):
                backend.submit(Task("batch", Lane.COMM, batch, communication_order=0,
                                    communication_queue="world", coalesced=(0, 1)), {})
            self.assertEqual(self.log[-2:], [("exit",), ("aggregate_wait",)])
            self.log.clear()
            gc.collect()
            self.assertTrue(all(reference() is not None for reference in references))
            self.assertFalse(any(entry[0] == "synchronize" for entry in stream_log))
        finally:
            backend.close()
        gc.collect()
        self.assertTrue(any(entry[0] == "synchronize" for entry in stream_log))
        self.assertTrue(all(reference() is None for reference in references))

    def test_unconfigured_or_changed_route_is_rejected_without_launch(self):
        context, tensors, calls = self.fixture()
        with self.assertRaisesRegex(ValueError, "negotiated"):
            Communicator(self.groups).collective_batch(context, tensors, calls=calls)
        self.groups.handles["world"] = _Handle()
        with self.assertRaisesRegex(ValueError, "changed"):
            self.communicator.collective_batch(context, tensors, calls=calls)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.communicator.validate_coalescing("cuda:0")
        self.assertEqual(self.log, [])

    def test_capability_is_picklable_and_independent_of_queue_concurrency(self):
        capability = probe_coalescing_capability(self.groups, "cuda")
        self.assertTrue(capability.supported, capability.reason)
        self.assertEqual(capability.compatibility, ("nccl-collective-batch-v1", "2.5.1", (2, 20, 5)))
        self.assertEqual(pickle.loads(pickle.dumps(capability)), capability)
        self.communicator.validate_coalescing("cuda:0")

    def test_copied_context_does_not_keep_readings_after_validation(self):
        with patch.object(self.torch.cuda, "is_available", return_value=True) as available:
            with communication_validation():
                self.assertTrue(probe_coalescing_capability(self.groups, "cuda:0").supported)
                copied = copy_context()
            for expected in (False, True):
                available.return_value = expected
                capability = copied.run(probe_coalescing_capability, self.groups, "cuda:0")
                self.assertEqual(capability.supported, expected)

    def test_cpu_gloo_missing_api_and_future_major_fall_back_at_probe(self):
        self.assertFalse(probe_coalescing_capability(self.groups, "cpu").supported)
        self.handle.backend = "gloo"
        self.assertFalse(probe_coalescing_capability(self.groups, "cuda:0").supported)
        self.handle.backend = "nccl"
        self.torch.__version__ = "3.0.0"
        self.assertFalse(probe_coalescing_capability(self.groups, "cuda:0").supported)
        self.torch.__version__ = "2.5.1"
        self.c10d._coalescing_manager = lambda incompatible: None
        self.assertFalse(probe_coalescing_capability(self.groups, "cuda:0").supported)
        self.assertEqual(self.log, [])

    def test_unavailable_cuda_does_not_require_a_current_device(self):
        with patch.object(self.torch.cuda, "is_available", return_value=False), \
                patch.object(self.torch.cuda, "current_device", side_effect=AssertionError("unexpected binding")):
            self.assertFalse(probe_coalescing_capability(self.groups, "cuda").supported)

    def test_probe_rejects_a_narrowed_ordinal_before_querying_cuda(self):
        with patch.object(self.torch, "device", return_value=_device("cuda:0")), \
                patch.object(self.torch.cuda, "is_available", side_effect=AssertionError("unexpected probe")):
            result = probe_coalescing_capability(self.groups, "cuda:256")
        self.assertFalse(result.supported)
        self.assertIn("index", result.reason)

    def test_configuration_is_frozen_and_unsupported_enablement_fails(self):
        with self.assertRaisesRegex(ValueError, "Rebuild"):
            self.communicator.configure_coalescing("cuda:0", enabled=False)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            Communicator(self.groups).configure_coalescing("cpu", enabled=True)
        unconfigured = Communicator(self.groups)
        unconfigured.configure_coalescing("cuda:0", enabled=False)
        unconfigured.configure_coalescing("cuda:0", enabled=True)
        self.torch.__version__ = "2.6.0"
        with self.assertRaisesRegex(ValueError, "changed"):
            self.communicator.validate_coalescing("cuda:0")


class InstalledTorchCoalescingTests(unittest.TestCase):
    def test_native_manager_does_not_hide_an_unconfirmed_aggregate_wait(self):
        try:
            import torch
            import torch.distributed as dist
        except ImportError:
            self.skipTest("PyTorch is not installed (no installation attempted)")

        class Group:
            def allreduce_coalesced(self, tensors, options):
                return handle

        tensors = (torch.ones(2), torch.ones(3))
        calls = tuple(CommunicationCall(index, "world", "all_reduce_sum", tuple(tensor.shape),
                                        "float32", communication_queue="world")
                      for index, tensor in enumerate(tensors))
        for handle, reason in ((SimpleNamespace(wait=lambda: False), "False"), (None, "no aggregate")):
            with self.subTest(reason=reason):
                context = TaskContext("batch", {}, None, lane=Lane.COMM, communication_order=0,
                                      communication_queue="world", coalesced=(0, 1))
                submit_collective_batch(context, tensors, calls, handle=Group(), dist=dist)
                with self.assertRaisesRegex(RuntimeError, reason):
                    context.join_works()

    def test_actual_python_all_reduce_capture_uses_only_aggregate_backend_path(self):
        try:
            import torch
            import torch.distributed as dist
        except ImportError:
            self.skipTest("PyTorch is not installed (no installation attempted)")

        # Real installed Python c10d manager and all_reduce; only the final PG
        # transport is replaced. This validates manager semantics, not NCCL.
        log = []

        class Group:
            def _start_coalescing(self, device):
                raise AssertionError("Captured all-reduce must not start a second native group")

            def _end_coalescing(self, device):
                raise AssertionError("Captured all-reduce must not replace its aggregate work")

            def allreduce_coalesced(self, tensors, options):
                log.append(("coalesced", tuple(tensor.shape for tensor in tensors), options.reduceOp))
                return SimpleNamespace(wait=lambda: log.append(("wait",)))

        for operation, expected in (("all_reduce_sum", dist.ReduceOp.SUM),
                                    ("all_reduce_max", dist.ReduceOp.MAX)):
            with self.subTest(operation=operation):
                log.clear()
                tensors = (torch.ones(2), torch.ones(3, 4))
                calls = tuple(CommunicationCall(index, "world", operation, tuple(tensor.shape), "float32",
                                                communication_queue="world")
                              for index, tensor in enumerate(tensors))
                context = TaskContext("batch", {}, None, lane=Lane.COMM, communication_order=0,
                                      communication_queue="world", coalesced=(0, 1))
                submit_collective_batch(context, tensors, calls, handle=Group(), dist=dist)
                self.assertEqual(log, [("coalesced", ((2,), (3, 4)), expected)])
                self.assertEqual(len(context.works), 1)
                context.works[0].wait()
                self.assertEqual(log[-1], ("wait",))


if __name__ == "__main__":
    unittest.main()
