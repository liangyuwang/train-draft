"""Allocation/lifetime contracts, runnable without a tensor environment."""
import gc
import importlib.util
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

from tierweave.runtime.memory import PinnedPool
from tierweave.training.state.buffers import BufferSlotPlan, TEMPORARY_DEVICE_SLOT_GROUPS
from tierweave.training.state.store import DeviceOptimizerState, DeviceUpdate, ParameterStore


class Storage:
    pass


class _Dtype(str):
    @property
    def itemsize(self):
        return {"torch.float32": 4, "torch.bfloat16": 2}[self]


class Tensor:
    layout = "torch.strided"
    is_nested = False
    is_quantized = False

    def __init__(self, shape, dtype, device="cpu", storage=None):
        self.shape = (shape,) if isinstance(shape, int) else tuple(shape)
        self.dtype = dtype
        self.device = SimpleNamespace(type=str(device).split(":")[0])
        self.storage = storage if storage is not None else Storage()

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return _Dtype(self.dtype).itemsize

    def narrow(self, axis, offset, count):
        if axis != 0 or offset + count > self.numel():
            raise ValueError("Invalid storage slice")
        return Tensor((count,), self.dtype, self.device.type, self.storage)

    def view(self, shape):
        if math.prod(shape) != self.numel():
            raise ValueError("Invalid view")
        return Tensor(shape, self.dtype, self.device.type, self.storage)

    def copy_(self, other):
        if getattr(other, "fail_copy", False):
            raise RuntimeError("Copy failed")
        return self


class TrackedTorch:
    float32 = _Dtype("torch.float32")
    bfloat16 = _Dtype("torch.bfloat16")
    strided = "torch.strided"

    def __init__(self):
        self.device_allocations = []

    def empty(self, shape, *, dtype, device="cpu", pin_memory=False):
        tensor = Tensor(shape, dtype, device)
        if str(device).startswith("cuda"):
            self.device_allocations.append(weakref.ref(tensor.storage))
        return tensor


class TemporaryOptimizerBufferTests(unittest.TestCase):
    def setUp(self):
        self.torch = TrackedTorch()
        self.patch = patch.dict("sys.modules", {"torch": self.torch})
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def template(self, size=4, dtype="torch.float32"):
        return Tensor(size, dtype, "meta")

    def test_prepare_reserves_budget_without_allocating_device_storage(self):
        pool = PinnedPool(128, pin=False, device="cuda:0")
        with patch.object(self.torch, "empty", side_effect=AssertionError("Unexpected allocation")):
            pool.prepare("temporary", {"float32": 12, "bfloat16": 8}, 2, persistent=False)
        self.assertEqual(pool.reserved_bytes, 128)
        self.assertEqual(pool.allocated_bytes, 0)
        self.assertFalse(self.torch.device_allocations)
        self.assertEqual(pool.active_leases, 0)

    def test_actual_lease_size_is_allocated_and_storage_dies_on_release(self):
        pool = PinnedPool(128, pin=False, device="cuda:0")
        pool.prepare("temporary", {"float32": 16}, 2, persistent=False)
        first = pool.allocate({"momentum": self.template()}, group="temporary")
        storage = weakref.ref(first.tensors["momentum"].storage)
        self.assertEqual(pool.allocated_bytes, 16)
        second = pool.allocate({"momentum": self.template(8)}, group="temporary")
        self.assertEqual(pool.allocated_bytes, 48)
        with self.assertRaises(MemoryError):
            pool.allocate({"momentum": self.template()}, group="temporary")
        first.release()
        gc.collect()
        self.assertIsNone(storage())
        self.assertEqual(pool.allocated_bytes, 32)
        replacement = pool.allocate({"momentum": self.template()}, group="temporary")
        self.assertEqual(replacement.generation, first.generation + 1)
        first.release()  # Idempotent old release cannot retire the new generation.
        self.assertEqual(pool.active_leases, 2)
        second.release()
        replacement.release()
        self.assertEqual((pool.used_bytes, pool.allocated_bytes, pool.active_leases), (0, 0, 0))
        self.assertTrue(all(reference() is None for reference in self.torch.device_allocations))

    def test_persistent_and_temporary_groups_have_independent_lifetimes(self):
        pool = PinnedPool(64, pin=False, device="cuda:0")
        pool.prepare("weights", {"float32": 8}, 1)
        pool.prepare("optimizer", {"float32": 8}, 1, persistent=False)
        weights = pool.allocate({"weight": self.template()}, group="weights")
        original = weakref.ref(weights.tensors["weight"].storage)
        update = pool.allocate({"direction": self.template()}, group="optimizer")
        self.assertEqual(pool.allocated_bytes, 48)
        update.release()
        weights.release()
        self.assertEqual(pool.allocated_bytes, 32)
        self.assertIsNotNone(original())
        self.assertEqual(pool.reserved_bytes, 64)
        with self.assertRaises(MemoryError):
            pool.allocate({"unbudgeted": self.template()})

    def test_failed_acquisition_does_not_hold_storage_or_consume_a_slot(self):
        pool = PinnedPool(32, pin=False, device="cuda:0")
        pool.prepare("temporary", {"float32": 8}, 1, persistent=False)
        template = self.template()
        template.fail_copy = True
        with self.assertRaisesRegex(RuntimeError, "Copy failed"):
            pool.allocate({"momentum": template}, copy=True, group="temporary")
        gc.collect()
        self.assertEqual((pool.used_bytes, pool.allocated_bytes, pool.active_leases), (0, 0, 0))
        self.assertTrue(all(reference() is None for reference in self.torch.device_allocations))
        pool.allocate({"momentum": self.template()}, group="temporary").release()

    def test_empty_payload_and_persistence_validation(self):
        pool = PinnedPool(16, pin=False, device="cuda:0")
        pool.prepare("empty", {"float32": 0}, 1, persistent=False)
        pool.allocate({"empty": self.template(0)}, group="empty").release()
        self.assertEqual(pool.allocated_bytes, 0)
        with self.assertRaises(ValueError):
            pool.prepare("empty", {}, 1, persistent=True)
        with self.assertRaises(TypeError):
            pool.prepare("invalid", {}, 1, persistent=1)

    def test_held_optimizer_results_drop_all_device_aliases_on_retirement(self):
        pool = PinnedPool(64, pin=False, device="cuda:0")
        pool.prepare("in", {"float32": 4}, 1, persistent=False)
        pool.prepare("out", {"float32": 8}, 1, persistent=False)
        incoming = pool.allocate({"momentum": self.template()}, group="in")
        outgoing = pool.allocate({"direction": self.template(), "momentum": self.template()}, group="out")
        loaded = DeviceOptimizerState("bucket", 0, 1, dict(incoming.tensors), incoming)
        update = DeviceUpdate("bucket", 0, 1, outgoing.tensors["direction"],
                              {"momentum": outgoing.tensors["momentum"]}, outgoing)
        store = object.__new__(ParameterStore)
        loaded._for_target(store, SimpleNamespace(id="bucket"))
        update._from_loaded(store, loaded)
        store.release_bucket_update(update, loaded)
        gc.collect()
        self.assertFalse(loaded.states)
        self.assertFalse(update.states)
        self.assertIsNone(update.direction)
        self.assertTrue(all(reference() is None for reference in self.torch.device_allocations))
        self.assertEqual(pool.allocated_bytes, 0)

    def test_store_configures_optimizer_scratch_without_eager_allocation(self):
        layout = {name: ({"float32": 8}, 2) for name in TEMPORARY_DEVICE_SLOT_GROUPS}
        layout["weights"] = ({"float32": 4}, 1)
        store = object.__new__(ParameterStore)
        from threading import RLock
        store._slot_signature = None
        store.weights = SimpleNamespace(lock=RLock(), device="cuda:0", pool=PinnedPool(128, pin=False),
                                        require_drained=lambda: None,
                                        configure_retained_weights=lambda keys: None)
        store._buffer_slot_plan = lambda *args, **kwargs: BufferSlotPlan(({}, layout), ())
        store.configure_slots(1, 2)
        pool = store.weights.device_pool
        self.assertEqual(pool.allocated_bytes, 16)
        self.assertEqual(len(self.torch.device_allocations), 1)
        for name in TEMPORARY_DEVICE_SLOT_GROUPS:
            self.assertTrue(all(not slot.tensors and not slot.persistent for slot in pool._slots[name]))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed; no installation attempted")
class TensorBufferLifetimeTests(unittest.TestCase):
    def test_real_tensor_views_and_optimizer_wrappers_release_backing_storage(self):
        import torch

        pool = PinnedPool(128, pin=False)
        pool.prepare("optimizer", {"float32": 16}, 2, persistent=False)
        payload = pool.allocate({"momentum": torch.ones(8)}, copy=True, group="optimizer")
        base = weakref.ref(payload.tensors["momentum"]._base)
        loaded = DeviceOptimizerState("bucket", 0, 1, dict(payload.tensors), payload)._issued_by(self)
        torch.testing.assert_close(loaded.states["momentum"], torch.ones(8))
        loaded.release()
        gc.collect()
        self.assertIsNone(base())
        self.assertEqual(pool.allocated_bytes, 0)

    def test_cuda_prepare_and_release_do_not_hold_optimizer_tensor_memory(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        pool = PinnedPool(8192, pin=False, device=torch.device("cuda", torch.cuda.current_device()))
        pool.prepare("optimizer", {"float32": 1024}, 2, persistent=False)
        self.assertEqual(torch.cuda.memory_allocated(), baseline)
        payload = pool.allocate({"momentum": torch.empty(1024, device="meta")}, group="optimizer")
        payload.tensors["momentum"].zero_()
        torch.cuda.synchronize()  # Mirrors completed-DMA retirement in the runtime.
        self.assertGreaterEqual(torch.cuda.memory_allocated(), baseline + 4096)
        payload.release()
        self.assertEqual(torch.cuda.memory_allocated(), baseline)


if __name__ == "__main__":
    unittest.main()
