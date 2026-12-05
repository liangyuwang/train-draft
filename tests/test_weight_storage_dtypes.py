"""Raw physical weight storage: byte fidelity, version cohorts and CPU transfers.

FP8 bit patterns include NaNs and signed zeros deliberately. These are storage
tests, not quantizer or native low-precision arithmetic validation.
"""
import importlib.util
import unittest
from unittest import mock

from tierweave.core.weights import WEIGHT_STORAGE_DTYPES


RAW_DTYPES = (
    "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz", "int8", "uint8",
)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class WeightStorageDtypeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch

    def raw(self, dtype, *, reverse=False):
        torch = self.torch
        data = torch.arange(256, dtype=torch.uint8)
        if reverse:
            data = data.flip(0)
        return data.reshape(16, 16).view(getattr(torch, dtype))

    def assert_bytes_equal(self, actual, expected):
        torch = self.torch
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(torch.equal(actual.contiguous().reshape(-1).view(torch.uint8),
                                    expected.contiguous().reshape(-1).view(torch.uint8)))

    def context(self):
        from tierweave.core import TaskContext

        return TaskContext("raw-storage", {}, None)

    def make_store(self, values, *, residency=None, budget=16384, rank=0):
        from tierweave.runtime.weights import Residency, WeightSpec, WeightStore

        store = WeightStore("cpu", rank=rank, max_pinned_bytes=budget)
        for key, value in values.items():
            store.register(WeightSpec(key, dtype=str(value.dtype).removeprefix("torch."),
                                      residency=residency or Residency.RESIDENT), value)
        return store

    def publish_local(self, store, key, value, version):
        from tierweave.runtime.weights import Residency

        store.prepare_publication(key, value, version)
        tensor = None
        if store.entries[key].spec.residency is Residency.RESIDENT:
            staging = store.publication_stage(key, version)
            try:
                tensor = store.load_publication(staging, self.context())
            finally:
                staging.release()  # Native CPU copies have completed.
        store.commit_local_publication(key, version, tensor)

    def test_resident_raw_types_preserve_every_bit_without_aliasing_sources(self):
        torch = self.torch
        self.assertEqual(WEIGHT_STORAGE_DTYPES,
                         frozenset((*RAW_DTYPES, "float16", "bfloat16", "float32")))
        for name in RAW_DTYPES:
            with self.subTest(dtype=name):
                source = self.raw(name)
                expected = source.clone()
                store = self.make_store({"payload": source})
                entry = store.entries["payload"]
                self.assertNotEqual(entry.backing.data_ptr(), source.data_ptr())
                self.assertNotEqual(entry.gpu_weight.data_ptr(), entry.backing.data_ptr())
                source.view(torch.uint8).zero_()
                lease = store.acquire_weights(("payload",), 0)
                try:
                    self.assert_bytes_equal(entry.backing, expected)
                    self.assert_bytes_equal(lease.tensors["payload"], expected)
                    self.assertTrue(lease.storage_aliases(lease.tensors["payload"].reshape(-1)))
                finally:
                    store.release_weights(lease)
                self.assertFalse(lease.tensors)
                store.require_drained()

    def test_registration_rejects_implicit_quantization_and_invalid_physical_sources(self):
        from tierweave.runtime.weights import WeightSpec, WeightStore

        torch = self.torch
        for name in RAW_DTYPES:
            store = WeightStore("cpu")
            inputs = [torch.ones(16, 16, dtype=torch.float32)]
            inputs.append(self.raw("uint8" if name != "uint8" else "int8"))
            for source in inputs:
                with self.subTest(dtype=name, source_dtype=source.dtype), \
                        mock.patch.object(torch.Tensor, "clone", side_effect=AssertionError("Allocated before validation")), \
                        self.assertRaisesRegex(ValueError, "registered dtype"):
                    store.register(WeightSpec("payload", dtype=name), source)
            self.assertFalse(store.entries)
        invalid = (
            torch.empty(0), torch.ones(2, device="meta"),
            torch.sparse_coo_tensor(torch.tensor([[0]]), torch.tensor([1.0]), (2,)),
            torch.quantize_per_tensor(torch.ones(2), 1.0, 0, torch.quint8), object(),
        )
        for value in invalid:
            store = WeightStore("cpu")
            with self.subTest(source=type(value)), self.assertRaisesRegex(ValueError, "dense strided CPU"):
                store.register(WeightSpec("weight", dtype="float32"), value)
            self.assertFalse(store.entries)
        # A strided source is copied in logical element order into owned storage.
        value = self.raw("float8_e4m3fn").t()
        entry = self.make_store({"payload": value}).entries["payload"]
        self.assertTrue(entry.backing.is_contiguous())
        self.assert_bytes_equal(entry.backing, value)

    def test_existing_float_targets_keep_explicit_conversion(self):
        from tierweave.runtime.weights import WeightSpec, WeightStore

        torch = self.torch
        source = torch.tensor([[1.12345, -2.6789]], dtype=torch.float64)
        for dtype in ("float16", "bfloat16", "float32"):
            with self.subTest(dtype=dtype):
                store = WeightStore("cpu")
                entry = store.register(WeightSpec("weight", dtype=dtype), source)
                torch.testing.assert_close(entry.backing, source.to(getattr(torch, dtype)), rtol=0, atol=0)
                self.publish_local(store, "weight", source * 2, 1)
                torch.testing.assert_close(entry.gpu_weight, (source * 2).to(getattr(torch, dtype)), rtol=0, atol=0)

    def test_raw_publication_roundtrips_through_source_and_replica(self):
        from tierweave.runtime.weights import Residency

        for dtype in RAW_DTYPES:
            for residency in Residency:
                with self.subTest(dtype=dtype, residency=residency):
                    initial, updated = self.raw(dtype), self.raw(dtype, reverse=True)
                    source = self.make_store({"payload": initial}, residency=residency)
                    replica = self.make_store({"payload": initial}, residency=residency, rank=1)
                    for invalid in (updated.float(), updated[:, :-1]):
                        with self.assertRaises(ValueError):
                            source.prepare_publication("payload", invalid, 1)
                        self.assertIsNone(source.entries["payload"].pending_version)
                        self.assert_bytes_equal(source.entries["payload"].backing, initial)
                    source.prepare_publication("payload", updated, 1)
                    staged_source = source.publication_stage("payload", 1)
                    staged_replica = replica.publication_stage("payload", 1)
                    source_tensor = source.load_publication(staged_source, self.context())
                    replica_tensor = replica.load_publication(staged_replica, self.context())
                    replica_tensor.copy_(source_tensor)
                    staged_source.release()
                    staged_replica.release()
                    for store, tensor in ((source, source_tensor), (replica, replica_tensor)):
                        publication = store.copy_publication_to_cpu("payload", 1, tensor, self.context())
                        self.assertEqual(publication.host.nbytes, 256)
                        store.commit_publication(publication)
                        store.require_version(1)
                        self.assert_bytes_equal(store.entries["payload"].backing, updated)
                        staging = store.stage_weights(("payload",), 1)
                        lease = store.load_weights(staging, self.context())
                        self.assert_bytes_equal(lease.tensors["payload"], updated)
                        staging.release()
                        store.release_weights(lease)
                        self.assertEqual(store.pool.used_bytes, 0)
                        store.require_drained()

    def test_payload_and_scales_require_a_complete_same_version_read(self):
        torch = self.torch
        values = {"payload": self.raw("uint8"), "block_scale": self.raw("float8_e4m3fn"),
                  "global_scale": torch.tensor(0.125, dtype=torch.float32)}
        store = self.make_store(values)
        keys = tuple(values)
        lease = store.acquire_weights(keys, 0)
        for key, expected in values.items():
            self.assert_bytes_equal(lease.tensors[key], expected)
        with self.assertRaisesRegex(RuntimeError, "readers"):
            store.prepare_publication("payload", values["payload"], 1)
        with self.assertRaisesRegex(RuntimeError, "drained"):
            store.restore_many({key: (value, 1) for key, value in values.items()})
        store.release_weights(lease)
        self.publish_local(store, "payload", values["payload"], 1)
        for version in (0, 1):
            with self.assertRaisesRegex(RuntimeError, "version changed"):
                store.acquire_weights(keys, version)
            self.assertTrue(all(entry.active_leases == 0 for entry in store.entries.values()))
        store.restore_many({key: (values[key], 1) for key in keys[1:]})
        lease = store.acquire_weights(keys, 1)
        self.assertEqual(lease.version, 1)
        self.assertEqual(set(lease.tensors), set(keys))
        store.release_weights(lease)

    def test_restore_validates_every_field_before_writing_any_storage(self):
        torch = self.torch
        values = {"payload": self.raw("uint8"), "scale": torch.tensor([0.5, 1.0])}
        store = self.make_store(values)
        for invalid in (torch.ones(3), torch.ones(2, dtype=torch.bfloat16),
                        torch.sparse_coo_tensor(torch.tensor([[0]]), torch.tensor([1.0]), (2,))):
            with self.subTest(dtype=invalid.dtype, layout=invalid.layout), self.assertRaises(ValueError):
                store.restore_many({"payload": (self.raw("uint8", reverse=True), 3), "scale": (invalid, 3)})
            for key, expected in values.items():
                entry = store.entries[key]
                self.assert_bytes_equal(entry.backing, expected)
                self.assert_bytes_equal(entry.gpu_weight, expected)
                self.assertEqual((entry.version, entry.backing_version, entry.gpu_version), (0, 0, 0))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            store.restore_many({"payload": (values["payload"], 3), "scale": (values["scale"], True)})
        updated = {"payload": self.raw("uint8", reverse=True), "scale": values["scale"] * 2}
        store.restore_many({key: (value, 3) for key, value in updated.items()})
        store.require_version(3)
        for key, expected in updated.items():
            self.assert_bytes_equal(store.entries[key].backing, expected)
            self.assert_bytes_equal(store.entries[key].gpu_weight, expected)

    def test_streamed_raw_storage_uses_bounded_typed_cpu_slots(self):
        from tierweave.runtime.memory import PinnedPool
        from tierweave.runtime.weights import Residency

        torch = self.torch
        values = {dtype: self.raw(dtype) for dtype in RAW_DTYPES}
        values["global_scale"] = torch.tensor([0.125, 0.25], dtype=torch.float32)
        values["bias"] = torch.ones(16, dtype=torch.bfloat16)
        capacity = sum(value.numel() * value.element_size() for value in values.values())
        counts = {str(value.dtype).removeprefix("torch."): value.numel() for value in values.values()}
        for retained in (False, True):
            with self.subTest(retained=retained):
                store = self.make_store(values, residency=Residency.STREAMED, budget=capacity)
                group = "retained_weights" if retained else "weights"
                if retained:
                    store.configure_retained_weights(values)
                store.pool.prepare(group, counts, 1)
                store.device_pool = PinnedPool(capacity, pin=False, device="cpu")
                store.device_pool.prepare(group, counts, 1)
                store.slots_configured = True
                for _ in range(2):
                    staged = store.stage_retained_weights(0) if retained else store.stage_weights(values, 0)
                    self.assertEqual(staged.host.nbytes, capacity)
                    self.assertEqual(store.pool.used_bytes, capacity)
                    if retained:
                        store.load_retained_weights(staged, self.context())
                        lease = store.acquire_weights(values, 0)
                    else:
                        lease = store.load_weights(staged, self.context())
                    staged.release()
                    self.assertEqual(store.device_pool.used_bytes, capacity)
                    for key, expected in values.items():
                        self.assert_bytes_equal(lease.tensors[key], expected)
                    store.release_weights(lease)
                    if retained:
                        store.release_retained_weights()
                    self.assertEqual((store.pool.used_bytes, store.device_pool.used_bytes), (0, 0))
                    store.require_drained()
                self.assertEqual(store.device_pool.allocated_bytes, capacity)

    def test_failed_raw_staging_budget_retires_source_readers(self):
        from tierweave.runtime.weights import Residency

        store = self.make_store({"payload": self.raw("float8_e5m2")},
                                residency=Residency.STREAMED, budget=255)
        with self.assertRaises(MemoryError):
            store.stage_weights(("payload",), 0)
        self.assertEqual(store.entries["payload"].active_leases, 0)
        self.assertEqual((store.pool.active_leases, store.pool.used_bytes), (0, 0))
        store.require_drained()


if __name__ == "__main__":
    unittest.main()
