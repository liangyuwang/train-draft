"""Retained-graph storage definitions; not executed in source-only development."""
import importlib.util
import unittest

from tierweave.training.state.layout import BucketLayout
from tierweave.core import ParameterRegion, TaskContext
from tierweave.runtime import Residency
from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore
from tierweave.training.state.buffers import buffer_slot_bytes, buffer_slot_layouts


class RetainedBufferLayoutTests(unittest.TestCase):
    def metadata(self):
        parameters = {
            "retained": (4, "bfloat16", "streamed", ("momentum",)),
            "transient": (6, "float32", "streamed", ("momentum",)),
            "resident": (8, "float32", "resident", ("momentum",)),
        }
        buckets = tuple(BucketLayout(
            key, (key,), "replicas", 0, 0, dtype, residency, numel,
            (ParameterRegion(key, 0, numel, (numel,)),),
        ) for key, (numel, dtype, residency, _) in parameters.items())
        return parameters, buckets

    def test_cache_is_deduplicated_and_separate_from_the_prefetch_window(self):
        parameters, buckets = self.metadata()
        calls = (("retained", "transient"), ("resident", "retained"))
        host, device = buffer_slot_layouts(parameters, buckets, 0, 2, 1, calls,
            retained_keys=("retained", "retained", "resident"))
        self.assertEqual(host["weights"], ({"float32": 6}, 2))
        self.assertEqual(device["weights"], ({"float32": 6}, 2))
        self.assertEqual(host["retained_weights"], ({"bfloat16": 4}, 1))
        self.assertEqual(device["retained_weights"], ({"bfloat16": 4}, 1))
        repeated = buffer_slot_layouts(parameters, buckets, 0, 2, 1, calls * 10,
                                       retained_keys=("retained", "resident"))
        self.assertEqual((host, device), repeated)
        self.assertEqual(buffer_slot_bytes({"cache": host["retained_weights"]}), 8)

    def test_resident_retention_adds_no_copy_or_device_cache_capacity(self):
        parameters, buckets = self.metadata()
        ordinary = buffer_slot_layouts(parameters, buckets, 0, 1, 1)
        retained = buffer_slot_layouts(parameters, buckets, 0, 1, 1,
                                       retained_keys=("resident",))
        self.assertEqual(ordinary, retained)
        with self.assertRaises(ValueError):
            buffer_slot_layouts(parameters, buckets, 0, 1, 1, retained_keys=("missing",))


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch installation")
class RetainedWeightStorageTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.ctx = TaskContext("cpu-test", {}, None)

    def make_store(self):
        store = ParameterStore("cpu", max_pinned_bytes=8192)
        for key, value, residency in (("retained", 2.0, Residency.STREAMED),
                                      ("transient", 5.0, Residency.STREAMED),
                                      ("resident", 7.0, Residency.RESIDENT)):
            store.register(ParameterSpec(key, residency=residency, dtype="float32",
                optimizer=OptimizerConfig(kind="adamw")), self.torch.full((2, 2), value))
        store.configure_slots(1, 1,
            invocation_keys=(("retained", "resident"), ("transient",)),
            retained_keys=("retained", "resident", "retained"))
        return store

    def load_cache(self, store, version=0):
        staging = store.stage_retained_weights(version)
        store.load_retained_weights(staging, self.ctx)
        staging.release()  # CPU fallback transfers complete synchronously.

    def read(self, store, keys, version=0):
        staging = store.stage_weights(keys, version)
        lease = store.load_weights(staging, self.ctx)
        staging.release()
        return lease

    def test_cache_consumers_require_the_matching_completed_load(self):
        store = self.make_store()
        staging = store.stage_weights(("retained",), 0)
        self.assertEqual(staging.host.tensors, {})
        with self.assertRaisesRegex(RuntimeError, "Load retained weights"):
            store.load_weights(staging, self.ctx)
        staging.release()
        self.load_cache(store)
        lease = self.read(store, ("retained",))
        self.torch.testing.assert_close(lease.tensors["retained"], self.torch.full((2, 2), 2.0))
        store.release_weights(lease)
        store.release_retained_weights()
        store.weights.require_drained()

    def test_shared_retained_readers_do_not_hold_the_transient_prefetch_slot(self):
        store = self.make_store()
        self.load_cache(store)
        first = self.read(store, ("retained", "resident"))
        second = self.read(store, ("retained",))
        self.assertIsNone(first.buffers)
        self.assertIsNone(second.buffers)
        self.assertEqual(first.tensors["retained"].data_ptr(), second.tensors["retained"].data_ptr())
        self.assertIs(first.tensors["resident"], store.entries["resident"].gpu_weight)
        pointers = []
        for _ in range(3):
            transient = self.read(store, ("transient",))
            pointers.append(transient.tensors["transient"].data_ptr())
            store.release_weights(transient)
        self.assertEqual(len(set(pointers)), 1)
        self.torch.testing.assert_close(first.tensors["retained"], self.torch.full((2, 2), 2.0))
        with self.assertRaisesRegex(RuntimeError, "active readers"):
            store.release_retained_weights()
        store.release_weights(first)
        store.release_weights(second)
        store.release_retained_weights()
        self.assertEqual(store.pool.active_leases, 0)
        self.assertEqual(store.weights.device_pool.active_leases, 0)

    def test_cache_reuses_storage_only_after_retirement_and_refreshes_after_restore(self):
        store = self.make_store()
        saved = store.state_dict()
        self.load_cache(store)
        first = self.read(store, ("retained",))
        pointer = first.tensors["retained"].data_ptr()
        generation = store.weights._retained_buffers.generation
        store.release_weights(first)
        with self.assertRaisesRegex(RuntimeError, "Retire"):
            store.stage_retained_weights(0)
        with self.assertRaisesRegex(RuntimeError, "drained"):
            store.load_state_dict(saved)
        store.release_retained_weights()
        for values in saved["parameters"].values():
            values["backing"].fill_(11)
            values["master"].fill_(11)
            values["version"] = 1
        store.load_state_dict(saved)
        self.load_cache(store, version=1)
        second = self.read(store, ("retained",), version=1)
        self.assertEqual(second.tensors["retained"].data_ptr(), pointer)
        self.assertEqual(store.weights._retained_buffers.generation, generation + 1)
        self.torch.testing.assert_close(second.tensors["retained"], self.torch.full((2, 2), 11.0))
        store.release_weights(second)
        store.release_retained_weights()
        store.state_dict()

    def test_slot_configuration_snapshots_cache_identity_and_admits_exact_host_capacity(self):
        store = self.make_store()
        calls = (("retained", "resident"), ("transient",))
        required = store.required_staging_bytes(1, 1, invocation_keys=calls,
                                               retained_keys=("retained", "resident"))
        self.assertEqual(store.pool.reserved_bytes, required)
        with self.assertRaisesRegex(ValueError, "different|change"):
            store.configure_slots(1, 1, invocation_keys=calls, retained_keys=("transient",))
        with self.assertRaisesRegex(ValueError, "change"):
            store.weights.configure_retained_weights(("transient",))


if __name__ == "__main__":
    unittest.main()
