"""Resident publication and explicit CPU mirrors share one weight lifecycle."""
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.core import TaskContext
from tierweave.runtime.weights import Residency, WeightSpec, WeightStore


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch installation")
class ResidentPublicationTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.initial = torch.tensor([[1.0, -2.0], [3.0, -4.0]])

    def store(self, *, rank=0, residency=Residency.RESIDENT, dtype="bfloat16"):
        store = WeightStore("cpu", rank=rank, max_pinned_bytes=4096)
        store.register(WeightSpec("weight", dtype=dtype, residency=residency), self.initial)
        return store

    def publish(self, store, value, version):
        ctx = TaskContext("publish", {}, None)
        tensor = store.prepare_resident_publication("weight", version, ctx, value)
        store.commit_resident_publication("weight", version, tensor)
        return ctx

    def test_replicas_publish_twice_without_host_refresh_or_storage_replacement(self):
        torch = self.torch
        stores = (self.store(), self.store(rank=1))
        targets = [store.entries["weight"].gpu_weight for store in stores]
        for version in (1, 2):
            value = self.initial + version * 0.12345
            contexts = [TaskContext("publish", {}, None) for _ in stores]
            payloads = []
            for index, store in enumerate(stores):
                with patch.object(store.pool, "allocate", side_effect=AssertionError("Host staging")):
                    payload = store.prepare_resident_publication(
                        "weight", version, contexts[index], value if index == 0 else None)
                self.assertIs(payload, targets[index])
                self.assertIs(contexts[index].retained[0], payload)
                if index == 0:
                    self.assertIs(contexts[index].retained[1], value)
                self.assertEqual(store.entries["weight"].version, version - 1)
                with self.assertRaises(RuntimeError):
                    store.acquire_weights(("weight",), version - 1)
                payloads.append(payload)
            payloads[1].copy_(payloads[0])  # Completed CPU transport.
            for store, payload in zip(stores, payloads):
                store.commit_resident_publication("weight", version, payload)
                store.require_version(version)
                entry = store.entries["weight"]
                self.assertEqual(entry.backing_version, 0)
                torch.testing.assert_close(entry.backing, self.initial.to(torch.bfloat16))
                lease = store.acquire_weights(("weight",), version)
                torch.testing.assert_close(lease.tensors["weight"], value.to(torch.bfloat16))
                store.release_weights(lease)
                staged = store.stage_weights(("weight",), version)
                lease = store.load_weights(staged, contexts[0])
                self.assertIs(lease.tensors["weight"], payload)
                staged.release()
                store.release_weights(lease)
        for store in stores:
            store.materialize_backing()
            self.assertEqual(store.entries["weight"].backing_version, 2)
            torch.testing.assert_close(store.entries["weight"].backing, value.to(torch.bfloat16))
            with patch.object(torch.Tensor, "copy_", side_effect=AssertionError("Repeated host refresh")):
                store.materialize_backing()

    def test_readers_pending_versions_and_target_identity_guard_publication(self):
        store = self.store()
        ctx = TaskContext("publish", {}, None)
        entry = store.entries["weight"]
        lease = store.acquire_weights(("weight",), 0)
        with self.assertRaisesRegex(RuntimeError, "readers"):
            store.prepare_resident_publication("weight", 1, ctx, self.initial + 1)
        store.release_weights(lease)
        with self.assertRaises(ValueError):
            store.prepare_resident_publication("weight", True, ctx, self.initial)
        tensor = store.prepare_resident_publication("weight", 1, ctx, self.initial + 1)
        for action in (lambda: store.require_version(0), lambda: store.materialize_backing(),
                       lambda: store.prepare_resident_publication("weight", 1, ctx, self.initial)):
            with self.assertRaises(RuntimeError):
                action()
        with self.assertRaises(ValueError):
            store.commit_resident_publication("weight", 1, tensor.view_as(tensor))
        with self.assertRaises(RuntimeError):
            store.commit_resident_publication("weight", 2, tensor)
        with self.assertRaises(ValueError):
            store.commit_resident_publication("weight", True, tensor)
        entry.backing_version = 2
        with self.assertRaises(RuntimeError):
            store.commit_resident_publication("weight", 1, tensor)
        entry.backing_version = 0
        self.assertEqual((entry.version, entry.backing_version, entry.gpu_version), (0, 0, 0))
        store.commit_resident_publication("weight", 1, tensor)
        with self.assertRaises(RuntimeError):
            store.commit_resident_publication("weight", 1, tensor)

    def test_invalid_sources_do_not_reserve_but_failed_copy_keeps_readers_blocked(self):
        torch = self.torch
        store = self.store()
        ctx = TaskContext("publish", {}, None)
        for value in (torch.ones(3), torch.ones(2, 2, dtype=torch.int32), torch.ones(2, 2, device="meta")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                store.prepare_resident_publication("weight", 1, ctx, value)
            self.assertIsNone(store.entries["weight"].pending_version)
        with self.assertRaises(RuntimeError):
            self.store(rank=1).prepare_resident_publication("weight", 1, ctx, self.initial)
        with self.assertRaises(ValueError):
            self.store(residency=Residency.STREAMED).prepare_resident_publication("weight", 1, ctx, self.initial)
        with patch.object(torch.Tensor, "copy_", side_effect=ArithmeticError("device copy failed")):
            with self.assertRaisesRegex(ArithmeticError, "device copy failed"):
                store.prepare_resident_publication("weight", 1, ctx, self.initial)
        self.assertEqual(store.entries["weight"].pending_version, 1)
        self.assertIs(ctx.retained[-1], self.initial)
        with self.assertRaises(RuntimeError):
            store.commit_resident_publication("weight", 1, store.entries["weight"].gpu_weight)
        with self.assertRaises(RuntimeError):
            store.acquire_weights(("weight",), 0)
        with self.assertRaises(RuntimeError):
            store.materialize_backing()

    def test_changed_target_geometry_is_rejected_before_reservation_or_commit(self):
        torch = self.torch
        for invalid in (torch.ones(4, dtype=torch.bfloat16), torch.ones(2, 2, dtype=torch.float32),
                        torch.ones(2, 2, dtype=torch.bfloat16, device="meta")):
            for prepared in (False, True):
                with self.subTest(shape=invalid.shape, dtype=invalid.dtype, device=invalid.device,
                                  prepared=prepared):
                    store = self.store()
                    entry = store.entries["weight"]
                    ctx = TaskContext("publish", {}, None)
                    if prepared:
                        store.prepare_resident_publication("weight", 1, ctx, self.initial + 1)
                    entry.gpu_weight = invalid
                    with self.assertRaises(ValueError):
                        if prepared:
                            store.commit_resident_publication("weight", 1, invalid)
                        else:
                            store.prepare_resident_publication("weight", 1, ctx, self.initial + 1)
                    self.assertEqual((entry.version, entry.backing_version, entry.gpu_version), (0, 0, 0))
                    self.assertEqual(entry.pending_version, 1 if prepared else None)

    def test_invalid_host_versions_fail_every_boundary_while_valid_stale_mirrors_remain_readable(self):
        for invalid in (-1, 2):
            with self.subTest(backing_version=invalid):
                store = self.store()
                self.publish(store, self.initial + 1, 1)
                entry = store.entries["weight"]
                ctx = TaskContext("publish", {}, None)
                staging = store.stage_weights(("weight",), 1)
                entry.backing_version = invalid
                for action in (lambda: store.require_version(1),
                               lambda: store.acquire_weights(("weight",), 1),
                               lambda: store.stage_weights(("weight",), 1),
                               lambda: store.load_weights(staging, ctx)):
                    with self.assertRaises(RuntimeError):
                        action()
                    self.assertEqual(entry.active_leases, 0)
                staging.release()
                for action in (lambda: store.materialize_backing(),
                               lambda: store.prepare_resident_publication("weight", 2, ctx, self.initial + 2),
                               lambda: store.prepare_publication("weight", self.initial + 2, 2)):
                    with self.assertRaises(RuntimeError):
                        action()
                    self.assertIsNone(entry.pending_version)
                entry.backing_version = 0
                payload = store.prepare_resident_publication("weight", 2, ctx, self.initial + 2)
                entry.backing_version = invalid
                with self.assertRaises(RuntimeError):
                    store.commit_resident_publication("weight", 2, payload)
                self.assertEqual((entry.version, entry.gpu_version, entry.pending_version), (1, 1, 2))
                entry.backing_version = 0
                store.commit_resident_publication("weight", 2, payload)
                store.require_version(2)
                lease = store.acquire_weights(("weight",), 2)
                store.release_weights(lease)
                self.assertEqual(entry.backing_version, 0)
                store.materialize_backing()
                self.assertEqual(entry.backing_version, 2)

    def test_materialization_validates_all_sources_and_copies_only_requested_stale_mirrors(self):
        torch = self.torch
        store = self.store()
        store.register(WeightSpec("streamed", residency=Residency.STREAMED, dtype="float32"), self.initial)
        self.publish(store, self.initial + 1, 1)
        store.entries["streamed"].backing_version = 1
        with self.assertRaises(RuntimeError):
            store.materialize_backing()
        self.assertEqual(store.entries["weight"].backing_version, 0)
        with patch.object(torch.Tensor, "copy_", side_effect=ArithmeticError("host copy failed")):
            with self.assertRaisesRegex(ArithmeticError, "host copy failed"):
                store.materialize_backing(("weight",))
        self.assertEqual(store.entries["weight"].backing_version, 0)
        store.materialize_backing(("weight",))
        torch.testing.assert_close(store.entries["weight"].backing, (self.initial + 1).to(torch.bfloat16))
        store.entries["streamed"].backing_version = 0
        lease = store.acquire_weights(("weight",), 1)
        with self.assertRaisesRegex(RuntimeError, "drained"):
            store.materialize_backing(("weight",))
        store.release_weights(lease)
        with self.assertRaises(ValueError):
            store.materialize_backing("weight")

    def test_stale_host_mirror_does_not_prevent_later_explicit_cpu_publication_or_restore(self):
        torch = self.torch
        store = self.store()
        self.publish(store, self.initial + 1, 1)
        value = self.initial + 2
        store.prepare_publication("weight", value, 2)
        staged = store.publication_stage("weight", 2)
        payload = store.load_publication(staged, TaskContext("publish", {}, None))
        staged.release()
        store.commit_local_publication("weight", 2, payload)
        store.require_version(2)
        torch.testing.assert_close(store.entries["weight"].backing, value.to(torch.bfloat16))
        self.publish(store, value + 1, 3)
        store.restore("weight", self.initial.to(torch.bfloat16), 0)
        store.require_version(0)
        self.assertEqual(store.entries["weight"].backing_version, 0)

    def test_direct_raw_publication_preserves_encoding_and_rejects_implicit_conversion(self):
        torch = self.torch
        store = WeightStore("cpu")
        source = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn)
        entry = store.register(WeightSpec("weight", dtype="float8_e4m3fn"), source)
        replacement = source.view(torch.uint8).flip(0).view(torch.float8_e4m3fn)
        with self.assertRaisesRegex(ValueError, "registered dtype"):
            self.publish(store, torch.ones(256), 1)
        self.publish(store, replacement, 1)
        self.assertTrue(torch.equal(entry.gpu_weight.view(torch.uint8), replacement.view(torch.uint8)))
        self.assertTrue(torch.equal(entry.backing.view(torch.uint8), source.view(torch.uint8)))
        store.materialize_backing()
        self.assertTrue(torch.equal(entry.backing.view(torch.uint8), replacement.view(torch.uint8)))


if __name__ == "__main__":
    unittest.main()
