"""Weight/runtime and training composition checks for an existing torch install.

These tests exercise storage/version contracts, not distributed execution. CPU
copies finish synchronously; a CUDA caller must use the graph's event gates.
"""
from copy import copy
from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed; no dependencies are downloaded")
class WeightStoreTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.core import TaskContext
        from tierweave.runtime import Residency, WeightSpec, WeightStore

        self.torch = torch
        self.Residency = Residency
        self.WeightSpec = WeightSpec
        self.WeightStore = WeightStore
        self.ctx = TaskContext("test", {}, None)

    def make_store(self, *, rank=0, residency=None):
        store = self.WeightStore("cpu", rank=rank, max_pinned_bytes=4096)
        store.register(self.WeightSpec("weight", residency=residency or self.Residency.STREAMED,
                                       dtype="bfloat16"), self.torch.ones(2, 2))
        return store

    def test_registration_allocates_compute_weights_without_training_state(self):
        for residency in self.Residency:
            with self.subTest(residency=residency):
                store = self.make_store(residency=residency)
                entry = store.entries["weight"]
                self.assertEqual(entry.backing.dtype, self.torch.bfloat16)
                for field in ("gradient", "master", "optimizer_state", "optimizer_step", "master_version"):
                    self.assertFalse(hasattr(entry, field), field)
                self.assertFalse(hasattr(entry.spec, "optimizer"))
                self.assertEqual(store.pool.used_bytes, 0)
                if residency == self.Residency.RESIDENT:
                    self.assertEqual(entry.gpu_weight.dtype, self.torch.bfloat16)
                    self.assertNotEqual(entry.gpu_weight.data_ptr(), entry.backing.data_ptr())
                else:
                    self.assertIsNone(entry.gpu_weight)

    def test_only_the_issuing_store_can_retire_the_original_reader(self):
        for residency in self.Residency:
            with self.subTest(residency=residency):
                first, second = (self.make_store(residency=residency) for _ in range(2))

                def acquire(store):
                    if residency is self.Residency.RESIDENT:
                        return store.acquire_weights(("weight",), 0)
                    staged = store.stage_weights(("weight",), 0)
                    try:
                        return store.load_weights(staged, self.ctx)
                    finally:
                        staged.release()

                left, right = acquire(first), acquire(second)
                for store, invalid in ((second, left), (first, copy(left)), (first, replace(left))):
                    with self.assertRaisesRegex(RuntimeError, "owner"):
                        store.release_weights(invalid)
                    for actual, reader in ((first, left), (second, right)):
                        self.assertFalse(reader.released)
                        self.assertIn("weight", reader.tensors)
                        self.assertEqual(actual.entries["weight"].active_leases, 1)
                        with self.assertRaisesRegex(RuntimeError, "drained"):
                            actual.require_drained()
                first.release_weights(left)
                first.release_weights(left)
                first.require_drained()
                second.release_weights(right)
                second.require_drained()

    def test_publication_cannot_write_or_commit_another_stores_snapshot(self):
        first, second = (self.make_store(residency=self.Residency.RESIDENT) for _ in range(2))
        for store, value in ((first, 2.), (second, 3.)):
            store.prepare_publication("weight", self.torch.full((2, 2), value), 1)
        staging = first.publication_stage("weight", 1)
        entry = second.entries["weight"]
        with self.assertRaisesRegex(RuntimeError, "owner"):
            copy(staging).release()
        with self.assertRaisesRegex(RuntimeError, "owner"):
            second.load_publication(staging, self.ctx)
        self.assertEqual(entry.gpu_weight.sum().item(), 4.)
        tensor = first.load_publication(staging, self.ctx)
        staging.release()
        publication = first.copy_publication_to_cpu("weight", 1, tensor, self.ctx)
        with self.assertRaisesRegex(RuntimeError, "owner"):
            second.commit_publication(publication)
        self.assertFalse(publication.consumed)
        self.assertFalse(publication.host.released)
        self.assertEqual((entry.version, entry.pending_version), (0, 1))
        self.assertEqual(entry.backing.sum().item(), 12.)
        first.commit_publication(publication)
        staged = second.publication_stage("weight", 1)
        second.commit_local_publication("weight", 1, second.load_publication(staged, self.ctx))
        staged.release()
        for store in (first, second):
            store.require_version(1)
            store.require_drained()

    def test_resident_storage_alone_cannot_prove_a_new_publication_load(self):
        store = self.make_store(residency=self.Residency.RESIDENT)
        entry = store.entries["weight"]
        for version in (1, 2):
            store.prepare_publication("weight", self.torch.full((2, 2), version + 1.), version)
            previous = entry.gpu_weight
            with self.assertRaisesRegex(RuntimeError, "transfer path"):
                store.commit_local_publication("weight", version, previous)
            with self.assertRaisesRegex(RuntimeError, "transfer path"):
                store.copy_publication_to_cpu("weight", version, previous, self.ctx)
            staged = store.publication_stage("weight", version)
            self.addCleanup(staged.release)
            with patch.object(self.torch.Tensor, "copy_", side_effect=ArithmeticError("copy failed")):
                with self.assertRaisesRegex(ArithmeticError, "copy failed"):
                    store.load_publication(staged, self.ctx)
            with self.assertRaisesRegex(ValueError, "payload"):
                store.copy_publication_to_cpu("weight", version, previous, self.ctx)
            with self.assertRaisesRegex(ValueError, "payload"):
                store.commit_local_publication("weight", version, previous)
            self.assertEqual((entry.version, entry.pending_version), (version - 1, version))
            loaded = store.load_publication(staged, self.ctx)
            self.assertIs(loaded, previous)
            with self.assertRaisesRegex(RuntimeError, "already"):
                store.load_publication(staged, self.ctx)
            staged.release()
            store.commit_local_publication("weight", version, loaded)
            self.torch.testing.assert_close(entry.gpu_weight, entry.backing)
            store.require_drained()

    def test_streamed_publication_accepts_only_its_own_pending_payload(self):
        first, second = (self.make_store(rank=1) for _ in range(2))
        left, right = (store.publication_stage("weight", 1) for store in (first, second))
        payload = first.load_publication(left, self.ctx).fill_(2.)
        left.release()
        for loaded in (False, True):
            if loaded:
                local = second.load_publication(right, self.ctx).fill_(3.)
                right.release()
            with self.assertRaisesRegex(ValueError, "payload"):
                second.copy_publication_to_cpu("weight", 1, payload, self.ctx)
            self.assertEqual(second.pool.used_bytes, 0)
            self.assertEqual(second.entries["weight"].version, 0)
        for store, tensor, value in ((first, payload, 2.), (second, local, 3.)):
            publication = store.copy_publication_to_cpu("weight", 1, tensor, self.ctx)
            store.commit_publication(publication)
            self.assertEqual(store.entries["weight"].backing.sum().item(), value * 4)
            store.require_drained()
        # A replica using an external receive buffer without staging remains supported.
        second.commit_publication(second.copy_publication_to_cpu("weight", 2, local.clone(), self.ctx))
        second.require_version(2)

    def test_restore_retires_a_streamed_payload_before_reusing_the_version(self):
        store = self.make_store(rank=1)
        original = store.entries["weight"].backing.clone()
        staged = store.publication_stage("weight", 1)
        old = store.load_publication(staged, self.ctx)
        staged.release()
        store.restore("weight", original, 0)
        staged = store.publication_stage("weight", 1)
        current = store.load_publication(staged, self.ctx).fill_(3.)
        staged.release()
        with self.assertRaisesRegex(ValueError, "payload"):
            store.copy_publication_to_cpu("weight", 1, old, self.ctx)
        store.commit_publication(store.copy_publication_to_cpu("weight", 1, current, self.ctx))
        store.require_version(1)
        store.require_drained()

    def test_publication_blocks_old_reads_on_source_and_replica_then_reopens_next_version(self):
        torch = self.torch
        for residency in self.Residency:
            with self.subTest(residency=residency):
                source = self.make_store(residency=residency)
                replica = self.make_store(rank=1, residency=residency)
                # The short CPU-copy reader has retired. A publication that
                # starts before H2D load must invalidate these snapshots too.
                old_source = source.stage_weights(["weight"], 0)
                old_replica = replica.stage_weights(["weight"], 0)
                source.prepare_publication("weight", torch.full((2, 2), 3.0), 1)
                source_publication = source.publication_stage("weight", 1)
                replica_publication = replica.publication_stage("weight", 1)
                for store, old in ((source, old_source), (replica, old_replica)):
                    with self.assertRaises(RuntimeError):
                        store.stage_weights(["weight"], 0)
                    with self.assertRaises(RuntimeError):
                        store.load_weights(old, self.ctx)
                    with self.assertRaises(RuntimeError):
                        store.require_version(0)
                    old.release()

                payload = source.load_publication(source_publication, self.ctx)
                received = replica.load_publication(replica_publication, self.ctx)
                received.copy_(payload)  # The CPU test substitutes a completed broadcast.
                source_publication.release()
                replica_publication.release()
                for store, tensor in ((source, payload), (replica, received)):
                    host = store.copy_publication_to_cpu("weight", 1, tensor, self.ctx)
                    self.assertEqual(store.commit_publication(host), 1)
                    with self.assertRaises(RuntimeError):
                        store.commit_publication(host)
                    store.require_version(1)
                    entry = store.entries["weight"]
                    self.assertIsNone(entry.pending_version)
                    self.assertEqual(entry.backing_version, 1)
                    staged = store.stage_weights(["weight"], 1)
                    lease = store.load_weights(staged, self.ctx)
                    torch.testing.assert_close(lease.tensors["weight"], torch.full((2, 2), 3.0, dtype=torch.bfloat16))
                    staged.release()
                    store.release_weights(lease)
                    store.release_weights(lease)  # Retirement is idempotent.
                    self.assertEqual(entry.active_leases, 0)
                    self.assertEqual(store.pool.used_bytes, 0)

    def test_source_preparation_waits_for_reader_retirement(self):
        store = self.make_store()
        staged = store.stage_weights(["weight"], 0)
        lease = store.load_weights(staged, self.ctx)
        staged.release()
        with self.assertRaises(RuntimeError):
            store.prepare_publication("weight", self.torch.full((2, 2), 2.0), 1)
        self.assertEqual(store.entries["weight"].active_leases, 1)
        self.assertIsNone(store.entries["weight"].pending_version)
        self.torch.testing.assert_close(lease.tensors["weight"], self.torch.ones(2, 2, dtype=self.torch.bfloat16))
        store.release_weights(lease)
        store.prepare_publication("weight", self.torch.full((2, 2), 2.0), 1)
        self.assertEqual(store.pool.used_bytes, 0)

    def test_local_publication_commits_prepared_backing_without_a_d2h_copy(self):
        torch = self.torch
        for residency in self.Residency:
            with self.subTest(residency=residency):
                store = self.make_store(residency=residency)
                entry = store.entries["weight"]
                for version in (1, 2):
                    value = torch.full((2, 2), version + 1.0)
                    store.prepare_publication("weight", value, version)
                    tensor = None
                    if residency == self.Residency.RESIDENT:
                        staged = store.publication_stage("weight", version)
                        tensor = store.load_publication(staged, self.ctx)
                        staged.release()
                    with self.assertRaises(RuntimeError):
                        store.require_version(version)
                    self.assertEqual(store.commit_local_publication("weight", version, tensor), version)
                    store.require_version(version)
                    torch.testing.assert_close(entry.backing, value.to(torch.bfloat16))
                    self.assertEqual(entry.backing_version, version)
                    self.assertEqual(store.pool.used_bytes, 0)
                    self.assertIsNone(entry.pending_version)
                    if tensor is not None:
                        self.assertIs(entry.gpu_weight, tensor)
                        self.assertEqual(entry.gpu_version, version)
                    else:
                        self.assertIsNone(entry.gpu_weight)
                        self.assertEqual(store.pool.peak_bytes, 0)
                    with self.assertRaises(RuntimeError):
                        store.commit_local_publication("weight", version, tensor)

    def test_local_publication_rejects_missing_preparation_or_resident_device_value(self):
        store = self.make_store(residency=self.Residency.RESIDENT)
        with self.assertRaises(RuntimeError):
            store.commit_local_publication("weight", 1)
        original = store.entries["weight"].gpu_weight
        store.prepare_publication("weight", self.torch.full((2, 2), 2.0), 1)
        for invalid in (None, self.torch.ones(3, 3, dtype=self.torch.bfloat16),
                        self.torch.ones(2, 2, dtype=self.torch.float32)):
            with self.assertRaises(ValueError):
                store.commit_local_publication("weight", 1, invalid)
            self.assertEqual(store.entries["weight"].version, 0)
            self.assertIs(store.entries["weight"].gpu_weight, original)
        replica = self.make_store(rank=1)
        with self.assertRaises(RuntimeError):
            replica.commit_local_publication("weight", 1)

    def test_restore_requires_drained_transfers_and_resets_pending_version(self):
        store = self.make_store()
        initial = store.entries["weight"].backing.clone()
        staged = store.stage_weights(["weight"], 0)
        with self.assertRaises(RuntimeError):
            store.restore("weight", initial, 0)
        staged.release()
        store.prepare_publication("weight", self.torch.full((2, 2), 2.0), 1)
        store.restore("weight", initial, 0)
        store.require_version(0)
        self.torch.testing.assert_close(store.entries["weight"].backing, initial)
        self.assertIsNone(store.entries["weight"].pending_version)

    def test_batched_restore_validates_later_weights_before_changing_earlier_weights(self):
        torch = self.torch
        store = self.make_store(residency=self.Residency.RESIDENT)
        store.register(self.WeightSpec("other", dtype="bfloat16"), torch.full((2, 2), 2.0))
        original = {key: entry.backing.clone() for key, entry in store.entries.items()}
        with self.assertRaises(ValueError):
            store.restore_many({
                "weight": (torch.full((2, 2), 5.0, dtype=torch.bfloat16), 1),
                "other": (torch.ones(3, 3, dtype=torch.bfloat16), 1),
            })
        for key, expected in original.items():
            entry = store.entries[key]
            torch.testing.assert_close(entry.backing, expected)
            torch.testing.assert_close(entry.gpu_weight, expected)
            self.assertEqual(entry.version, 0)
            self.assertEqual(entry.backing_version, 0)
            self.assertEqual(entry.gpu_version, 0)
        store.restore_many({key: (value + 1, 1) for key, value in original.items()})
        store.require_version(1)
        for key, expected in original.items():
            torch.testing.assert_close(store.entries[key].backing, expected + 1)
            torch.testing.assert_close(store.entries[key].gpu_weight, expected + 1)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed; no dependencies are downloaded")
class TrainingStorageCompositionTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.core import TaskContext
        from tierweave.runtime import Residency
        from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore

        self.torch = torch
        self.Residency = Residency
        self.OptimizerConfig = OptimizerConfig
        self.ParameterSpec = ParameterSpec
        self.ParameterStore = ParameterStore
        self.ctx = TaskContext("test", {}, None)

    def make_store(self, *, rank=0, residency=None):
        store = self.ParameterStore("cpu", rank=rank, max_pinned_bytes=4096)
        store.register(self.ParameterSpec(
            "weight", residency=residency or self.Residency.STREAMED,
            optimizer=self.OptimizerConfig(kind="adamw", lr=0.01), dtype="bfloat16",
        ), self.torch.tensor([[1.125, -2.25], [3.5, -4.75]]))
        return store

    def tentative_update(self, store):
        store.gradient("weight").fill_(0.25)
        staged = store.stage_optimizer("weight")
        loaded = store.load_optimizer(staged, self.ctx)
        staged.release()
        computed = store.compute_update("weight", loaded, self.ctx)
        loaded.release()
        host = store.copy_update_to_cpu(computed, self.ctx)
        computed.release()
        return host

    def test_bucket_staging_and_host_copy_stay_with_the_replica_that_created_them(self):
        for pooled in (True, False):
            with self.subTest(pooled=pooled):
                self.check_bucket_publication_ownership(pooled)

    def test_publication_staging_reserves_one_path_until_commit(self):
        for pooled in (False, True):
            for bucket in (False, True):
                with self.subTest(pooled=pooled, bucket=bucket):
                    store = self.make_store(rank=1)
                    self.addCleanup(store.close)
                    if pooled:
                        store.configure_slots(1, 1, invocation_keys=(("weight",),))
                    stage = store.publication_stage_bucket if bucket else store.publication_stage
                    load = store.load_publication_bucket if bucket else store.load_publication
                    copy = store.copy_bucket_publication_to_cpu if bucket else store.copy_publication_to_cpu
                    commit = store.commit_bucket_publication if bucket else store.commit_publication
                    staged = stage("weight", 1)
                    self.addCleanup(staged.release)
                    entry = store.entries["weight"]
                    before = entry.backing.clone()
                    for duplicate in (store.publication_stage_bucket, store.publication_stage):
                        with self.assertRaises(RuntimeError):
                            duplicate("weight", 1)
                    wrong_copy = store.copy_publication_to_cpu if bucket else store.copy_bucket_publication_to_cpu
                    invalid = before if bucket else before.flatten()
                    for loaded in (False, True):
                        if loaded:
                            payload = load(staged, self.ctx).fill_(3.)
                            staged.release()
                        with self.assertRaisesRegex(RuntimeError, "transfer path"):
                            wrong_copy("weight", 1, invalid, self.ctx)
                        with self.assertRaises(RuntimeError):
                            store.commit_cpu_publication("weight", 1)
                        self.torch.testing.assert_close(entry.backing, before)
                        self.assertEqual((entry.version, entry.weight.backing_version), (0, 0))
                    commit(copy("weight", 1, payload, self.ctx))
                    self.assertEqual(entry.backing.sum().item(), 12.)
                    store.weights.require_drained()

    def test_owner_cannot_retire_a_staged_publication_through_another_path(self):
        store = self.make_store()
        self.addCleanup(store.close)
        store.prepare_unchanged_bucket_publication("weight", 1)
        staged = store.publication_stage_bucket("weight", 1)
        self.addCleanup(staged.release)
        with self.assertRaises(RuntimeError):
            store.commit_local_publication("weight", 1)
        payload = store.load_publication_bucket(staged, self.ctx)
        staged.release()
        with self.assertRaisesRegex(ValueError, "payload"):
            store.commit_owner_bucket_publication("weight", 1)
        store.commit_owner_bucket_publication("weight", 1, payload)
        store.prepare_unchanged_bucket_publication("weight", 2)
        store.publication_stage("weight", 2).release()
        with self.assertRaises(RuntimeError):
            store.commit_local_bucket_publication("weight", 2)
        store.commit_local_publication("weight", 2)
        store.prepare_unchanged_bucket_publication("weight", 3)
        store.commit_local_bucket_publication("weight", 3)
        store.weights.require_drained()

    def check_bucket_publication_ownership(self, pooled):
        first, second = (self.make_store(rank=1) for _ in range(2))
        for store in (first, second):
            self.addCleanup(store.close)
            if pooled:
                store.configure_slots(1, 1, invocation_keys=(("weight",),))
        left, right = (store.publication_stage_bucket("weight", 1) for store in (first, second))
        with self.assertRaisesRegex(RuntimeError, "owner"):
            second.load_publication_bucket(left, self.ctx)
        if pooled:
            self.assertEqual(second.weights.device_pool.active_leases, 0)
        packets = []
        for store, staged, value in ((first, left, 2.), (second, right, 3.)):
            if packets:
                with self.assertRaisesRegex(ValueError, "payload"):
                    store.copy_bucket_publication_to_cpu("weight", 1, packets[0].tensor, self.ctx)
            payload = store.load_publication_bucket(staged, self.ctx)
            staged.release()
            payload.fill_(value)
            if packets:
                with self.assertRaisesRegex(ValueError, "payload"):
                    store.copy_bucket_publication_to_cpu("weight", 1, packets[0].tensor, self.ctx)
            packets.append(store.copy_bucket_publication_to_cpu("weight", 1, payload, self.ctx))
        before = second.entries["weight"].backing.clone()
        with self.assertRaisesRegex(RuntimeError, "owner"):
            second.commit_bucket_publication(packets[0])
        self.torch.testing.assert_close(second.entries["weight"].backing, before)
        self.assertEqual(second.entries["weight"].version, 0)
        for store, packet, value in zip((first, second), packets, (2., 3.)):
            if pooled:
                self.assertEqual(store.weights.device_pool.active_leases, 1)
            self.assertFalse(packet.host.released)
            store.commit_bucket_publication(packet)
            self.assertEqual(store.entries["weight"].backing.sum().item(), value * 4)
            store.weights.require_drained()

    def test_resident_buckets_require_a_fresh_load_on_owner_and_replica(self):
        owner, replica = (self.make_store(rank=rank, residency=self.Residency.RESIDENT) for rank in (0, 1))
        for store in (owner, replica):
            self.addCleanup(store.close)
        for version in (1, 2):
            owner.apply_update(self.tentative_update(owner))
            source, target = (store.publication_stage_bucket("weight", version) for store in (owner, replica))
            self.addCleanup(source.release)
            self.addCleanup(target.release)
            if version == 2:
                with self.assertRaisesRegex(ValueError, "payload"):
                    owner.commit_owner_bucket_publication("weight", version, payload)
                with self.assertRaisesRegex(ValueError, "payload"):
                    replica.copy_bucket_publication_to_cpu("weight", version, received, self.ctx)
            payload = owner.load_publication_bucket(source, self.ctx)
            received = replica.load_publication_bucket(target, self.ctx)
            received.copy_(payload)
            source.release()
            target.release()
            owner.commit_owner_bucket_publication("weight", version, payload)
            replica.commit_bucket_publication(replica.copy_bucket_publication_to_cpu(
                "weight", version, received, self.ctx))
            for store in (owner, replica):
                self.torch.testing.assert_close(store.entries["weight"].gpu_weight, owner.entries["weight"].backing)
                store.weights.require_drained()

    def test_cpu_publication_checks_staging_before_overwriting_resident_weights(self):
        first, second = (self.make_store(residency=self.Residency.RESIDENT) for _ in range(2))
        for store, value in ((first, 5.), (second, 6.)):
            self.addCleanup(store.close)
            entry = store.entries["weight"]
            entry.master.fill_(value)
            entry.master_version = 1
            store.prepare_cpu_publication("weight", 1)
        staged = first.stage_cpu_publication("weight", 1)
        other = second.stage_cpu_publication("weight", 1)
        original = second.entries["weight"].gpu_weight.clone()
        with self.assertRaisesRegex(ValueError, "payload"):
            second.commit_cpu_publication("weight", 1)
        with self.assertRaisesRegex(RuntimeError, "owner"):
            second.load_cpu_publication(staged, self.ctx)
        self.torch.testing.assert_close(second.entries["weight"].gpu_weight, original)
        first.load_cpu_publication(staged, self.ctx)
        second.load_cpu_publication(other, self.ctx)
        staged.release()
        other.release()
        with self.assertRaisesRegex(RuntimeError, "released"):
            first.load_cpu_publication(staged, self.ctx)
        first.commit_cpu_publication("weight", 1)
        second.commit_cpu_publication("weight", 1)

    def test_stale_cpu_staging_cannot_overwrite_a_newer_resident_reader(self):
        store = self.make_store(residency=self.Residency.RESIDENT)
        self.addCleanup(store.close)
        entry = store.entries["weight"]
        for version in (1, 2):
            entry.master.fill_(version)
            entry.master_version = version
            store.prepare_cpu_publication("weight", version)
            staged = store.stage_cpu_publication("weight", version)
            self.addCleanup(staged.release)
            store.load_cpu_publication(staged, self.ctx)
            store.commit_cpu_publication("weight", version)
            if version == 1:
                stale = staged
        reader = store.acquire_weights(("weight",), 2)
        self.addCleanup(store.release_weights, reader)
        with self.assertRaisesRegex(RuntimeError, "readers|version"):
            store.load_cpu_publication(stale, self.ctx)
        self.assertEqual(reader.tensors["weight"].sum().item(), 8.)
        self.assertEqual((entry.version, entry.active_leases), (2, 1))

    def publish(self, store):
        staged = store.publication_stage("weight", 1)
        tensor = store.load_publication(staged, self.ctx)
        staged.release()
        host = store.copy_publication_to_cpu("weight", 1, tensor, self.ctx)
        store.commit_publication(host)

    def test_local_commit_keeps_master_optimizer_and_backing_versions_aligned(self):
        for residency in self.Residency:
            with self.subTest(residency=residency):
                store = self.make_store(residency=residency)
                for version in (1, 2):
                    with self.assertRaises(RuntimeError):
                        store.commit_local_publication("weight", version)
                    host = self.tentative_update(store)
                    store.apply_update(host)
                    tensor = None
                    if residency == self.Residency.RESIDENT:
                        staged = store.publication_stage("weight", version)
                        tensor = store.load_publication(staged, self.ctx)
                        staged.release()
                    store.commit_local_publication("weight", version, tensor)
                    entry = store.entries["weight"]
                    self.assertEqual((entry.version, entry.master_version, entry.optimizer_step),
                                     (version, version, version))
                    self.torch.testing.assert_close(entry.backing, entry.master.to(entry.backing.dtype))
                    checkpoint = store.state_dict()
                    self.assertEqual(checkpoint["parameters"]["weight"]["version"], version)
                    self.assertEqual(store.pool.used_bytes, 0)

    def test_training_facade_shares_weight_storage_lock_and_staging_budget(self):
        owner = self.make_store()
        replica = self.make_store(rank=1)
        for store in (owner, replica):
            entry = store.entries["weight"]
            self.assertIs(entry.weight, store.weights.entries["weight"])
            self.assertIs(entry.backing, entry.weight.backing)
            self.assertIs(store.pool, store.weights.pool)
            self.assertIs(store.lock, store.weights.lock)
            self.assertEqual(entry.gradient.dtype, self.torch.float32)
            self.assertEqual(store.parameter_version("weight"), 0)
        self.assertEqual(owner.entries["weight"].master.dtype, self.torch.float32)
        self.assertIsNone(replica.entries["weight"].master)
        self.assertEqual(replica.entries["weight"].optimizer_state, {})

    def test_discarded_update_leaves_weights_and_optimizer_unchanged(self):
        store = self.make_store()
        before = store.state_dict()["parameters"]["weight"]
        update = self.tentative_update(store)
        self.assertEqual(store.apply_update(update, commit=False), 0)
        self.assertTrue(update.consumed)
        self.assertTrue(update.host.released)
        self.assertEqual(store.pool.used_bytes, 0)
        after = store.state_dict()["parameters"]["weight"]
        for name in ("backing", "master"):
            self.torch.testing.assert_close(before[name], after[name])
        for name, value in before["optimizer_state"].items():
            self.torch.testing.assert_close(value, after["optimizer_state"][name])
        self.assertEqual(after["version"], 0)
        self.assertEqual(after["optimizer_step"], 0)
        self.assertIsNone(store.entries["weight"].weight.pending_version)
        store.begin_step(0)
        self.assertEqual(self.torch.count_nonzero(store.gradient("weight")).item(), 0)

    def test_pending_publication_blocks_owner_and_replica_checkpoint_and_can_restore(self):
        owner = self.make_store()
        replica = self.make_store(rank=1)
        checkpoints = [store.state_dict() for store in (owner, replica)]
        owner.apply_update(self.tentative_update(owner))
        # An empty replica staging allocation has zero bytes. The version guard
        # must reject its checkpoint even after that staging lease is released.
        replica.publication_stage("weight", 1).release()
        for store, checkpoint in zip((owner, replica), checkpoints):
            self.assertEqual(store.pool.used_bytes, 0)
            with self.assertRaises(RuntimeError):
                store.state_dict()
            with self.assertRaises(RuntimeError):
                store.stage_weights(["weight"], 0)
            with self.assertRaises(RuntimeError):
                store.begin_step(0)
            store.load_state_dict(checkpoint)
            store.begin_step(0)
            self.assertIsNone(store.entries["weight"].weight.pending_version)
            self.assertEqual(store.entries["weight"].master_version, 0)
            self.torch.testing.assert_close(store.entries["weight"].backing,
                                            checkpoint["parameters"]["weight"]["backing"])

    def test_checkpoint_v1_schema_survives_composition_and_residency_change(self):
        from tierweave.training.optimizers import get_optimizer

        store = self.make_store()
        store.apply_update(self.tentative_update(store))
        self.publish(store)
        checkpoint = store.state_dict()
        self.assertEqual(set(checkpoint), {"format_version", "rank", "parameters"})
        self.assertEqual(checkpoint["format_version"], 1)
        self.assertEqual(set(checkpoint["parameters"]["weight"]), {
            "owner_rank", "optimizer", "version", "optimizer_step", "backing", "master", "optimizer_state",
            "optimizer_plan_signature",
        })
        config = store.entries["weight"].spec.optimizer
        self.assertEqual(checkpoint["parameters"]["weight"]["optimizer_plan_signature"],
                         get_optimizer(config).plan((2, 2), config).signature)
        restored = self.make_store(residency=self.Residency.RESIDENT)
        restored.load_state_dict(checkpoint)
        entry = restored.entries["weight"]
        self.assertEqual(restored.parameter_version("weight"), 1)
        self.assertEqual(entry.master_version, 1)
        self.assertEqual(entry.optimizer_step, 1)
        self.assertEqual(entry.gpu_version, 1)
        self.assertEqual(entry.weight.backing_version, 1)
        self.assertEqual(restored.pool.used_bytes, 0)
        self.torch.testing.assert_close(entry.master, store.entries["weight"].master)
        self.torch.testing.assert_close(entry.gpu_weight, checkpoint["parameters"]["weight"]["backing"])
        for name, value in entry.optimizer_state.items():
            self.torch.testing.assert_close(value, store.entries["weight"].optimizer_state[name])


if __name__ == "__main__":
    unittest.main()
