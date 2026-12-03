"""Weight/runtime and training composition checks for an existing torch install.

These tests exercise storage/version contracts, not distributed execution. CPU
copies finish synchronously; a CUDA caller must use the graph's event gates.
"""
import importlib.util
import unittest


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
