"""Packed-store numerical definitions for an existing torch environment only."""
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.core import GroupSpec, TaskContext
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.planning.buckets import plan_bucket_layout
from tierweave.runtime import Residency
from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed; no installation attempted")
class BucketStoreTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.ctx = TaskContext("cpu-test", {}, None)

    def make_store(self, *, residency=Residency.STREAMED, rank=0, replicas=(0,), target=4096):
        torch = self.torch
        values = {"matrix": torch.arange(6, dtype=torch.float32).reshape(2, 3) / 7 + 0.123456,
                  "vector": torch.tensor([0.234567, -0.345678, 0.456789])}
        specs = {
            "matrix": ParameterSpec("matrix", dtype="bfloat16", residency=residency,
                                    optimizer=OptimizerConfig(kind="muon", lr=0.01)),
            "vector": ParameterSpec("vector", dtype="bfloat16", residency=residency,
                                    optimizer=OptimizerConfig(kind="adamw", lr=0.01)),
        }
        metadata = tuple(ParameterLayoutSpec(
            key, tuple(value.shape), 0, "replicas", dtype=specs[key].dtype,
            residency=residency.value, owner_rank=0,
            state_names=("momentum",) if key == "matrix" else ("first_moment", "second_moment"),
            ready_order=index,
        ) for index, (key, value) in enumerate(values.items()))
        plan = plan_bucket_layout(metadata, (GroupSpec("replicas", "dense_dp", replicas),),
                                  rank_stages={member: 0 for member in replicas}, bucket_target_bytes=target)
        store = ParameterStore.from_plan(plan, specs, values, device="cpu", rank=rank, max_pinned_bytes=16384)
        return store, plan, specs, values

    def configure(self, store):
        store.configure_slots(1, 1, invocation_keys=(tuple(store.entries),))

    def update_bucket(self, store, bucket_id):
        staging = store.stage_optimizer_bucket(bucket_id)
        loaded = store.load_optimizer_bucket(staging, self.ctx)
        staging.release()  # CPU fallback transfers complete synchronously.
        update = store.compute_bucket_update(bucket_id, loaded, self.ctx)
        copied = store.copy_bucket_update_to_cpu(update, self.ctx)
        store.release_bucket_update(update, loaded)
        return store.apply_bucket_update(copied)

    def test_ready_batch_returns_every_host_slot_if_a_later_packet_fails(self):
        store, _, _, _ = self.make_store(target=24)
        self.addCleanup(store.close)
        store.configure_slots(1, 2, invocation_keys=(tuple(store.entries),))
        keys = store.bucket_order
        self.assertEqual(len(keys), 2)
        packet_views = store._optimizer_packet_views

        def fail_second(host, recipe):
            if recipe.entries[0].spec.key in store.buckets[keys[1]].keys:
                raise RuntimeError("second packet failed")
            return packet_views(host, recipe)

        with patch.object(store, "_optimizer_packet_views", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "second packet failed"):
                store.stage_optimizer_buckets(keys)
        self.assertEqual(store.pool.active_leases, 0)
        first, second = store.stage_optimizer_buckets(keys)
        second.release()
        self.assertEqual(store.pool.active_leases, 1)
        self.assertTrue(first.host.tensors)
        self.assertFalse(second.host.tensors)
        first.release()

    def publish_local(self, store, bucket_id, version):
        bucket = store.buckets[bucket_id]
        tensor = None
        if bucket.residency == Residency.RESIDENT.value:
            staging = store.publication_stage_bucket(bucket_id, version)
            tensor = store.load_publication_bucket(staging, self.ctx)
            staging.release()
        store.commit_local_bucket_publication(bucket_id, version, tensor)

    def test_final_arenas_alias_parameters_across_bucket_boundaries(self):
        store, plan, _, values = self.make_store(residency=Residency.RESIDENT, target=24)
        self.assertEqual(len(store.bucket_order), 2)
        for key, entry in store.entries.items():
            for kind, value in (("backing", entry.backing), ("gradient", entry.gradient),
                                ("resident", entry.gpu_weight), ("master", entry.master)):
                buffer, region = plan.region(key, kind)
                self.assertEqual(value.data_ptr(), store.arenas[buffer.id].data_ptr()
                                 + region.offset_elements * value.element_size())
            # Master precision comes from the original values, not BF16 backing.
            self.torch.testing.assert_close(entry.master, values[key], rtol=0, atol=0)
        first, second = (store.entries[key] for key in plan.parameter_order)
        self.assertEqual(first.gradient.untyped_storage().data_ptr(), second.gradient.untyped_storage().data_ptr())
        first.gradient.fill_(2)
        self.torch.testing.assert_close(store.bucket_gradient(plan.bucket_for_parameter("matrix").id),
                                       self.torch.full((6,), 2.0))

    def test_bucket_update_matches_individual_complete_parameter_updates(self):
        torch = self.torch
        for residency in Residency:
            with self.subTest(residency=residency):
                store, _, specs, values = self.make_store(residency=residency)
                self.configure(store)
                reference = ParameterStore("cpu", max_pinned_bytes=16384)
                for key in values:
                    reference.register(specs[key], values[key])
                for version in range(2):
                    store.begin_step(version)
                    reference.begin_step(version)
                    for key in values:
                        gradient = torch.arange(values[key].numel(), dtype=torch.float32).view(values[key].shape) / 13 + version + 0.2
                        store.accumulate(key, gradient)
                        reference.accumulate(key, gradient)
                    for bucket_id in store.bucket_order:
                        self.update_bucket(store, bucket_id)
                        self.publish_local(store, bucket_id, version + 1)
                    for key in values:
                        staged = reference.stage_optimizer(key)
                        loaded = reference.load_optimizer(staged, self.ctx)
                        staged.release()
                        update = reference.compute_update(key, loaded, self.ctx)
                        copied = reference.copy_update_to_cpu(update, self.ctx)
                        loaded.release()
                        update.release()
                        reference.apply_update(copied)
                        tensor = None
                        if residency is Residency.RESIDENT:
                            staged = reference.publication_stage(key, version + 1)
                            tensor = reference.load_publication(staged, self.ctx)
                            staged.release()
                        reference.commit_local_publication(key, version + 1, tensor)
                        torch.testing.assert_close(store.entries[key].master, reference.entries[key].master)
                        for name in store.entries[key].optimizer_state:
                            torch.testing.assert_close(store.entries[key].optimizer_state[name], reference.entries[key].optimizer_state[name])
                    store.weights.require_drained()
                    self.assertEqual(store.weights.device_pool.active_leases, 0)

    def test_owner_publication_skips_d2h_and_replica_keeps_resident_storage(self):
        for residency in Residency:
            with self.subTest(residency=residency):
                owner, _, _, _ = self.make_store(residency=residency, replicas=(0, 1))
                replica, _, _, _ = self.make_store(residency=residency, rank=1, replicas=(0, 1))
                self.configure(owner)
                self.configure(replica)
                bucket_id = owner.bucket_order[0]
                resident_pointers = {key: entry.gpu_weight.data_ptr() for key, entry in replica.entries.items()
                                     if entry.gpu_weight is not None}
                for entry in owner.entries.values():
                    entry.gradient.fill_(0.25)
                self.update_bucket(owner, bucket_id)
                source = owner.publication_stage_bucket(bucket_id, 1)
                receive = replica.publication_stage_bucket(bucket_id, 1)
                payload = owner.load_publication_bucket(source, self.ctx)
                received = replica.load_publication_bucket(receive, self.ctx)
                received.copy_(payload)  # A completed broadcast in the CPU definition.
                source.release()
                receive.release()
                with self.assertRaisesRegex(RuntimeError, "without D2H"):
                    owner.copy_bucket_publication_to_cpu(bucket_id, 1, payload, self.ctx)
                owner.commit_owner_bucket_publication(bucket_id, 1, payload)
                copied = replica.copy_bucket_publication_to_cpu(bucket_id, 1, received, self.ctx)
                replica.commit_bucket_publication(copied)
                for key in owner.entries:
                    self.torch.testing.assert_close(owner.entries[key].backing, replica.entries[key].backing)
                    if key in resident_pointers:
                        self.assertEqual(replica.entries[key].gpu_weight.data_ptr(), resident_pointers[key])
                owner.weights.require_drained()
                replica.weights.require_drained()

    def test_checkpoint_restores_into_existing_arenas_and_rejects_mixed_bucket_steps(self):
        store, _, _, _ = self.make_store(residency=Residency.RESIDENT)
        self.configure(store)
        pointers = {name: tensor.data_ptr() for name, tensor in store.arenas.items()}
        saved = store.state_dict()
        for entry in store.entries.values():
            entry.master.add_(3)
            entry.backing.zero_()
        store.load_state_dict(saved)
        self.assertEqual(pointers, {name: tensor.data_ptr() for name, tensor in store.arenas.items()})
        for key, entry in store.entries.items():
            self.torch.testing.assert_close(entry.master, saved["parameters"][key]["master"])
            self.torch.testing.assert_close(entry.gpu_weight, saved["parameters"][key]["backing"])
        before = {key: entry.master.clone() for key, entry in store.entries.items()}
        saved["parameters"]["vector"]["optimizer_step"] = 1
        with self.assertRaisesRegex(ValueError, "bucket members"):
            store.load_state_dict(saved)
        for key, entry in store.entries.items():
            self.torch.testing.assert_close(entry.master, before[key])

    def test_prewarmed_slots_reuse_storage_with_new_generation(self):
        from tierweave.runtime.memory import PinnedPool

        pool = PinnedPool(32, pin=False)
        pool.prepare("transfer", {"float32": 8}, 1)
        template = self.torch.arange(4, dtype=self.torch.float32)
        first = pool.allocate({"a": template}, copy=True, group="transfer")
        pointer, generation = first.tensors["a"].data_ptr(), first.generation
        with self.assertRaises(MemoryError):
            pool.allocate({"a": template}, group="transfer")
        first.release()
        self.assertEqual(pool.active_leases, 0)
        self.assertEqual(pool.used_bytes, 0)
        self.assertEqual(pool.reserved_bytes, 32)
        second = pool.allocate({"a": template}, group="transfer")
        self.assertEqual(second.tensors["a"].data_ptr(), pointer)
        self.assertEqual(second.generation, generation + 1)
        first.release()  # An old idempotent release must not free the next lease.
        self.assertEqual(pool.active_leases, 1)
        second.release()


if __name__ == "__main__":
    unittest.main()
