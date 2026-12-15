"""Stable metadata stays prepared; storage/version boundaries remain live."""
from contextlib import contextmanager
from dataclasses import replace
import gc
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

from tierweave.core.cache import VersionedDict
from tierweave.core.parameter_layout import ParameterLayoutIndex, ParameterPack


class LayoutIndexTests(unittest.TestCase):
    def test_pack_metadata_and_local_selection_are_reused(self):
        packs = tuple(ParameterPack.from_shapes(f"pack{i}", ((f"a{i}", (2,)), (f"b{i}", (2,))), (2, 2))
                      for i in range(80))
        target = packs[17]
        self.assertIs(target.keys, target.keys)
        self.assertIs(target.signature, target.signature)
        self.assertEqual((target.first_key, target.numel, target.strides), ("a17", 4, (2, 1)))
        index = ParameterLayoutIndex(packs, cache_size=2)
        selected = index.complete(target.keys)
        self.assertEqual(selected, (target,))
        self.assertIs(index.complete(target.keys), selected)
        self.assertEqual(index.complete(("a17",)), ())
        self.assertEqual(index.complete(("unknown",)), ())
        self.assertLessEqual(len(index._selections), 2)
        with self.assertRaises(TypeError):
            index.by_key["new"] = target


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch installation")
class StatePreparedExecutionTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.pack = ParameterPack.from_shapes("ab", (("a", (2, 2)), ("b", (2, 2))), (2, 2, 2))

    def make_store(self, *, cpu=False, optimizer_compile_options=None):
        from tierweave.core import GroupSpec
        from tierweave.training import OptimizerConfig, ParameterLayoutSpec, ParameterSpec, ParameterStore
        from tierweave.training.planning import plan_bucket_layout
        from tierweave.runtime import Residency

        where = "cpu" if cpu else "device"
        descriptions = tuple(ParameterLayoutSpec(key, (2, 2), 0, "world", dtype="float32",
                                                residency="resident", gradient_residency=where,
                                                state_names=("first_moment", "second_moment"))
                             for key in self.pack.keys)
        plan = plan_bucket_layout(descriptions, (GroupSpec("world", "dp", (0,)),), rank_stages={0: 0},
                                  bucket_target_bytes=1024, parameter_layouts=(self.pack,))
        specs = {key: ParameterSpec(key, dtype="float32", residency=Residency.RESIDENT,
                                    gradient_residency=where, optimizer=OptimizerConfig(kind="adamw")) for key in self.pack.keys}
        store = ParameterStore.from_plan(plan, specs, {key: self.torch.ones(2, 2) for key in specs},
                                        device="cpu", max_pinned_bytes=8192,
                                        optimizer_compile_options=optimizer_compile_options)
        self.addCleanup(store.close)
        return store

    def test_lease_alias_index_tracks_mapping_revision_and_replacement(self):
        from tierweave.runtime.weights import WeightLease, lease_owns_storage
        first, second = self.torch.ones(4), self.torch.zeros(4)
        lease = WeightLease({"weight": first}, ("weight",), 0)
        original_values = lease.tensors.values
        with patch.object(lease.tensors, "values", wraps=original_values) as scans:
            self.assertTrue(lease_owns_storage(lease, first[1:]))
            self.assertFalse(lease_owns_storage(lease, second))
            self.assertEqual(scans.call_count, 1)
            lease.tensors["weight"] = second
            self.assertTrue(lease_owns_storage(lease, second))
            self.assertFalse(lease_owns_storage(lease, first))
            self.assertEqual(scans.call_count, 2)
        lease.tensors = VersionedDict({"weight": first})
        self.assertTrue(lease_owns_storage(lease, first))
        lease.tensors = {"weight": second}  # Legacy external mutable mappings are never trusted.
        self.assertFalse(lease_owns_storage(lease, first))
        lease.tensors["weight"] = first
        self.assertTrue(lease_owns_storage(lease, first))
        lease.released = True
        with self.assertRaisesRegex(RuntimeError, "released"):
            lease_owns_storage(lease, first)

    def test_cached_packed_views_never_reuse_autograd_leaves(self):
        from tierweave.runtime.parameter_layout import packed_view, split_packed
        physical = self.torch.ones(self.pack.shape)
        from tierweave.runtime.weights import WeightLease
        lease = WeightLease(split_packed(physical, self.pack), self.pack.keys, 0)
        values = lease.tensors
        first = packed_view(values, self.pack).requires_grad_()
        second = packed_view(values, self.pack)
        self.assertIsNot(first, second)
        self.assertFalse(second.requires_grad)
        self.assertFalse(values._packed_views[1][self.pack.name][1].requires_grad)
        values["b"] = values["b"].clone()
        self.assertIsNone(packed_view(values, self.pack, strict=False))

    def test_external_versioned_mapping_does_not_certify_tensor_storage(self):
        from tierweave.runtime.parameter_layout import packed_view, split_packed
        physical = self.torch.ones(self.pack.shape)
        values = VersionedDict(split_packed(physical, self.pack))
        packed_view(values, self.pack)
        self.assertIsNone(getattr(values, "_packed_views", None))
        revision = values.revision
        values["b"].set_(self.torch.zeros(2, 2))
        self.assertEqual(values.revision, revision)
        self.assertIsNone(packed_view(values, self.pack, strict=False))
        values = VersionedDict(split_packed(physical, self.pack))
        packed_view(values, self.pack)
        values["b"].resize_(4)
        self.assertIsNone(packed_view(values, self.pack, strict=False))

    def test_packed_certificate_expires_on_owner_replacement_or_retirement(self):
        from tierweave.runtime.parameter_layout import packed_view, split_packed
        from tierweave.runtime.weights import WeightLease
        lease = WeightLease(split_packed(self.torch.ones(self.pack.shape), self.pack), self.pack.keys, 0)
        old = lease.tensors
        packed_view(old, self.pack)
        lease.tensors = VersionedDict()
        old["b"].set_(self.torch.zeros(2, 2))
        self.assertIsNone(packed_view(old, self.pack, strict=False))
        lease = WeightLease(split_packed(self.torch.ones(self.pack.shape), self.pack), self.pack.keys, 0)
        packed_view(lease.tensors, self.pack)
        lease.released = True
        lease.tensors["b"].set_(self.torch.zeros(2, 2))
        self.assertIsNone(packed_view(lease.tensors, self.pack, strict=False))

    def test_persistent_slot_views_reuse_but_temporary_views_retire(self):
        from tierweave.runtime.memory import PinnedPool
        from tierweave.runtime.parameter_layout import allocate_layout_batch
        from test_parameter_layout_runtime import operation_counts
        templates = {key: self.torch.empty(2, 2, device="meta") for key in self.pack.keys}
        pool = PinnedPool(1024, pin=False)
        pool.prepare("persistent", {"float32": 8}, 1)
        first = allocate_layout_batch(pool, templates, (self.pack,), group="persistent")
        pointer = first.tensors["a"].data_ptr()
        first.release()
        with operation_counts() as counts:
            second = allocate_layout_batch(pool, templates, (self.pack,), group="persistent")
        self.assertEqual(second.tensors["a"].data_ptr(), pointer)
        self.assertEqual(counts["aten::slice"], 0)
        self.assertEqual(counts["aten::view"], 0)
        second.release()
        pool.prepare("temporary", {"float32": 8}, 1, persistent=False)
        transient = allocate_layout_batch(pool, templates, (self.pack,), group="temporary")
        storage = weakref.ref(transient.tensors["a"].untyped_storage())
        transient.release()
        gc.collect()
        self.assertIsNone(storage())
        self.assertFalse(pool._slots["temporary"][0].views)
        self.assertEqual(pool.active_leases, 0)

    def test_fixed_gradient_target_cached_and_reference_replacement_rechecked(self):
        from tierweave.training.state import gradients
        store = self.make_store()
        with patch.object(gradients, "packed_view", wraps=gradients.packed_view) as check:
            target = store._gradient_layout_target(self.pack)[0]
            self.assertIs(store._gradient_layout_target(self.pack)[0], target)
            self.assertEqual(check.call_count, 1)
            store.entries["b"].gradient = store.entries["b"].gradient.clone()
            with self.assertRaisesRegex(ValueError, "contiguous"):
                store._gradient_layout_target(self.pack)
            self.assertEqual(check.call_count, 2)

    def test_cpu_publication_rejects_detached_backing_before_writing_or_marking(self):
        store = self.make_store(cpu=True)
        store.begin_step(0)
        bucket, = store.bucket_order
        for entry in store.entries.values():
            entry.master_version = 1
            entry.master.fill_(7.)
        store.entries["b"].backing = store.entries["b"].backing.clone()
        for publish in (store.prepare_cpu_publication, store.commit_cpu_publication):
            with self.assertRaisesRegex(ValueError, "backing"):
                publish(bucket, 1)
            for entry in store.entries.values():
                self.assertIsNone(entry.weight.pending_version)
                self.assertEqual(entry.weight.backing_version, 0)
                self.assertEqual(entry.backing.sum().item(), 4.)

    def test_gradient_transfer_compiles_dtype_metadata_once(self):
        from tierweave.training.state import gradients
        store = self.make_store(cpu=True)
        store.begin_step(0)
        first = store.reserve_gradient_transfer(self.pack.keys, 0)
        first.host.release()
        with patch.object(gradients, "prepare_layout_transfer", side_effect=AssertionError("recompiled")):
            second = store.reserve_gradient_transfer(self.pack.keys, 0)
        second.host.release()
        store.entries["a"].gradient = store.entries["a"].gradient.clone()
        with patch.object(gradients, "prepare_layout_transfer", wraps=gradients.prepare_layout_transfer) as compile_recipe:
            third = store.reserve_gradient_transfer(self.pack.keys, 0)
        self.assertEqual(compile_recipe.call_count, 1)
        third.host.release()

    def test_arena_batch_takes_one_lock_and_preserves_epoch_checks(self):
        store = self.make_store(cpu=True)
        locks = []
        @contextmanager
        def lock():
            locks.append(1)
            yield
        physical = self.torch.ones(8)
        epoch = [-1]
        arena = SimpleNamespace(lock=lock, tensor=physical, read_version=Mock(side_effect=lambda: epoch[0]),
                                write_version=Mock(side_effect=lambda value: epoch.__setitem__(0, value)))
        spans = (("a", physical[:4], self.torch.full((4,), 2.0)),
                 ("b", physical[4:], self.torch.full((4,), 3.0)))
        store._accumulate_cpu_spans(spans, arena, 2)
        self.assertEqual(len(locks), 1)
        arena.read_version.assert_called_once()
        arena.write_version.assert_called_once_with(2)
        self.torch.testing.assert_close(physical, self.torch.tensor([2.]*4 + [3.]*4))
        with self.assertRaisesRegex(RuntimeError, "stale"):
            store._accumulate_cpu_spans(spans, arena, 1)
        self.torch.testing.assert_close(physical, self.torch.tensor([2.]*4 + [3.]*4))

    def test_optimizer_packet_schema_and_views_are_reused_and_values_refresh(self):
        from test_parameter_layout_runtime import operation_counts
        store = self.make_store(optimizer_compile_options={"backend": "eager"})
        store.configure_slots(1, 1, invocation_keys=(self.pack.keys,))
        bucket = store.buckets[store.bucket_order[0]]
        first = store.stage_optimizer_bucket(bucket.id)
        first.release()
        store.entries["a"].optimizer_state["first_moment"].fill_(9)
        with operation_counts() as counts:
            second = store.stage_optimizer_bucket(bucket.id)
        self.assertEqual(counts["aten::zero_"], 0)
        self.assertEqual(counts["aten::empty"], 0)
        self.assertEqual(counts["aten::slice"], 0)
        self.torch.testing.assert_close(second.host.tensors["first_moment"][:4], self.torch.full((4,), 9.0))
        second.release()
        recipe = store._optimizer_bucket_recipe(bucket)
        store.entries["a"].optimizer_state["first_moment"] = self.torch.full((2, 2), 7.0)
        self.assertIsNot(store._optimizer_bucket_recipe(bucket), recipe)

    def test_direct_resident_acquire_keeps_reader_and_publication_guards(self):
        store = self.make_store()
        lease = store.acquire_weights(self.pack.keys, 0)
        self.assertEqual(store.pool.active_leases, 0)
        self.assertTrue(all(entry.active_leases == 1 for entry in store.entries.values()))
        store.release_weights(lease)
        self.assertTrue(all(entry.active_leases == 0 for entry in store.entries.values()))
        store.entries["b"].weight.pending_version = 1
        with self.assertRaises(RuntimeError):
            store.acquire_weights(self.pack.keys, 0)
        self.assertTrue(all(entry.active_leases == 0 for entry in store.entries.values()))
        store.entries["b"].weight.pending_version = None


class OptimizerPlanCacheTests(unittest.TestCase):
    def test_builtin_plans_reuse_schema_and_rebuild_after_generation(self):
        from tierweave.training.optimizers.adamw import AdamWOptimizer
        from tierweave.training.optimizers.config import OptimizerConfig
        algorithm = AdamWOptimizer()
        config = OptimizerConfig(kind="adamw")
        original = algorithm.state_specs
        with patch.object(algorithm, "state_specs", wraps=original) as specs:
            first = algorithm.plan((2, 3), config)
            self.assertIs(algorithm.plan((2, 3), replace(config, lr=0.17)), first)
            self.assertEqual(specs.call_count, 1)
            algorithm.plan_generation += 1
            self.assertIsNot(algorithm.plan((2, 3), config), first)
            self.assertEqual(specs.call_count, 2)
        self.assertIs(first.state_names, first.state_names)
        self.assertIs(first.signature, first.signature)

    def test_unknown_custom_algorithms_do_not_inherit_cache_permission(self):
        from tierweave.training.optimizers.adamw import AdamWOptimizer
        from tierweave.training.optimizers.config import OptimizerConfig
        class Custom(AdamWOptimizer):
            pass
        algorithm = Custom()
        config = OptimizerConfig(kind="adamw")
        self.assertIsNot(algorithm.plan((2, 3), config), algorithm.plan((2, 3), config))


if __name__ == "__main__":
    unittest.main()
