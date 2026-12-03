"""Packed storage/transfer/gradient contracts, without a CUDA backend dependency."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import importlib.util
from threading import RLock
import unittest


@contextmanager
def operation_counts():
    from torch.utils._python_dispatch import TorchDispatchMode

    counts = Counter()

    class Count(TorchDispatchMode):
        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            counts[function._schema.name] += 1
            return function(*args, **(kwargs or {}))

    with Count():
        yield counts


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class ParameterLayoutRuntimeTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.core import TaskContext
        from tierweave.core.parameter_layout import ParameterPack

        self.torch = torch
        self.layout = ParameterPack.from_shapes("gate_up", (("gate", (2, 3)), ("up", (2, 3))),
                                                (2, 2, 3), permutation=(1, 2, 0))
        self.context = TaskContext("test", {}, None)

    def weight_store(self, *, resident=False, slots=False):
        from tierweave.runtime.memory import PinnedPool
        from tierweave.runtime.parameter_layout import split_packed
        from tierweave.runtime.weights import Residency, WeightEntry, WeightSpec, WeightStore

        store = WeightStore("cpu", max_pinned_bytes=4096)
        backing = self.torch.arange(12, dtype=self.torch.float32).view(self.layout.shape)
        logical = split_packed(backing, self.layout)
        residents = split_packed(backing.clone(), self.layout) if resident else {}
        for key in self.layout.keys:
            spec = WeightSpec(key, dtype="float32", residency=Residency.RESIDENT if resident else Residency.STREAMED)
            store.entries[key] = WeightEntry(spec, logical[key], gpu_weight=residents.get(key))
        store.configure_parameter_layouts((self.layout,))
        if slots:
            store.pool.prepare("weights", {"float32": 12}, 1)
            store.device_pool = PinnedPool(4096, pin=False)
            store.device_pool.prepare("weights", {"float32": 12}, 1)
            store.slots_configured = True
        return store, backing

    def parameter_store(self, *, cpu_gradients=False):
        from tierweave.core import GroupSpec
        from tierweave.runtime import Residency
        from tierweave.training import OptimizerConfig, ParameterLayoutSpec, ParameterSpec, ParameterStore
        from tierweave.training.planning import plan_bucket_layout

        where = "cpu" if cpu_gradients else "device"
        parameters = tuple(ParameterLayoutSpec(key, (2, 3), 0, "world", dtype="bfloat16",
                                              gradient_residency=where,
                                              state_names=("first_moment", "second_moment"))
                           for key in self.layout.keys)
        plan = plan_bucket_layout(parameters, (GroupSpec("world", "dp", (0,)),),
                                  rank_stages={0: 0}, bucket_target_bytes=128,
                                  parameter_layouts=(self.layout,))
        specs = {key: ParameterSpec(key, dtype="bfloat16", residency=Residency.RESIDENT,
                                    gradient_residency=where, optimizer=OptimizerConfig(kind="adamw"))
                 for key in self.layout.keys}
        return ParameterStore.from_plan(plan, specs, {key: self.torch.ones(2, 3) for key in specs},
                                        device="cpu", max_pinned_bytes=4096)

    def test_view_validation_and_explicit_autograd_leaf_boundary(self):
        torch = self.torch
        from tierweave.runtime.parameter_layout import packed_view, split_packed

        source = torch.arange(12, dtype=torch.float32).view(self.layout.shape).requires_grad_()
        logical = split_packed(source, self.layout)
        packed = packed_view(logical, self.layout)
        self.assertFalse(packed.requires_grad)
        self.assertIsNone(packed.grad_fn)
        self.assertEqual(packed.data_ptr(), source.data_ptr())
        leaf = packed.detach().requires_grad_()
        views = split_packed(leaf, self.layout)
        gradient, = torch.autograd.grad(views["gate"].sum() + 2 * views["up"].sum(), (leaf,))
        torch.testing.assert_close(gradient[0], torch.ones(2, 3))
        torch.testing.assert_close(gradient[1], torch.full((2, 3), 2.0))
        self.assertIsNone(source.grad)
        invalid = ({"gate": logical["gate"]},
                   {"gate": logical["gate"], "up": logical["up"].clone()},
                   {"gate": logical["up"], "up": logical["gate"]},
                   {"gate": logical["gate"], "up": logical["up"].double()},
                   {"gate": logical["gate"], "up": logical["up"].t()})
        for values in invalid:
            with self.subTest(values=list(values)):
                self.assertIsNone(packed_view(values, self.layout, strict=False))
                with self.assertRaises(ValueError):
                    packed_view(values, self.layout)

    def test_alignment_checked_on_physical_start(self):
        from tierweave.runtime.parameter_layout import packed_view, split_packed

        misaligned = self.torch.empty(13).narrow(0, 1, 12).view(self.layout.shape)
        layout = replace(self.layout, alignment_bytes=16)
        with self.assertRaisesRegex(ValueError, "alignment"):
            packed_view(split_packed(misaligned, layout), layout)

    def test_legacy_registration_is_not_silently_repacked(self):
        from tierweave.runtime.weights import WeightStore, WeightSpec

        store = WeightStore("cpu", max_pinned_bytes=4096)
        for key in self.layout.keys:
            store.register(WeightSpec(key), self.torch.ones(2, 3))
        addresses = {key: entry.backing.data_ptr() for key, entry in store.entries.items()}
        with self.assertRaisesRegex(ValueError, "contiguous"):
            store.configure_parameter_layouts((self.layout,))
        self.assertEqual(addresses, {key: entry.backing.data_ptr() for key, entry in store.entries.items()})
        self.assertEqual(store.parameter_layouts, ())

    def test_packed_cpu_staging_rejects_unmaterialized_sources_before_allocation(self):
        from tierweave.runtime.memory import PinnedPool
        from tierweave.runtime.parameter_layout import allocate_layout_batch

        pool = PinnedPool(4096, pin=False)
        templates = {key: self.torch.empty(2, 3, device="meta") for key in self.layout.keys}
        with self.assertRaisesRegex(ValueError, "completed CPU tensor"):
            allocate_layout_batch(pool, templates, (self.layout,), copy=True)
        self.assertEqual(pool.active_leases, 0)
        self.assertEqual(pool.used_bytes, 0)

    def test_two_typed_packs_charge_padding_without_copying_or_exposing_it(self):
        from tierweave.core.parameter_layout import ParameterPack
        from tierweave.runtime.memory import PinnedPool
        from tierweave.runtime.parameter_layout import allocate_layout_batch, packed_view, split_packed

        torch = self.torch
        first = ParameterPack.from_shapes("float_pack", (("a0", (3,)), ("a1", (3,))),
                                           (2, 3), alignment_bytes=16)
        second = ParameterPack.from_shapes("bf16_pack", (("b0", (5,)), ("b1", (5,))),
                                            (2, 5), alignment_bytes=32)
        a = torch.arange(6, dtype=torch.float32).view(first.shape)
        b = torch.arange(10, dtype=torch.bfloat16).view(second.shape)
        av, bv = split_packed(a, first), split_packed(b, second)
        templates = {"lead32": torch.ones(3), "lead16": torch.ones(1, dtype=torch.bfloat16),
                     "a0": av["a0"], "b0": bv["b0"], "a1": av["a1"], "b1": bv["b1"],
                     "tail32": torch.ones(1)}
        # FP32: 3 prefix + 1 padding + 6 packed + 1 suffix = 11 elements.
        # BF16: 1 prefix + 15 padding + 10 packed = 26 elements.
        padded_bytes, payload_bytes = 11 * 4 + 26 * 2, 10 * 4 + 11 * 2
        for grouped in (False, True):
            with self.subTest(grouped=grouped):
                size = padded_bytes if grouped else payload_bytes
                pool = PinnedPool(size, pin=False)
                if grouped:
                    pool.prepare("transfer", {"float32": 11, "bfloat16": 26}, 1)
                with operation_counts() as counts:
                    batch = allocate_layout_batch(pool, templates, (first, second), copy=True,
                                                  group="transfer" if grouped else None)
                self.assertEqual(counts["aten::copy_"], 5)
                self.assertEqual(tuple(batch.tensors), tuple(templates))
                self.assertEqual(batch.nbytes, size)
                self.assertEqual(pool.used_bytes, size)
                self.assertEqual(pool.allocated_bytes, size)
                torch.testing.assert_close(packed_view(batch.tensors, first), a)
                torch.testing.assert_close(packed_view(batch.tensors, second), b)
                batch.release()
                self.assertEqual(pool.used_bytes, 0)
                self.assertEqual(pool.active_leases, 0)
        pool = PinnedPool(padded_bytes - 1, pin=False)
        with self.assertRaisesRegex(MemoryError, "budget"):
            pool.prepare("transfer", {"float32": 11, "bfloat16": 26}, 1)
        pool = PinnedPool(padded_bytes, pin=False)
        pool.prepare("transfer", {"float32": 11, "bfloat16": 25}, 1)
        with self.assertRaisesRegex(MemoryError, "compatible buffer slot"):
            allocate_layout_batch(pool, templates, (first, second), group="transfer")
        self.assertEqual(pool.used_bytes, 0)
        self.assertEqual(pool.active_leases, 0)

    def test_streamed_load_preserves_one_span_and_version_lifetime(self):
        from tierweave.runtime.parameter_layout import packed_view

        for slots in (False, True):
            with self.subTest(slots=slots):
                store, backing = self.weight_store(slots=slots)
                with operation_counts() as staging_ops:
                    staging = store.stage_weights(self.layout.keys, 0)
                self.assertEqual(staging_ops["aten::copy_"], 1)
                with operation_counts() as load_ops:
                    lease = store.load_weights(staging, self.context)
                self.assertEqual(load_ops["aten::copy_"] if slots else load_ops["aten::_to_copy"], 1)
                self.assertEqual(lease.parameter_layouts, (self.layout,))
                self.torch.testing.assert_close(packed_view(lease.tensors, self.layout), backing)
                with self.assertRaisesRegex(RuntimeError, "readers"):
                    store.prepare_publication("gate", self.torch.zeros(2, 3), 1)
                staging.release()
                store.release_weights(lease)
                store.require_drained()
                self.assertEqual(store.pool.used_bytes, 0)
                for key in self.layout.keys:
                    store.prepare_publication(key, self.torch.full((2, 3), 7.0), 1)
                    store.commit_local_publication(key, 1)
                refreshed = store.stage_weights(self.layout.keys, 1)
                lease = store.load_weights(refreshed, self.context)
                self.torch.testing.assert_close(packed_view(lease.tensors, self.layout),
                                                self.torch.full(self.layout.shape, 7.0))
                refreshed.release()
                store.release_weights(lease)

    def test_resident_load_adds_no_copy_and_retained_cache_keeps_pack_atomic(self):
        from tierweave.runtime.memory import PinnedPool
        from tierweave.runtime.parameter_layout import packed_view

        store, backing = self.weight_store(resident=True)
        original = store.entries["gate"].gpu_weight.data_ptr()
        staging = store.stage_weights(self.layout.keys, 0)
        with operation_counts() as counts:
            lease = store.load_weights(staging, self.context)
        self.assertEqual(counts["aten::copy_"], 0)
        self.assertEqual(packed_view(lease.tensors, self.layout).data_ptr(), original)
        staging.release()
        store.release_weights(lease)

        store, backing = self.weight_store()
        with self.assertRaisesRegex(ValueError, "every member"):
            store.configure_retained_weights(("gate",))
        store.configure_retained_weights(self.layout.keys)
        store.pool.prepare("retained_weights", {"float32": 12}, 1)
        store.device_pool = PinnedPool(4096, pin=False)
        store.device_pool.prepare("retained_weights", {"float32": 12}, 1)
        store.slots_configured = True
        retained = store.stage_retained_weights(0)
        with operation_counts() as counts:
            store.load_retained_weights(retained, self.context)
        self.assertEqual(counts["aten::copy_"], 1)
        retained.release()
        staging = store.stage_weights(self.layout.keys, 0)
        lease = store.load_weights(staging, self.context)
        self.torch.testing.assert_close(packed_view(lease.tensors, self.layout), backing)
        with self.assertRaisesRegex(RuntimeError, "active readers"):
            store.release_retained_weights()
        staging.release()
        store.release_weights(lease)
        store.release_retained_weights()
        store.require_drained()

    def test_packed_device_gradient_submission_adds_and_zeros_once(self):
        torch = self.torch
        from tierweave.runtime.parameter_layout import packed_view

        store = self.parameter_store()
        try:
            with operation_counts() as counts:
                store.begin_step(0)
            self.assertEqual(counts["aten::zero_"], 1)
            contribution = torch.arange(12, dtype=torch.bfloat16).view(self.layout.shape)
            with operation_counts() as counts:
                store.accumulate_packed(self.layout, contribution)
            self.assertEqual(counts["aten::add_"], 1)
            torch.testing.assert_close(packed_view({key: store.gradient(key) for key in self.layout.keys}, self.layout),
                                       contribution.float())
            with self.assertRaisesRegex(ValueError, "canonical shape"):
                store.accumulate_packed(self.layout, contribution.permute(1, 2, 0))
            self.assertEqual(store.entries["gate"].master.shape, (2, 3))
        finally:
            store.close()

    def test_cpu_transfer_and_shared_epoch_accumulate_a_family_once(self):
        torch = self.torch
        from tierweave.runtime.parameter_layout import packed_view, split_packed

        class Arena:
            def __init__(self, tensor):
                self.tensor, self.version, self.updates = tensor, -1, []
                self.mutex = RLock()

            def lock(self):
                return self.mutex

            def read_version(self):
                return self.version

            def write_version(self, version):
                self.version = version
                self.updates.append(version)

        store = self.parameter_store(cpu_gradients=True)
        try:
            target = packed_view({key: store.gradient(key) for key in self.layout.keys}, self.layout)
            arena = Arena(target)
            store._gradient_arenas.update({key: arena for key in self.layout.keys})
            store.begin_step(0)
            contribution = torch.arange(12, dtype=torch.bfloat16).view(self.layout.shape)
            for _ in range(2):
                transfer = store.reserve_gradient_transfer(self.layout.keys, 0)
                with operation_counts() as counts:
                    store.copy_gradients_to_cpu(split_packed(contribution, self.layout), transfer, self.context)
                self.assertEqual(counts["aten::copy_"], 1)
                with operation_counts() as counts:
                    store.accumulate_cpu_gradients(transfer)
                self.assertEqual(counts["aten::add_"], 1)
                self.assertTrue(transfer.host.released)
            self.assertEqual(arena.updates, [0])
            torch.testing.assert_close(target, 2 * contribution.float())
            arena.version = 1
            stale = store.reserve_gradient_transfer(self.layout.keys, 0)
            store.copy_gradients_to_cpu(dict.fromkeys(self.layout.keys), stale, self.context)
            with self.assertRaisesRegex(RuntimeError, "stale"):
                store.accumulate_cpu_gradients(stale)
            self.assertTrue(stale.host.released)
            torch.testing.assert_close(target, 2 * contribution.float())
        finally:
            store._gradient_arenas.clear()
            store.close()


if __name__ == "__main__":
    unittest.main()
