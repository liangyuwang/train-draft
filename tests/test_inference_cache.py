"""Paged KV capacity, append transactions and completion-scoped view ownership."""
import importlib.util
import unittest
import gc
import weakref
from types import MappingProxyType
from unittest.mock import Mock, patch

from tierweave.inference.state.cache import PagedKVCache
from tierweave.core.model_state import KVCacheSpec


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
class PagedKVCacheTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.spec = KVCacheSpec("shared.attention", 1, 2)

    def cache(self, specs=None, **options):
        defaults = dict(num_pages=8, page_size=2, max_seq_len=12, dtype=self.torch.float32, device="cpu")
        defaults.update(options)
        cache = PagedKVCache((self.spec,) if specs is None else specs, **defaults)
        self.addCleanup(cache.close)
        return cache

    def reserve(self, cache, ids, length):
        reservation = cache.reserve(ids, length)
        self.addCleanup(lambda: reservation.rollback() if reservation.active else None)
        return reservation

    def append(self, reservation, values, *, phase="prefill"):
        views = reservation.views(phase)
        with self.torch.no_grad():
            for view in views.values():
                key = self.torch.tensor(values, dtype=view.key.dtype).reshape(
                    len(reservation.sequence_ids), reservation.query_length, 1, 1)
                key = key.expand(-1, -1, view.spec.num_heads, view.spec.head_dim).contiguous()
                view.append(key, -key)
        return views

    def test_runtime_allocation_accounts_for_all_specs_and_retires_without_slots(self):
        specs = (self.spec, KVCacheSpec("other.state", 2, 3))
        cache = self.cache(specs, num_pages=3, model_version=7)
        expected = 2 * 3 * 2 * (1 * 2 + 2 * 3) * 4
        self.assertEqual((cache.nbytes, cache.used_pages, cache.num_free_pages), (expected, 0, 3))
        self.assertEqual(cache.model_version, 7)
        with self.assertRaises(AttributeError):
            cache.model_version = 8
        self.assertEqual(cache._storage.pool.active_leases, 1)
        self.assertEqual(cache._storage.pool.reserved_bytes, 0)
        self.assertFalse(cache._storage.pool._slots)
        cache.create("empty")
        cache.close()
        cache.close()
        self.assertEqual((cache.nbytes, cache.used_pages, cache.num_free_pages), (0, 0, 0))
        self.assertEqual(cache._storage.pool.active_leases, 0)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            cache.create("later")

    def test_invalid_geometry_dtype_and_version_fail_before_storage_allocation(self):
        options = [
            *({field: value} for field in ("num_pages", "page_size", "max_seq_len")
              for value in (0, -1, True, 1.5)),
            {"num_pages": 1 << 31}, {"page_size": 1 << 63},
            *({"model_version": value} for value in (-1, True, 0.5)),
            *({"dtype": value} for value in ("float32", None, True, self.torch.int32, self.torch.complex64)),
            {"device": "meta"},
        ]
        for option in options:
            with self.subTest(option=option), patch.object(self.torch, "empty") as allocate:
                with self.assertRaises((ValueError, TypeError)):
                    self.cache(**option)
                allocate.assert_not_called()
        for specs in ((), [self.spec], (object(),), (self.spec, self.spec),
                      (KVCacheSpec("unsupported", 1, 2, "other.state.v1"),)):
            with self.subTest(specs=specs), patch.object(self.torch, "empty") as allocate:
                with self.assertRaises((TypeError, ValueError)):
                    self.cache(specs)
                allocate.assert_not_called()

    def test_disjoint_sequences_and_state_specs_never_alias_slots_or_values(self):
        specs = (self.spec, KVCacheSpec("second.attention", 2, 1))
        cache = self.cache(specs)
        cache.create("a")
        cache.create("b")
        reservation = self.reserve(cache, ("a", "b"), 3)
        views = self.append(reservation, [[1, 2, 3], [11, 12, 13]])
        first, second = views.values()
        self.assertIs(first.batch, second.batch)
        self.assertNotEqual(first.key.data_ptr(), second.key.data_ptr())
        self.assertEqual(first.batch.torch_indices.slot_mapping.unique().numel(), 6)
        with self.torch.no_grad():
            second.append(self.torch.full((2, 3, 2, 1), 99.0), self.torch.full((2, 3, 2, 1), -99.0))
        key, value, valid = first.read()
        self.torch.testing.assert_close(key[:, :, 0, 0], self.torch.tensor([[1., 2., 3.], [11., 12., 13.]]))
        self.torch.testing.assert_close(value, -key)
        self.assertTrue(valid.all().item())
        self.assertTrue((second.read()[0] == 99).all().item())
        self.assertEqual((cache.length("a"), cache.length("b")), (0, 0))
        reservation.commit()
        self.assertEqual((cache.length("a"), cache.length("b"), cache.used_pages), (3, 3, 4))

    def test_different_prefixes_cross_pages_and_commit_entire_batch(self):
        cache = self.cache()
        for sequence_id, values in (("a", [[1, 2, 3]]), ("b", [[10]])):
            cache.create(sequence_id)
            initial = self.reserve(cache, (sequence_id,), len(values[0]))
            self.append(initial, values)
            initial.commit()
        reservation = self.reserve(cache, ("a", "b"), 2)
        views = self.append(reservation, [[4, 5], [11, 12]])
        view = views[self.spec.key]
        self.assertEqual(view.batch.lengths, (3, 1))
        self.assertEqual(reservation.positions.tolist(), [[3, 4], [1, 2]])
        self.assertEqual((cache.length("a"), cache.length("b")), (3, 1))
        key, value, valid = view.read()
        self.torch.testing.assert_close(key[0, :, 0, 0], self.torch.tensor([1., 2., 3., 4., 5.]))
        self.torch.testing.assert_close(key[1, :3, 0, 0], self.torch.tensor([10., 11., 12.]))
        self.torch.testing.assert_close(value, -key)
        self.assertEqual(valid.tolist(), [[True] * 5, [True] * 3 + [False] * 2])
        self.assertEqual(cache.used_pages, 5)
        reservation.commit()
        self.assertEqual((cache.length("a"), cache.length("b")), (5, 3))

    def test_fork_shares_prefix_then_separates_all_writers_in_a_tight_pool(self):
        cache = self.cache((self.spec, KVCacheSpec("other", 2, 1)), num_pages=4)
        cache.create("parent")
        initial = self.reserve(cache, ("parent",), 3)
        old_pages = self.append(initial, [[1, 2, 3]])[self.spec.key].batch.pages[0]
        initial.commit()
        cache.fork("parent", ("a", "b"))
        self.assertEqual(cache.used_pages, 2)
        # Three histories share the full first page. Two extra pages suffice
        # to isolate three writes into the partly filled second page.
        ids = ("a", "parent", "b")
        append = self.reserve(cache, ids, 1)
        views = self.append(append, [[4], [5], [6]], phase="decode")
        for view in views.values():
            pages = view.batch.pages
            self.assertEqual({row[0] for row in pages}, {old_pages[0]})
            self.assertEqual(len({row[1] for row in pages}), 3)
            self.assertIn(old_pages[1], {row[1] for row in pages})
            key, value, _ = view.read()
            self.torch.testing.assert_close(key[:, :, 0, 0], self.torch.tensor(
                [[1., 2., 3., 4.], [1., 2., 3., 5.], [1., 2., 3., 6.]]))
            self.torch.testing.assert_close(value, -key)
        append.commit()
        for seq, used in (("parent", 3), ("b", 2), ("a", 0)):
            cache.release(seq)
            self.assertEqual(cache.used_pages, used)

    def test_fork_rollback_keeps_shared_history_when_parent_is_released(self):
        cache = self.cache(num_pages=3, page_size=4)
        cache.create("parent")
        initial = self.reserve(cache, ("parent",), 3)
        self.append(initial, [[1, 2, 3]])
        initial.commit()
        cache.fork("parent", ("a", "b"))
        # Two writers would need two copies plus two fresh overflow pages.
        with self.assertRaises(MemoryError):
            cache.reserve(("a", "b"), 2)
        failed = self.reserve(cache, ("a",), 2)
        with self.assertRaisesRegex(RuntimeError, "active reservation"):
            cache.fork("a", ("busy",))
        cache.release("parent")
        self.append(failed, [[88, 99]])
        failed.rollback()
        self.assertEqual((cache.length("a"), cache.length("b"), cache.used_pages), (3, 3, 1))
        retry = self.reserve(cache, ("b",), 2)
        cache.release("a")
        # The reservation alone now owns the old page until copy and commit.
        view = self.append(retry, [[4, 5]])[self.spec.key]
        self.assertEqual(view.read()[0][0, :, 0, 0].tolist(), [1, 2, 3, 4, 5])
        retry.commit()
        self.assertEqual(cache.used_pages, 2)
        cache.release("b")
        self.assertEqual(cache.num_free_pages, 3)

    def test_fork_admission_is_atomic_and_aligned_pages_need_no_copy(self):
        cache = self.cache(num_pages=3)
        cache.create("root")
        cache.fork("root", ("parent",))
        cache.release("root")
        initial = self.reserve(cache, ("parent",), 2)
        self.append(initial, [[1, 2]])
        initial.commit()
        for children in ((), ["a"], ("a", "a"), ("a", "parent"), ("a", "")):
            with self.assertRaises(ValueError):
                cache.fork("parent", children)
        with self.assertRaises(KeyError):
            cache.fork("missing", ("a",))
        cache.fork("parent", ("a",))
        cache.fork("a", ("b",))
        cache.release("parent")
        both = self.reserve(cache, ("a", "b"), 1)
        with patch("tierweave.inference.state.cache.copy_kv_tails", side_effect=AssertionError("aligned fork copy")):
            view = self.append(both, [[3], [4]])[self.spec.key]
        self.assertEqual(view.read()[0][:, :, 0, 0].tolist(), [[1, 2, 3], [1, 2, 4]])
        both.commit()
        self.assertEqual(cache.used_pages, 3)

    def test_rollback_preserves_prefix_and_reclaims_only_new_pages(self):
        cache = self.cache(num_pages=3)
        cache.create("a")
        initial = self.reserve(cache, ("a",), 3)
        self.append(initial, [[1, 2, 3]])
        initial.commit()
        failed = self.reserve(cache, ("a",), 2)
        old_view = self.append(failed, [[88, 99]])[self.spec.key]
        self.assertEqual(cache.num_free_pages, 0)
        failed.rollback()
        self.assertEqual((cache.length("a"), cache.used_pages, cache.num_free_pages), (3, 2, 1))
        cache.create("b")
        other = self.reserve(cache, ("b",), 2)
        self.append(other, [[21, 22]])
        other.commit()
        resumed = self.reserve(cache, ("a",), 1)
        view = self.append(resumed, [[4]], phase="decode")[self.spec.key]
        self.torch.testing.assert_close(view.read()[0][0, :, 0, 0], self.torch.tensor([1., 2., 3., 4.]))
        resumed.commit()
        with self.assertRaisesRegex(RuntimeError, "retired"):
            old_view.read()
        cache.release("b")
        self.assertEqual(cache.num_free_pages, 1)

    def test_out_of_memory_and_late_validation_failures_leave_batch_untouched(self):
        cache = self.cache(num_pages=3, max_seq_len=5)
        cache.create("a")
        cache.create("b")
        initial = self.reserve(cache, ("a",), 3)
        self.append(initial, [[1, 2, 3]])
        initial.commit()
        with self.assertRaises(MemoryError):
            cache.reserve(("b", "a"), 2)
        with self.assertRaisesRegex(ValueError, "max_seq_len"):
            cache.reserve(("b", "a"), 3)
        with self.assertRaises(KeyError):
            cache.reserve(("b", "missing"), 1)
        self.assertEqual((cache.length("a"), cache.length("b"), cache.num_free_pages), (3, 0, 1))
        b = self.reserve(cache, ("b",), 2)
        a = self.reserve(cache, ("a",), 1)
        self.append(b, [[10, 11]])
        self.append(a, [[4]])
        b.commit()
        a.commit()
        self.assertEqual((cache.length("a"), cache.length("b")), (4, 2))

    def test_reservation_lifetime_blocks_overlapping_work_and_page_recycling(self):
        cache = self.cache(num_pages=2)
        cache.create("a")
        cache.create("b")
        a = self.reserve(cache, ("a",), 1)
        b = self.reserve(cache, ("b",), 1)
        view = self.append(a, [[1]])[self.spec.key]
        self.append(b, [[2]])
        for action in (lambda: cache.reserve(("a",), 1), lambda: cache.release("a"), cache.close):
            with self.assertRaisesRegex(RuntimeError, "active reservation"):
                action()
        a.commit()
        cache.release("a")
        cache.create("a")
        reused = self.reserve(cache, ("a",), 1)
        self.append(reused, [[9]])
        with self.assertRaisesRegex(RuntimeError, "retired"):
            view.read()
        with self.torch.no_grad(), self.assertRaisesRegex(RuntimeError, "retired"):
            view.append(self.torch.ones(1, 1, 1, 2), self.torch.ones(1, 1, 1, 2))
        for action in (a.commit, a.rollback, lambda: a.views("prefill"), lambda: a.positions):
            with self.assertRaisesRegex(RuntimeError, "retired"):
                action()
        reused.rollback()
        b.rollback()
        self.assertEqual(cache.num_free_pages, 2)
        cache.close()

    def test_metadata_is_lazy_and_shared_only_inside_one_invocation(self):
        cache = self.cache()
        cache.create("a")
        with patch.object(self.torch, "tensor", side_effect=AssertionError("metadata created before worker")):
            reservation = self.reserve(cache, ("a",), 1)
        with self.assertRaisesRegex(RuntimeError, "runtime worker"):
            _ = reservation.positions
        views = reservation.views("decode")
        self.assertIs(views, reservation.views("decode"))
        self.assertEqual(reservation.positions.tolist(), [[0]])
        with self.assertRaises(TypeError):
            views["new"] = views[self.spec.key]
        with self.assertRaises(ValueError):
            reservation.views("prefill")
        self.append(reservation, [[1]], phase="decode")
        views[self.spec.key].validate()
        old_prepared = reservation.batch.prepared
        reservation.commit()
        following = self.reserve(cache, ("a",), 1)
        following.views("decode")
        self.assertIsNot(following.batch.prepared, old_prepared)
        self.assertFalse(following.batch.prepared)
        self.assertEqual(following.positions.tolist(), [[1]])

    def test_only_live_canonical_views_recognized_by_their_cache(self):
        cache, other = self.cache(), self.cache()
        cache.create("a")
        cache.create("b")
        other.create("a")
        first, second = self.reserve(cache, ("a",), 1), self.reserve(cache, ("b",), 1)
        foreign = self.reserve(other, ("a",), 1)
        views, second_views, foreign_views = first.views("decode"), second.views("decode"), foreign.views("decode")
        self.assertIs(cache.prepared_batch(views), first.batch)
        self.assertIs(cache.prepared_batch(second_views), second.batch)
        self.assertIsNone(cache.prepared_batch(foreign_views))
        self.assertIsNone(other.prepared_batch(views))
        self.assertIsNone(cache.prepared_batch(MappingProxyType(dict(views))))
        self.assertIsNone(cache.prepared_batch({self.spec.key: object()}))

        class CustomMapping(dict):
            def get(self, *args):
                raise AssertionError("Graph admission must not inspect caller mappings")

        self.assertIsNone(cache.prepared_batch(MappingProxyType(CustomMapping(views))))
        view = views[self.spec.key]
        with self.assertRaises(AttributeError):
            view.spec = KVCacheSpec("changed", 1, 2)
        with self.assertRaises(AttributeError):
            view.attention = lambda *args: None
        first.commit()
        self.assertIsNone(cache.prepared_batch(views))
        self.assertIs(cache.prepared_batch(second_views), second.batch)
        second.rollback()
        self.assertIsNone(cache.prepared_batch(second_views))

    def test_views_prepare_dense_indices_before_model_work_for_mixed_and_unknown_backends(self):
        specs = (self.spec, KVCacheSpec("other", 1, 2))
        custom = Mock(spec=("prepare_cache", "close", "run"))
        native = Mock(spec=("prepare_cache", "close", "run", "requires_torch_indices"))
        native.requires_torch_indices = False
        for mode, backends in (("torch", {}), ("mixed", {self.spec.key: native}),
                               ("custom", {spec.key: custom for spec in specs})):
            with self.subTest(mode=mode):
                cache = self.cache(specs, backends=backends)
                cache.create("a")
                reservation = self.reserve(cache, ("a",), 1)
                with patch.object(self.torch, "arange", side_effect=MemoryError("dense indices")):
                    with self.assertRaisesRegex(MemoryError, "dense indices"):
                        reservation.views("decode")
                # A failed worker preparation has not published a partial batch.
                with self.assertRaisesRegex(RuntimeError, "runtime worker"):
                    _ = reservation.batch
                view = reservation.views("decode")[self.spec.key]
                with patch.object(self.torch, "arange", side_effect=AssertionError("late allocation")):
                    view.read()
                reservation.rollback()

        cache = self.cache(specs, backends={spec.key: native for spec in specs})
        cache.create("a")
        reservation = self.reserve(cache, ("a",), 1)
        with patch.object(self.torch, "arange", side_effect=AssertionError("unused dense metadata")):
            views = reservation.views("decode")
            self.assertIs(views[self.spec.key].batch, views["other"].batch)
            self.assertEqual(reservation.positions.tolist(), [[0]])

    def test_invalid_sequence_and_append_inputs_preserve_capacity(self):
        cache = self.cache()
        for sequence_id in ("", " padded", 1, None):
            with self.subTest(sequence_id=sequence_id), self.assertRaises(ValueError):
                cache.create(sequence_id)
        cache.create("a")
        with self.assertRaisesRegex(ValueError, "exists"):
            cache.create("a")
        for ids, length in (((), 1), (("a", "a"), 1), (["a"], 1), (("a",), True),
                            (("a",), 0), (("a",), -1), (("a",), 1.5)):
            with self.subTest(ids=ids, length=length), self.assertRaises(ValueError):
                cache.reserve(ids, length)
        self.assertEqual((cache.length("a"), cache.used_pages), (0, 0))

        reservation = self.reserve(cache, ("a",), 2)
        for phase in ("training", "decode"):
            with self.subTest(phase=phase), self.assertRaises((ValueError, TypeError)):
                reservation.views(phase)
        reservation.rollback()
        self.assertEqual((cache.length("a"), cache.used_pages), (0, 0))

    def test_metadata_mutation_is_rejected_and_geometry_is_prepared_once(self):
        cache = self.cache()
        cache.create("a")
        reservation = self.reserve(cache, ("a",), 2)
        with self.torch.inference_mode():
            view = self.append(reservation, [[1, 2]])[self.spec.key]
        with patch.object(self.torch, "tensor", side_effect=AssertionError("rebuild lengths")), \
                patch.object(self.torch, "arange", side_effect=AssertionError("rebuild read geometry")):
            view.read()
            view.read()
        view.batch.torch_indices.slot_mapping.add_(1)
        with self.assertRaisesRegex(RuntimeError, "metadata was mutated"):
            view.read()
        with self.torch.no_grad(), self.assertRaisesRegex(RuntimeError, "metadata was mutated"):
            view.append(self.torch.zeros(1, 2, 1, 2), self.torch.zeros(1, 2, 1, 2))
        reservation.rollback()

    def test_retired_view_does_not_retain_page_tensor_allocation(self):
        cache = self.cache()
        cache.create("a")
        reservation = self.reserve(cache, ("a",), 1)
        view = self.append(reservation, [[1]])[self.spec.key]
        key, value = weakref.ref(view.key), weakref.ref(view.value)
        reservation.commit()
        cache.close()
        gc.collect()
        self.assertIsNone(key())
        self.assertIsNone(value())
        with self.assertRaisesRegex(RuntimeError, "retired"):
            _ = view.key

    def test_retired_view_does_not_keep_dropped_cache_owner_alive(self):
        cache = PagedKVCache((self.spec,), num_pages=2, page_size=2, max_seq_len=4,
                              dtype=self.torch.float32, device="cpu")
        cache.create("a")
        reservation = cache.reserve(("a",), 1)
        view = self.append(reservation, [[1]])[self.spec.key]
        owner, key = weakref.ref(cache), weakref.ref(view.key)
        reservation.commit()
        del reservation, cache
        gc.collect()
        self.assertIsNone(owner())
        self.assertIsNone(key())
        with self.assertRaisesRegex(RuntimeError, "retired"):
            view.read()

    def test_storage_created_under_inference_mode_allows_later_no_grad_writes(self):
        with self.torch.inference_mode():
            cache = self.cache()
        cache.create("a")
        reservation = self.reserve(cache, ("a",), 1)
        view = self.append(reservation, [[7]])[self.spec.key]
        self.assertEqual(view.read()[0][0, 0, 0, 0].item(), 7)
        reservation.commit()


if __name__ == "__main__":
    unittest.main()
