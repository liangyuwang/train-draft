"""Source-version leases protect unlocked staging copies without a tensor install."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.core import TaskContext
from tierweave.runtime.memory import PinnedPool
from tierweave.runtime.weights import Residency, WeightEntry, WeightSpec, WeightStore
from tierweave.training.state.store import HostUpdate, ParameterEntry, ParameterSpec, ParameterStore

from test_staging_pool_concurrency import _CopyGate
from test_temporary_optimizer_buffers import Tensor, TrackedTorch


class WeightStagingConcurrencyTests(unittest.TestCase):
    def setUp(self):
        torch = TrackedTorch()
        torch.device = lambda name: (name if isinstance(name, SimpleNamespace)
                                      else SimpleNamespace(type=str(name), index=None))
        torch.get_rng_state = Mock(side_effect=AssertionError("Staging must not snapshot RNG"))
        torch.set_rng_state = Mock(side_effect=AssertionError("Staging must not restore RNG"))
        torch.random = SimpleNamespace(fork_rng=Mock(side_effect=AssertionError("Staging must not fork RNG")))
        torch.no_grad = nullcontext
        torch.Tensor = Tensor
        original_copy = Tensor.copy_

        def copy(destination, source, **kwargs):
            action = getattr(source, "copy_action", None)
            if action is not None:
                action()
            return original_copy(destination, source)

        for replacement in (patch.dict("sys.modules", {"torch": torch}),
                            patch.object(Tensor, "copy_", copy),
                            patch.object(Tensor, "is_floating_point", lambda self: True, create=True)):
            replacement.start()
            self.addCleanup(replacement.stop)

    def tensor(self, action=None):
        tensor = Tensor(4, "torch.float32")
        tensor.copy_action = action
        return tensor

    def store(self, *, training=False, retained=()):
        store = (ParameterStore if training else WeightStore)("cpu", max_pinned_bytes=256)
        weights = store.weights if training else store
        for key in ("a", "b"):
            spec = WeightSpec(key, residency=Residency.STREAMED, dtype="float32")
            entry = WeightEntry(spec, self.tensor())
            weights.entries[key] = entry
            if training:
                parameter = ParameterSpec(key, residency=Residency.STREAMED, dtype="float32")
                store.entries[key] = ParameterEntry(parameter, entry, self.tensor(), self.tensor())
        weights.configure_retained_weights(retained)
        weights.pool.prepare("weights", {"float32": 8}, 2)
        weights.device_pool = PinnedPool(256, pin=False)
        weights.device_pool.prepare("weights", {"float32": 8}, 2)
        if retained:
            capacity = {"float32": 4 * len(retained)}
            weights.pool.prepare("retained_weights", capacity, 1)
            weights.device_pool.prepare("retained_weights", capacity, 1)
        weights.slots_configured = True
        return store, weights

    def assert_concurrent(self, weights, calls):
        gates = [_CopyGate(), _CopyGate()]
        for key, gate in zip(("a", "b"), gates):
            weights.entries[key].backing.copy_action = gate
        with ThreadPoolExecutor(max_workers=2) as workers:
            futures = []
            try:
                for call, gate in zip(calls, gates):
                    futures.append(workers.submit(call))
                    self.assertTrue(gate.entered.wait(3), "Store lock serialized independent copies")
                self.assertEqual([entry.active_leases for entry in weights.entries.values()], [1, 1])
            finally:
                for gate in gates:
                    gate.resume.set()
                for future in futures:
                    future.result(timeout=3).release()
        self.assertEqual([entry.active_leases for entry in weights.entries.values()], [0, 0])
        weights.require_drained()

    def test_weight_and_training_staging_allow_independent_copies(self):
        for training in (False, True):
            with self.subTest(training=training):
                store, weights = self.store(training=training)
                self.assert_concurrent(weights, [lambda: store.stage_weights(("a",), 0),
                                                 lambda: store.stage_weights(("b",), 0)])

    def test_retained_copy_does_not_hold_store_or_training_lock(self):
        for training in (False, True):
            with self.subTest(training=training):
                store, weights = self.store(training=training, retained=("a",))
                self.assert_concurrent(weights, [lambda: store.stage_retained_weights(0),
                                                 lambda: store.stage_weights(("b",), 0)])

    def test_mixed_prefetch_does_not_create_a_false_reader_of_the_retained_cache(self):
        for training in (False, True):
            with self.subTest(training=training):
                store, weights = self.store(training=training, retained=("a",))
                gate = _CopyGate()
                weights.entries["b"].backing.copy_action = gate

                def load_cache():
                    retained = store.stage_retained_weights(0)
                    try:
                        store.load_retained_weights(retained, TaskContext("cache", {}, None))
                    finally:
                        retained.release()

                with ThreadPoolExecutor(max_workers=2) as workers:
                    future = workers.submit(store.stage_weights, ("a", "b"), 0)
                    try:
                        self.assertTrue(gate.entered.wait(3))
                        self.assertEqual(weights.entries["a"].active_leases, 0)
                        self.assertEqual(weights.entries["b"].active_leases, 1)
                        workers.submit(load_cache).result(timeout=3)
                        self.assertIsNotNone(weights._retained_buffers)
                    finally:
                        gate.resume.set()
                        future.result(timeout=3).release()
                        store.release_retained_weights()
                weights.require_drained()

    def test_resident_keys_do_not_receive_cpu_source_leases(self):
        _, weights = self.store()
        weights.entries["a"].spec = WeightSpec("a", residency=Residency.RESIDENT, dtype="float32")
        weights.entries["a"].active_leases = 2
        read = weights.prepare_weight_staging(("a", "b"), 0)
        self.assertEqual([entry.active_leases for entry in weights.entries.values()], [2, 1])
        self.assertEqual(tuple(read.templates), ("b",))
        staged = read.copy()
        self.assertEqual(staged.keys, ("a", "b"))
        self.assertEqual([entry.active_leases for entry in weights.entries.values()], [2, 0])
        staged.release()

    def test_blocked_copy_rejects_publication_restore_and_master_update_without_blocking(self):
        for retained in (False, True):
            with self.subTest(retained=retained):
                store, weights = self.store(training=True, retained=("a",) if retained else ())
                gate = _CopyGate()
                weights.entries["a"].backing.copy_action = gate
                stage = (lambda: store.stage_retained_weights(0)) if retained else (
                    lambda: store.stage_weights(("a",), 0))

                def try_writers():
                    with self.assertRaisesRegex(RuntimeError, "readers"):
                        weights.prepare_publication("a", self.tensor(), 1)
                    with self.assertRaisesRegex(RuntimeError, "drained"):
                        weights.restore("a", self.tensor(), 0)
                    update = HostUpdate("a", 0, 1, SimpleNamespace(released=False))._for_target(store, "a")
                    with self.assertRaisesRegex(RuntimeError, "old-version leases"):
                        store.apply_update(update)
                    self.assertEqual(store.entries["a"].master_version, 0)
                    self.assertEqual(store.entries["a"].optimizer_step, 0)
                    self.assertIsNone(weights.entries["a"].pending_version)

                with ThreadPoolExecutor(max_workers=2) as workers:
                    future = workers.submit(stage)
                    try:
                        self.assertTrue(gate.entered.wait(3))
                        workers.submit(try_writers).result(timeout=3)
                        self.assertEqual(weights.entries["a"].active_leases, 1)
                    finally:
                        gate.resume.set()
                        future.result(timeout=3).release()
                weights.require_drained()

    def test_reserved_source_blocks_restore_before_pool_allocation_and_is_one_shot(self):
        _, weights = self.store()
        read = weights.prepare_weight_staging(("a", "a", "b"), 0)
        with self.assertRaisesRegex(RuntimeError, "owner"):
            copy(read).copy()
        self.assertEqual(read.keys, ("a", "b"))
        self.assertEqual(weights.pool.active_leases, 0)
        self.assertEqual([entry.active_leases for entry in weights.entries.values()], [1, 1])
        with self.assertRaisesRegex(RuntimeError, "drained"):
            weights.restore("a", self.tensor(), 0)
        staged = read.copy()
        self.assertEqual([entry.active_leases for entry in weights.entries.values()], [0, 0])
        with self.assertRaisesRegex(RuntimeError, "only be consumed once"):
            read.copy()
        self.assertEqual([entry.active_leases for entry in weights.entries.values()], [0, 0])
        staged.release()

    def test_success_and_failure_preserve_preexisting_reader_counts(self):
        for failure in (False, True):
            with self.subTest(failure=failure):
                store, weights = self.store(training=True)
                weights.entries["a"].active_leases = 2
                weights.entries["a"].backing.fail_copy = failure
                read = weights.prepare_weight_staging(("a",), 0)
                self.assertEqual(weights.entries["a"].active_leases, 3)
                if failure:
                    with self.assertRaisesRegex(RuntimeError, "Copy failed"):
                        read.copy()
                else:
                    read.copy().release()
                self.assertEqual(store.entries["a"].active_leases, 2)
                self.assertEqual(weights.pool.active_leases, 0)
                with self.assertRaisesRegex(RuntimeError, "only be consumed once"):
                    read.copy()
                self.assertEqual(store.entries["a"].active_leases, 2)

    def test_retained_copy_failure_releases_every_source_and_slot(self):
        store, weights = self.store(training=True, retained=("a", "b"))
        weights.entries["b"].backing.fail_copy = True
        with self.assertRaisesRegex(RuntimeError, "Copy failed"):
            store.stage_retained_weights(0)
        weights.require_drained()
        weights.entries["b"].backing.fail_copy = False
        store.stage_retained_weights(0).release()
        weights.require_drained()

    def test_later_invalid_source_never_partially_reserves_the_batch(self):
        for retained in (False, True):
            for invalid in ("version", "pending", "missing"):
                with self.subTest(retained=retained, invalid=invalid):
                    store, weights = self.store(retained=("a", "b") if retained else ())
                    if invalid == "version":
                        weights.entries["b"].backing_version = 1
                    elif invalid == "pending":
                        weights.entries["b"].pending_version = 1
                    else:
                        del weights.entries["b"]
                    with self.assertRaises((RuntimeError, KeyError)):
                        if retained:
                            store.stage_retained_weights(0)
                        else:
                            store.stage_weights(("a", "b"), 0)
                    self.assertTrue(all(entry.active_leases == 0 for entry in weights.entries.values()))
                    self.assertEqual(weights.pool.active_leases, 0)

    def test_foreign_staging_rejected_before_reader_or_device_slot_acquisition(self):
        for retained in (False, True):
            with self.subTest(retained=retained):
                first, second = (self.store(training=True, retained=("a",) if retained else ())[0]
                                 for _ in range(2))
                staged = first.stage_retained_weights(0) if retained else first.stage_weights(("a",), 0)
                load = second.load_retained_weights if retained else second.load_weights
                ctx = TaskContext("load", {}, None)
                with self.assertRaisesRegex(RuntimeError, "owner"):
                    load(staged, ctx)
                second.weights.require_drained()
                self.assertFalse(ctx.retained)
                self.assertFalse(staged.host.released)
                if retained:
                    first.load_retained_weights(staged, ctx)
                    first.release_retained_weights()
                else:
                    first.release_weights(first.load_weights(staged, ctx))
                staged.release()
                first.weights.require_drained()

    def test_normal_staging_cannot_install_an_empty_retained_cache(self):
        store, weights = self.store(training=True, retained=("a",))
        staged = store.stage_weights(("a",), 0)
        ctx = TaskContext("load", {}, None)
        with self.assertRaisesRegex(RuntimeError, "Retained staging"):
            store.load_retained_weights(staged, ctx)
        self.assertFalse(ctx.retained)
        self.assertEqual(weights.device_pool.active_leases, 0)
        staged.release()
        retained = store.stage_retained_weights(0)
        store.load_retained_weights(retained, ctx)
        retained.release()
        store.release_retained_weights()
        weights.require_drained()

    def test_training_master_version_check_precedes_any_source_reservation(self):
        for retained in (False, True):
            with self.subTest(retained=retained):
                store, weights = self.store(training=True, retained=("a", "b") if retained else ())
                store.entries["b"].master_version = 1
                with self.assertRaisesRegex(RuntimeError, "publication is pending"):
                    if retained:
                        store.stage_retained_weights(0)
                    else:
                        store.stage_weights(("a", "b"), 0)
                weights.require_drained()
                store.entries["b"].master = None  # Nonowners have no authoritative master to validate.
                staged = store.stage_retained_weights(0) if retained else store.stage_weights(("a", "b"), 0)
                staged.release()
                weights.require_drained()

    def test_publication_after_copy_invalidates_later_member_before_device_allocation(self):
        _, weights = self.store()
        staged = weights.stage_weights(("a", "b"), 0)
        weights.prepare_publication("b", self.tensor(), 1)
        weights.commit_local_publication("b", 1)
        with self.assertRaisesRegex(RuntimeError, "changed while staging b"):
            weights.load_weights(staged, TaskContext("load", {}, None))
        self.assertEqual(weights.device_pool.active_leases, 0)
        self.assertEqual(weights.device_pool.used_bytes, 0)
        self.assertEqual([entry.active_leases for entry in weights.entries.values()], [0, 0])
        staged.release()
        weights.require_drained()


if __name__ == "__main__":
    unittest.main()
