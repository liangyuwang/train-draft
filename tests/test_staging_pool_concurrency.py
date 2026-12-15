"""CPU staging copies own bounded leases without serializing independent workers."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
from threading import Event
import unittest
from unittest.mock import patch

from tierweave.runtime.memory import PinnedPool

from test_temporary_optimizer_buffers import Tensor, TrackedTorch


class _CopyGate:
    def __init__(self):
        self.entered = Event()
        self.resume = Event()

    def __call__(self):
        self.entered.set()
        if not self.resume.wait(10):
            raise AssertionError("Test did not release the blocked copy")


class _CopyInterrupted(BaseException):
    pass


class StagingPoolConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.torch = TrackedTorch()
        modules = patch.dict("sys.modules", {"torch": self.torch})
        modules.start()
        self.addCleanup(modules.stop)
        original_copy = Tensor.copy_

        def copy(destination, source):
            action = getattr(source, "copy_action", None)
            if action is not None:
                action()
            return original_copy(destination, source)

        copies = patch.object(Tensor, "copy_", copy)
        copies.start()
        self.addCleanup(copies.stop)

    def template(self, action=None, size=4):
        tensor = Tensor(size, "torch.float32")
        tensor.copy_action = action
        return tensor

    def pool(self, mode, count=2):
        pool = PinnedPool(16 * count, pin=False)
        group = None if mode == "dynamic" else "weights"
        if group is not None:
            pool.prepare(group, {"float32": 4}, count, persistent=mode == "persistent")
        return pool, group

    def test_independent_copies_run_together_and_are_already_accounted(self):
        for mode in ("dynamic", "persistent", "temporary"):
            with self.subTest(mode=mode):
                pool, group = self.pool(mode)
                gates = [_CopyGate(), _CopyGate()]
                with ThreadPoolExecutor(max_workers=2) as workers:
                    futures = []
                    try:
                        for gate in gates:
                            futures.append(workers.submit(
                                pool.allocate, {"weight": self.template(gate)}, copy=True, group=group))
                            self.assertTrue(gate.entered.wait(3), "Independent copy waited for the pool lock")
                        self.assertEqual((pool.used_bytes, pool.active_leases, pool.allocated_bytes),
                                         (32, 2, 32))
                        self.assertEqual(pool.peak_bytes, 32)
                    finally:
                        for gate in gates:
                            gate.resume.set()
                        for future in futures:
                            future.result(timeout=3).release()
                self.assertEqual((pool.used_bytes, pool.active_leases), (0, 0))
                self.assertEqual(pool.allocated_bytes, 32 if mode == "persistent" else 0)

    def test_pending_copy_prevents_slot_reuse_or_budget_oversubscription(self):
        for mode in ("dynamic", "persistent", "temporary"):
            with self.subTest(mode=mode):
                pool, group = self.pool(mode, count=1)
                gate = _CopyGate()
                with ThreadPoolExecutor(max_workers=2) as workers:
                    future = workers.submit(pool.allocate, {"weight": self.template(gate)},
                                            copy=True, group=group)
                    try:
                        self.assertTrue(gate.entered.wait(3))
                        competing = workers.submit(pool.allocate, {"weight": self.template()}, group=group)
                        with self.assertRaises(MemoryError):
                            competing.result(timeout=3)
                        self.assertEqual((pool.used_bytes, pool.active_leases), (16, 1))
                    finally:
                        gate.resume.set()
                        batch = future.result(timeout=3)
                        batch.release()
                replacement = pool.allocate({"weight": self.template()}, group=group)
                if group is not None:
                    self.assertEqual(replacement.generation, batch.generation + 1)
                batch.release()  # The old lease cannot release its replacement.
                self.assertEqual(pool.active_leases, 1)
                replacement.release()

    def test_only_original_lease_can_release_or_access_pool_views(self):
        for mode in ("dynamic", "persistent", "temporary"):
            with self.subTest(mode=mode):
                pool, group = self.pool(mode, count=1)
                other, _ = self.pool(mode, count=1)
                batch = pool.allocate({"weight": self.template()}, group=group)
                foreign = other.allocate({"weight": self.template()}, group=group)
                for invalid in (copy(batch), replace(batch)):
                    with self.assertRaisesRegex(RuntimeError, "owner"):
                        invalid.release()
                    with self.assertRaisesRegex(RuntimeError, "owner"):
                        pool.cached_views(invalid, "view", self.fail)
                with self.assertRaisesRegex(RuntimeError, "owner"):
                    pool.cached_views(foreign, "view", self.fail)
                self.assertEqual((pool.used_bytes, pool.active_leases, pool.allocated_bytes), (16, 1, 16))
                self.assertIn("weight", batch.tensors)
                with self.assertRaises(MemoryError):
                    pool.allocate({"weight": self.template()}, group=group)
                batch.release()
                batch.release()
                with self.assertRaisesRegex(RuntimeError, "Stale"):
                    pool.cached_views(batch, "view", self.fail)
                self.assertEqual((pool.used_bytes, pool.active_leases), (0, 0))
                self.assertEqual(pool.allocated_bytes, 16 if mode == "persistent" else 0)
                foreign.release()

    def test_partial_copy_failure_releases_only_its_own_reservation(self):
        for mode in ("dynamic", "persistent", "temporary"):
            for exception in (RuntimeError, _CopyInterrupted):
                with self.subTest(mode=mode, exception=exception):
                    pool, group = self.pool(mode)
                    held = pool.allocate({"held": self.template()}, group=group)
                    copied = []

                    def fail():
                        raise exception("interrupted copy")

                    with self.assertRaisesRegex(exception, "interrupted copy"):
                        pool.allocate({"first": self.template(lambda: copied.append(True), size=2),
                                       "second": self.template(fail, size=2)}, copy=True, group=group)
                    self.assertEqual(copied, [True])
                    self.assertEqual((pool.used_bytes, pool.active_leases), (16, 1))
                    self.assertEqual(pool.allocated_bytes, 32 if mode == "persistent" else 16)
                    replacement = pool.allocate({"replacement": self.template()}, group=group)
                    replacement.release()
                    held.release()
                    self.assertEqual((pool.used_bytes, pool.active_leases), (0, 0))
                    self.assertEqual(pool.allocated_bytes, 32 if mode == "persistent" else 0)

    def test_cpu_copy_validation_leaves_no_lease_or_allocation(self):
        pool, group = self.pool("temporary")
        with self.assertRaisesRegex(ValueError, "completed CPU tensor"):
            pool.allocate({"device": Tensor(4, "torch.float32", device="cuda")},
                          copy=True, group=group)
        self.assertEqual((pool.used_bytes, pool.active_leases, pool.allocated_bytes), (0, 0, 0))
        pool.allocate({"cpu": self.template()}, copy=True, group=group).release()


if __name__ == "__main__":
    unittest.main()
