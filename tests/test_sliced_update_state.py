"""Reject stale optimizer work even if the transfer was valid when issued."""
from contextlib import ExitStack, closing
from copy import copy
from dataclasses import replace
import importlib.util
import unittest

from tierweave.core import GroupSpec, TaskContext
from tierweave.training import OptimizerConfig, ParameterLayoutSpec, ParameterSpec, ParameterStore
from tierweave.training.planning import plan_bucket_layout


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class SlicedUpdateStateTests(unittest.TestCase):
    def store(self, master="device", **options):
        import torch

        fields = dict(dtype="float32", master_weight_residency=master, optimizer_state_residency="cpu")
        param = ParameterLayoutSpec("w", (5,), 0, "copies", owner_rank=1,
                                    state_names=("first_moment", "second_moment"), **fields)
        layout = plan_bucket_layout((param,), (GroupSpec("copies", "replica", (0, 1)),), rank_stages={0: 0, 1: 0})
        spec = ParameterSpec("w", optimizer=OptimizerConfig(kind="adamw", lr=.01), **fields)
        store = ParameterStore.from_plan(layout, {"w": spec}, {"w": torch.arange(5, dtype=torch.float32)},
                                         device="cpu", optimizer_partition="sliced", **options)
        store.configure_slots(1, 1, invocation_keys=(("w",),))
        store.begin_step(0)
        store.gradient("w").fill_(1)
        return store

    def test_dual_cpu_requires_eager_before_allocation(self):
        with self.assertRaisesRegex(ValueError, "eager AdamW"):
            self.store("cpu", optimizer_compile_options={"backend": "eager"})

    def test_transfer_is_bound_to_the_original_store_route_and_moment_region(self):
        import torch

        ctx = TaskContext("stage", {}, None)
        with closing(self.store()) as store, closing(self.store()) as other, ExitStack() as cleanup:
            entry = store.entries["w"]
            original = entry.spec
            first = entry.optimizer_state["first_moment"]
            master = entry.master.clone()
            packet = store.stage_sliced_update(1., 0, ctx)
            cleanup.callback(packet.discard)
            self.assertEqual(store.pool.active_leases, 1)
            with self.assertRaises(RuntimeError):
                store.load_sliced_update(copy(packet), ctx)
            with self.assertRaises(RuntimeError):
                other.load_sliced_update(packet, ctx)
            entry.spec = replace(original, optimizer_state_residency="device")
            with self.assertRaisesRegex(ValueError, "placement"):
                store.load_sliced_update(packet, ctx)
            entry.spec = original
            entry.optimizer_state["first_moment"] = first.clone()
            with self.assertRaisesRegex(ValueError, "storage"):
                store.load_sliced_update(packet, ctx)
            entry.optimizer_state["first_moment"] = first
            self.assertEqual(entry.optimizer_step, 0)
            torch.testing.assert_close(entry.master, master, rtol=0, atol=0)
            cleanup.close()
            self.assertEqual(store.pool.active_leases, 0)
            with self.assertRaises(RuntimeError):
                store.load_sliced_update(packet, ctx)

    def test_aborted_mixed_update_retires_after_drain_and_cannot_be_saved(self):
        from tierweave.runtime import TorchBackend

        with closing(self.store()) as store:
            with TorchBackend("cpu") as backend:
                ctx = TaskContext("compute", {}, backend)
                packet = store.stage_sliced_update(1., 0, ctx)
                store.load_sliced_update(packet, ctx)
                store.compute_sliced_update(packet, ctx)
                # The new master exists but the moments have not returned.
                self.assertEqual(store.pool.active_leases, 1)
            self.assertEqual(store.pool.active_leases, 0)
            with self.assertRaisesRegex(RuntimeError, "inconsistent sliced optimizer epochs"):
                store.state_dict()
