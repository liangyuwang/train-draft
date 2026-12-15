"""Optimizer and gradient transfers stay with their issuing store and target."""
from copy import copy
from dataclasses import replace
import importlib.util
import unittest

from tierweave.core import TaskContext
from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class UpdateOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.ctx = TaskContext("update", {}, None)

    def store(self, **placement):
        import torch

        store = ParameterStore("cpu", max_pinned_bytes=4096)
        self.addCleanup(store.close)
        config = OptimizerConfig(kind="adamw", lr=.1, weight_decay=0.)
        for key in ("a", "b"):
            store.register(ParameterSpec(key, optimizer=config, dtype="float32", **placement), torch.ones(1))
        store.begin_step(0)
        store.gradient("a").fill_(1.)
        store.gradient("b").fill_(-1.)
        return store

    def assert_unchanged(self, store, key="a"):
        entry = store.entries[key]
        self.assertEqual((entry.master.item(), entry.master_version, entry.optimizer_step), (1., 0, 0))
        self.assertEqual(entry.optimizer_state["first_moment"].item(), 0.)
        self.assertIsNone(entry.weight.pending_version)

    def test_bucket_cannot_be_retargeted_or_crossed_with_single_parameter_path(self):
        store, other = self.store(), self.store()
        # Disjoint compact branches of one bucket can share its id.
        sibling = replace(store.buckets["b"], id="a")
        stage = store.stage_optimizer_bucket("a")
        self.assertRaises(RuntimeError, other.load_optimizer_bucket, stage, self.ctx)
        self.assertRaises(RuntimeError, store.load_optimizer, stage, self.ctx)
        loaded = store.load_optimizer_bucket(stage, self.ctx)
        stage.release()
        self.assertRaises(RuntimeError, store.compute_bucket_update, sibling, loaded, self.ctx)
        candidate = store.compute_bucket_update("a", loaded, self.ctx)
        self.assertRaises(RuntimeError, other.copy_bucket_update_to_cpu, candidate, self.ctx)
        packet = store.copy_bucket_update_to_cpu(candidate, self.ctx)
        self.assertRaises(RuntimeError, store.release_bucket_update, candidate, copy(loaded))
        store.release_bucket_update(candidate, loaded)
        for wrong in (sibling, store.buckets["b"]):
            self.assertRaises(RuntimeError, store.apply_bucket_update, packet, bucket=wrong)
        self.assertRaises(RuntimeError, store.apply_update, packet)
        self.assertRaises(RuntimeError, other.apply_bucket_update, packet, commit=False)
        self.assertRaises(RuntimeError, store.apply_bucket_update, copy(packet))
        self.assert_unchanged(store, "b")
        self.assertFalse(packet.host.released)
        store.apply_bucket_update(packet, bucket=replace(store.buckets["a"]))
        self.assertAlmostEqual(store.entries["a"].master.item(), .9)
        self.assertEqual(store.pool.active_leases, 0)

    def test_single_parameter_cannot_change_store_or_key(self):
        store, other = self.store(), self.store()
        stage = store.stage_optimizer("a")
        loaded = store.load_optimizer(stage, self.ctx)
        stage.release()
        self.assertRaises(RuntimeError, other.compute_update, "a", loaded, self.ctx)
        candidate = store.compute_update("a", loaded, self.ctx)
        packet = store.copy_update_to_cpu(candidate, self.ctx)
        store.release_bucket_update(candidate, loaded)
        self.assertRaises(RuntimeError, other.apply_update, packet)
        self.assertRaises(RuntimeError, store.apply_bucket_update, packet)
        packet.key = "b"
        self.assertRaises(RuntimeError, store.apply_update, packet)
        self.assert_unchanged(other)
        self.assert_unchanged(store, "b")
        packet.key = "a"
        store.apply_update(packet)
        self.assertAlmostEqual(store.entries["a"].master.item(), .9)

    def test_cpu_candidate_without_transfer_buffers_still_has_an_owner(self):
        store, other = (self.store(gradient_residency="cpu") for _ in range(2))
        packet = store.prepare_cpu_update("a")
        self.assertIsNone(packet.host_input)
        self.assertRaises(RuntimeError, other.apply_cpu_update, packet)
        self.assertRaises(RuntimeError, store.apply_cpu_update, packet, bucket=store.buckets["b"])
        self.assertRaises(RuntimeError, copy(packet).discard)
        self.assert_unchanged(other)
        store.apply_cpu_update(packet)
        self.assertAlmostEqual(store.entries["a"].master.item(), .9)

    def test_component_update_checks_both_commits(self):
        store, other = (self.store(optimizer_state_residency="device") for _ in range(2))
        packet = store.stage_component_update("a")
        store.load_component_update(packet, self.ctx)
        store.compute_component_update(packet, self.ctx)
        self.assertRaises(RuntimeError, other.commit_component_device, packet, self.ctx)
        store.commit_component_device(packet, self.ctx)
        store.copy_component_update(packet, self.ctx)
        self.assertRaises(RuntimeError, other.apply_component_update, packet)
        self.assert_unchanged(other)
        store.apply_component_update(packet)
        self.assertAlmostEqual(store.entries["a"].master.item(), .9)

    def test_foreign_gradient_is_rejected_before_copy_and_before_accumulation(self):
        store, other = (self.store(gradient_residency="cpu") for _ in range(2))
        transfer = store.reserve_gradient_transfer(("a",), 0)
        values = {"a": store.gradient("b")}
        self.assertRaises(RuntimeError, other.copy_gradients_to_cpu, values, transfer, self.ctx)
        store.copy_gradients_to_cpu(values, transfer, self.ctx)
        self.assertRaises(RuntimeError, other.accumulate_cpu_gradients, transfer)
        self.assertRaises(RuntimeError, store.accumulate_cpu_gradients, copy(transfer))
        store.accumulate_cpu_gradients(transfer)
        self.assertEqual((store.gradient("a").item(), other.gradient("a").item()), (0., 1.))
        self.assertEqual(store.pool.active_leases, 0)

    def test_copied_reduction_packet_cannot_release_or_apply_the_original(self):
        store = self.store()
        transfer = store.copy_cpu_adamw_gradients("a", self.ctx)
        self.assertRaises(RuntimeError, store.finish_gradient_reduction, "a", transfer, self.ctx)
        self.assertRaises(RuntimeError, copy(transfer).discard)
        self.assertRaises(RuntimeError, store.apply_cpu_adamw, "a", 0, 1., gradients=copy(transfer))
        self.assert_unchanged(store)
        store.apply_cpu_adamw("a", 0, 1., gradients=transfer)
        self.assertAlmostEqual(store.entries["a"].master.item(), .9)
        self.assertEqual(store.pool.active_leases, 0)
