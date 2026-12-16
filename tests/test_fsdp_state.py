"""FP32 shard storage, reader accounting and retirement without a process group."""
from contextlib import closing
from copy import copy
from dataclasses import replace
import importlib.util
import unittest

from tierweave.core import GroupSpec, TaskContext
from tierweave.runtime import TorchBackend
from tierweave.training import OptimizerConfig, ParameterLayoutSpec, ParameterSpec, ParameterStore
from tierweave.training.planning import plan_bucket_layout


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class FSDPStateTests(unittest.TestCase):
    def store(self, rank=0, lengths=(3, 3), *, values=None):
        import torch

        fields = dict(dtype="float32", master_weight_residency="device", optimizer_state_residency="device")
        params = [ParameterLayoutSpec(f"w{i}", (1, n), 0, "copies", owner_rank=1,
                    state_names=("first_moment", "second_moment"), **fields) for i, n in enumerate(lengths)]
        plan = plan_bucket_layout(params, (GroupSpec("copies", "replica", (0, 1)),), rank_stages={0: 0, 1: 0})
        specs = {p.key: ParameterSpec(p.key, optimizer=OptimizerConfig(kind="adamw"), **fields) for p in params}
        initial = {p.key: torch.arange(p.numel, dtype=torch.float32).reshape(p.shape) for p in params}
        store = ParameterStore.from_plan(plan, specs, initial if values is None else values, rank=rank, device="cpu",
            optimizer_partition="sliced", weight_partition="sharded",
            initial_value_layout="full" if values is None else "owned")
        store.configure_slots(1, 1, invocation_keys=(tuple(specs),))
        store.begin_step(0)
        return store

    def test_owned_input_is_flat_and_excludes_padding(self):
        import torch

        inputs = {"w0": torch.tensor([7.]), "w1": torch.empty(0)}
        with closing(self.store(1, (3, 1), values=inputs)) as store:
            inputs["w0"].zero_()
            torch.testing.assert_close(store.entries["w0"].master, torch.tensor([7.]))
            self.assertIsNone(store.entries["w1"].master)
            self.assertEqual(store.entries["w1"].logical_shape, (1, 1))
        for key, wrong in (("w1", torch.zeros(1)), ("w0", torch.zeros(1, 1)), ("w0", torch.zeros(3))):
            with self.assertRaisesRegex(ValueError, "matching floating CPU tensor"):
                self.store(1, (3, 1), values={**inputs, key: wrong})

    def test_each_key_has_independent_cuts_and_rebinding_is_rejected(self):
        import torch

        with closing(self.store(1)) as store:
            self.assertEqual(sum(a.numel() for a in store.arenas.values()), 8)
            for key, entry in store.entries.items():
                self.assertIsNone(entry.backing)
                self.assertIsNone(entry.gpu_weight)
                self.assertEqual(entry.logical_shape, (1, 3))
                torch.testing.assert_close(entry.master, torch.tensor([2.]))
            entry = store.entries["w0"]
            for name in ("master", "gradient"):
                original = getattr(entry, name)
                setattr(entry, name, original.clone())
                with self.assertRaisesRegex(ValueError, "storage"):
                    store.begin_step(0)
                setattr(entry, name, original)
            entry.spec = replace(entry.spec, optimizer_state_residency="cpu")
            with self.assertRaisesRegex(ValueError, "placement"):
                store.begin_step(0)

    def test_only_the_issued_reader_can_release_and_publication_waits_for_completion(self):
        import torch

        ctx = TaskContext("shard", {}, None)
        with closing(self.store()) as store:
            entry = store.entries["w0"]
            lease = store.acquire_sharded_weights({"w0": torch.ones(1, 3)}, 0, ctx)
            with self.assertRaises(RuntimeError):
                store.release_weights(copy(lease))
            self.assertEqual(entry.active_leases, 1)
            with self.assertRaisesRegex(RuntimeError, "readers"):
                store.apply_sliced_update(1., 0, ctx)
            store.release_weights(lease)
            self.assertEqual(lease.tensors, {})
            store.apply_sliced_update(1., 0, ctx)
            self.assertEqual(entry.version, 0)
            for version in (0, 1):
                with self.assertRaises(RuntimeError):
                    store.sharded_source("w0", version, ctx)
            store.commit_sharded_weights(1)
            with self.assertRaises(RuntimeError):
                store.commit_sharded_weights(1)
            with self.assertRaises(RuntimeError):
                store.acquire_sharded_weights({"w0": torch.ones(1, 3)}, 0, ctx)
            self.assertIs(store.sharded_source("w0", 1, ctx), entry.master)

    def test_transient_gathers_and_reductions_cannot_alias_authoritative_fields(self):
        import torch

        ctx = TaskContext("shard", {}, None)
        with closing(self.store(lengths=(1, 1))) as store:
            entry = store.entries["w0"]
            full = torch.ones(1, 1)
            with self.assertRaisesRegex(ValueError, "overlap"):
                store.acquire_sharded_weights({"w0": full, "w1": full}, 0, ctx)
            with self.assertRaisesRegex(ValueError, "aliases"):
                store.acquire_sharded_weights({"w0": full, "w1": entry.master.view(1, 1)}, 0, ctx)
            with self.assertRaisesRegex(ValueError, "aliases"):
                store.accumulate_sharded_gradient("w0", entry.gradient, 0, ctx)
            self.assertFalse(any(e.active_leases for e in store.entries.values()))

    def test_padding_never_accumulates_and_empty_owners_still_advance(self):
        import torch

        ctx = TaskContext("shard", {}, None)
        for n, valid in ((3, 1), (1, 0)):
            with self.subTest(n=n), closing(self.store(1, (n,))) as store:
                entry = store.entries["w0"]
                result = torch.full(((n + 1) // 2,), float("nan"))
                result[:valid] = 2
                for _ in range(2):
                    store.accumulate_sharded_gradient("w0", result, 0, ctx)
                torch.testing.assert_close(entry.gradient, torch.full((valid,), 4.))
                store.apply_sliced_update(1., 0, ctx)
                store.commit_sharded_weights(1)
                self.assertEqual(store.sharded_source("w0", 1, ctx).numel(), valid)
                self.assertEqual(entry.optimizer_step, valid)
                self.assertEqual(entry.version, 1)
                if not valid:
                    self.assertIsNone(entry.master)
                    self.assertFalse(store.arenas)
                    self.assertFalse(entry.optimizer_state)
                store.begin_step(1)
                torch.testing.assert_close(entry.gradient, torch.zeros(valid))

    def test_failed_invocation_retires_its_gather_only_on_backend_drain(self):
        import torch

        with closing(self.store()) as store:
            with TorchBackend("cpu") as backend:
                ctx = TaskContext("gather", {}, backend)
                lease = store.acquire_sharded_weights({"w0": torch.ones(1, 3)}, 0, ctx)
                self.assertEqual(store.entries["w0"].active_leases, 1)
                self.assertFalse(lease.released)
            self.assertTrue(lease.released)
            self.assertFalse(lease.tensors)
            self.assertEqual(store.entries["w0"].active_leases, 0)
