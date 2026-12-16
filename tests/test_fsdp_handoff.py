"""Committed FSDP intervals projected through TP columns into inference rows."""
from contextlib import closing, nullcontext
from datetime import timedelta
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core import GroupSpec, ParameterShard, TaskContext
from tierweave.inference import weight_target
from tierweave.orchestration import weight_handoff as handoff
from tierweave.resharding import Layout
from tierweave.runtime.weights import WeightStore
from tierweave.training import OptimizerConfig, ParameterLayoutSpec, ParameterSpec, ParameterStore, weight_source
from tierweave.training.planning import plan_bucket_layout


def _source(rank, full):
    shape = tuple(full.shape)
    if full.numel() == 1:
        values, declarations = {"W": full}, {}
    else:
        values = {"outside": full[:, [0, 1, 4, 5]], "inside": full[:, 2:4].contiguous()}
        declarations = {"outside": ParameterShard("W", shape, 1, ((0, 2), (4, 6))),
                        "inside": ParameterShard("W", shape, 1, ((2, 4),))}
    fields = dict(dtype="float32", master_weight_residency="device", optimizer_state_residency="device")
    params = [ParameterLayoutSpec(key, tuple(value.shape), 0, "copies", owner_rank=0,
                                  state_names=("first_moment", "second_moment"), **fields)
              for key, value in values.items()]
    plan = plan_bucket_layout(params, (GroupSpec("copies", "replica", (0, 1)),), rank_stages={0: 0, 1: 0})
    specs = {k: ParameterSpec(k, optimizer=OptimizerConfig(kind="adamw", lr=.125), **fields) for k in values}
    store = ParameterStore.from_plan(plan, specs, values, rank=rank, device="cpu",
                                     optimizer_partition="sliced", weight_partition="sharded")
    return store, weight_source(store, parameter_shards=declarations)


def _advance(store):
    store.begin_step(0)
    for entry in store.entries.values():
        entry.gradient.fill_(1.)
    store.apply_sliced_update(1., 0, TaskContext("update", {}, None))


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class FSDPHandoffTests(unittest.TestCase):
    def test_rectangles_borrow_only_committed_master_storage_and_lease_once(self):
        import torch

        full = torch.arange(30, dtype=torch.float32).reshape(5, 6)
        seen = torch.zeros_like(full)
        for rank in (0, 1):
            store, endpoint = _source(rank, full)
            with closing(store):
                slots = handoff._local_slots(endpoint)
                self.assertGreater(len(slots), len(store.entries))
                source = endpoint.store
                with source.export_weights(slots, 0) as tensors:
                    self.assertTrue(all(e.active_leases == 1 for e in store.entries.values()))
                    with self.assertRaisesRegex(RuntimeError, "reader|lease"):
                        store.begin_step(0)
                    for shard in endpoint.layout.tensors[0].shards:
                        piece, = shard.pieces
                        value = tensors[shard.slots[0].key]
                        arena = store.entries["outside"].master.untyped_storage()
                        self.assertEqual(value.untyped_storage()._cdata, arena._cdata)
                        region = tuple(slice(x, x + n) for x, n in zip(piece.global_offset, piece.extent))
                        torch.testing.assert_close(value, full[region])
                        seen[region] += 1
                self.assertFalse(tensors)
                self.assertFalse(any(e.active_leases for e in store.entries.values()))
                _advance(store)
                for v in (0, 1):
                    with self.assertRaises(RuntimeError), source.export_weights(slots, v):
                        self.fail("uncommitted shard")
                store.commit_sharded_weights(1)
                with self.assertRaisesRegex(RuntimeError, "consumer"), source.export_weights(slots, 1):
                    raise RuntimeError("consumer")
                self.assertFalse(any(e.active_leases for e in store.entries.values()))
                entry = store.entries["inside"]
                entry.master = entry.master.clone()
                with self.assertRaisesRegex(ValueError, "storage"), source.export_weights(slots, 1):
                    self.fail("rebound master")
        torch.testing.assert_close(seen, torch.ones_like(full))

    def test_empty_sender_validates_its_epoch_and_declaration(self):
        import torch

        store, endpoint = _source(1, torch.ones(1, 1))
        with closing(store):
            self.assertEqual(endpoint.layout, Layout(()))
            with self.assertRaisesRegex(ValueError, "shape"):
                weight_source(store, parameter_shards={"W": ParameterShard("W", (2,))})
            with endpoint.store.export_weights((), 0) as views:
                self.assertEqual(views, {})
                self.assertEqual(store.entries["W"].active_leases, 1)
            _advance(store)
            with self.assertRaises(RuntimeError), endpoint.store.export_weights((), 0):
                self.fail("pending empty shard")
            store.commit_sharded_weights(1)
            with self.assertRaises(RuntimeError), endpoint.store.export_weights((), 0):
                self.fail("stale empty shard")
        with self.assertRaisesRegex(TypeError, "WeightStore"):
            handoff._local_slots(handoff.Source(object(), Layout(())))


def _target(participant, full):
    import torch

    shape = tuple(full.shape)
    if full.numel() == 1:
        declared, expected = ParameterShard("W", shape), full
    else:
        start, stop = ((0, 2), (2, 5))[participant]
        declared = ParameterShard("W", shape, 0, ((start, stop),))
        expected = full[start:stop]
    adapter = SimpleNamespace(check=lambda: None, parameters={"W": torch.empty(expected.shape, device="meta")},
                              parameter_sharding={"W": (None, declared)}, parameter_names={"W": "serve"},
                              parameter_dtypes={"W": torch.float32}, parameter_keys=("serve",))
    return weight_target(adapter, target_participant=participant), expected


def _publish(rank, full):
    import torch
    import torch.distributed as dist

    check = unittest.TestCase()
    sending = rank < 2
    if sending:
        store, endpoint = _source(rank, full)
    else:
        endpoint, expected = _target(rank - 2, full)
    with closing(store) if sending else nullcontext():
        link = handoff.bind(group=dist.group.WORLD, endpoint=endpoint, max_staging_bytes=8)
        check.assertLessEqual(link.staging_bytes, 8)
        wire_sizes = []
        pack = handoff._pack

        def observe(batch, wire, weights):
            check.assertEqual(wire.device.type, "cpu")
            wire_sizes.append(wire.untyped_storage().nbytes())
            if sending:
                check.assertTrue(all(e.active_leases == 1 for e in store.entries.values()))
            return pack(batch, wire, weights)

        def transfer(version):
            return link.publish(version=version) if sending else link.receive()

        with patch.object(handoff, "_pack", observe):
            first = transfer(0)
        check.assertEqual(max(wire_sizes), link.host_staging_bytes)
        if full.numel() == 1 and rank == 1:
            check.assertEqual(link.host_staging_bytes, 0)
        if sending:
            _advance(store)
            store.commit_sharded_weights(1)
        with check.assertRaisesRegex(handoff.HandoffError, "storage admission"):
            transfer(0)
        fault = patch.object(WeightStore, "finish_received", side_effect=RuntimeError("reject target"))
        with fault if rank == 2 else nullcontext():
            with check.assertRaisesRegex(handoff.HandoffError, "reject target"):
                transfer(1)
        if sending:
            check.assertFalse(any(e.active_leases for e in store.entries.values()))
        second = transfer(1)
        if not sending:
            for version, result in enumerate((first, second)):
                check.assertEqual(result.version, version)
                result.store.require_version(version)
                torch.testing.assert_close(result.store.entries["serve"].gpu_weight, expected - version * .125)


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, world_size=4, rank=rank, timeout=timedelta(seconds=60))
    try:
        _publish(rank, torch.arange(30, dtype=torch.float32).reshape(5, 6))
        _publish(rank, torch.ones(1, 1))
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class FSDPHandoffGlooTests(unittest.TestCase):
    def test_live_reshard_empty_sender_failed_publication_and_retry(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if not dist.is_gloo_available():
            self.skipTest("Gloo is unavailable")
        with tempfile.TemporaryDirectory(prefix="tierweave-fsdp-handoff-") as directory:
            mp.spawn(_worker, args=((Path(directory) / "rendezvous").as_uri(),), nprocs=4, join=True)
