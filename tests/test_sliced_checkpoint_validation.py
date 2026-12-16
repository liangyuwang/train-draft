"""Sliced AdamW checkpoint failures must precede any live state writes."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests.test_checkpoint_distributed import _equal
from tierweave.core import GroupSpec, ParameterShard
from tierweave.runtime import Residency
from tierweave.training import OptimizerConfig, ParameterLayoutSpec, ParameterSpec, ParameterStore
from tierweave.training.checkpointing import CheckpointError, CheckpointManager, ParameterStoreState
from tierweave.training.checkpointing import dcp_backend, filesystem
from tierweave.training.checkpointing.manager import BACKEND, FORMAT, FORMAT_VERSION
from tierweave.training.planning import plan_bucket_layout


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class SlicedCheckpointValidationTests(unittest.TestCase):
    def provider(self, rank, size, shape=(5, 3), *, heads=None):
        import torch

        group = GroupSpec("dp", "replica", tuple(range(size)))
        fields = dict(dtype="float32", master_weight_residency="device", optimizer_state_residency="device")
        kind = "muon" if heads else "adamw"
        names = ("momentum",) if heads else ("first_moment", "second_moment")
        param = ParameterLayoutSpec("w", shape, 0, group.name, owner_rank=0, state_names=names, **fields)
        layout = plan_bucket_layout((param,), (group,), rank_stages=dict.fromkeys(group.ranks, 0))
        spec = ParameterSpec("w", residency=Residency.RESIDENT, optimizer=OptimizerConfig(kind=kind), **fields)
        initial = torch.full(shape, -1.) if size == 1 else torch.arange(param.numel, dtype=torch.float32).view(shape)
        store = ParameterStore.from_plan(layout, {"w": spec}, {"w": initial}, rank=rank, device="cpu",
                                         optimizer_partition="bucket" if size == 1 else "sliced",
                                         sliced_unit_layouts={"w": heads} if heads else None)
        self.addCleanup(store.close)
        return ParameterStoreState(store, parameter_shards={"w": ParameterShard("weight", shape)})

    def test_same_tensor_shape_cannot_hide_changed_muon_heads(self):
        from tests.test_checkpoint_resharding import CheckpointReshardingTests
        from tierweave.training.checkpointing.resharding.planner import plan_store_reshard
        from tierweave.training.optimizers import OptimizerUnitLayout

        def stores(axis):
            return [self.provider(rank, 2, (6, 4), heads=OptimizerUnitLayout(axis, 2)) for rank in range(2)]

        source, target = stores(0), stores(1)
        with self.assertRaisesRegex(ValueError, "optimizer task"):
            ParameterStoreState(source[0].store, parameter_shards={
                "w": ParameterShard("weight", (12, 4), 0, ((0, 6),))}).descriptor()
        original = target[0].state_dict()
        with self.assertRaisesRegex(ValueError, "optimizer (geometry|plan)"):
            target[0].validate_state_dict(source[0].state_dict())
        records, _ = CheckpointReshardingTests.sources(source)
        with self.assertRaisesRegex(ValueError, "optimizer mathematics"):
            plan_store_reshard(records, target[0], [provider.descriptor().as_dict() for provider in target])
        _equal(original, target[0].state_dict())

    def test_strict_snapshot_rejects_changed_partition_even_when_local_shapes_match(self):
        source = self.provider(0, 2, (1, 2))
        target = self.provider(0, 3, (1, 2))
        saved, before = source.state_dict(), target.state_dict()
        self.assertEqual(saved["parameters"]["w"]["master"].shape, before["parameters"]["w"]["master"].shape)
        target.validate_state_dict(before)
        with self.assertRaisesRegex(ValueError, "(?i)sliced optimizer geometry"):
            target.validate_state_dict(saved)
        _equal(target.state_dict(), before)

    def test_flat_planner_crosses_row_and_owner_boundaries_without_reading_padding(self):
        from tests.test_checkpoint_resharding import CheckpointReshardingTests
        from tierweave.training.checkpointing.resharding.planner import plan_store_reshard

        def plans(sources, size):
            records, _ = CheckpointReshardingTests.sources(sources)
            targets = [self.provider(rank, size, (2, 3)) for rank in range(size)]
            descriptors = [target.descriptor().as_dict() for target in targets]
            return targets, [plan_store_reshard(records[::-1], target, descriptors).template["parameters"]["w"]
                             for target in targets]

        whole = self.provider(0, 1, (2, 3))
        CheckpointReshardingTests.epoch(whole)
        four, pieces = plans([whole], 4)
        self.assertEqual([item["optimizer_step"] for item in pieces], [5, 5, 5, 0])
        self.assertIsNone(pieces[3]["master"])
        # Rank one needs the last column of row zero and the first of row one.
        for field in (pieces[1]["master"], *pieces[1]["optimizer_state"].values()):
            self.assertEqual([(read.offsets, read.lengths, offset) for read, offset in field.fragments],
                             [((0, 2), (1, 1), 0), ((1, 0), (1, 1), 1)])
        _, halves = plans(four, 2)
        for field in (halves[1]["master"], *halves[1]["optimizer_state"].values()):
            self.assertEqual(field.shape, (3,))
            self.assertEqual(sorted((read.reference.rank, read.offsets, read.lengths, offset)
                                    for read, offset in field.fragments),
                             [(1, (1,), (1,), 0), (2, (0,), (2,), 1)])

    def test_padding_cannot_be_persisted_as_a_moment_or_an_empty_master(self):
        import torch

        tail = self.provider(1, 2)
        saved = tail.state_dict()
        self.assertEqual(tail.estimate_snapshot_bytes(), (15 + 3 * 7) * 4)
        saved["parameters"]["w"]["optimizer_state"]["first_moment"] = torch.zeros(8)
        with self.assertRaises(ValueError):
            tail.validate_state_dict(saved)
        idle = self.provider(2, 3, (1, 2))
        saved = idle.state_dict()
        self.assertEqual(idle.estimate_snapshot_bytes(), 8)
        self.assertIsNone(saved["parameters"]["w"]["master"])
        saved["parameters"]["w"]["master"] = torch.zeros(1)
        with self.assertRaises(ValueError):
            idle.validate_state_dict(saved)

    def write_source(self, manager, sources, fault):
        """Write two real DCP rank payloads from one CPU process, with valid file checksums."""
        import torch.distributed.checkpoint as dcp

        directory = manager.directory / filesystem.step_name(2)
        header = {"format": FORMAT, "format_version": FORMAT_VERSION, "step": 2}
        payloads = {}
        for rank, source in enumerate(sources):
            state = source.state_dict()
            descriptor = source.descriptor().as_dict()
            saved = state["parameters"]["w"]
            saved["version"] = saved["optimizer_step"] = 2
            if rank == 1:
                if fault in ("gap", "overlap"):
                    # Damage both copies of the coordinates so a simple equality
                    # check between descriptor and snapshot cannot catch the fault.
                    for record in (descriptor["layout"], state):
                        record["optimizer_slices"]["regions"]["w"] = [9 if fault == "gap" else 7, 15]
                elif fault == "counter":
                    saved["optimizer_step"] = 1
                elif fault == "replica":
                    saved["backing"][0, 0] += 1
            record = {"descriptor": descriptor, "state": state}
            payloads[f"rank_{rank:05d}"] = dcp_backend._encode({**header, "rank": rank, "states": {"store": record}})
        dcp.save({"rank_state": payloads}, checkpoint_id=directory / "data")
        _, _, registry = manager._providers({"store": sources[0]})
        manager._publish(directory, {**header, "backend": BACKEND, "world_size": 2,
                                     "compatibility": {}, "metadata": {}, "providers": registry}, None)

    def test_changed_world_requires_explicit_redistribution_before_payload_read(self):
        sources = [self.provider(rank, 2) for rank in range(2)]
        target = self.provider(0, 1)
        before = target.state_dict()
        with TemporaryDirectory() as root, CheckpointManager(Path(root)) as manager:
            self.write_source(manager, sources, None)
            with (patch.object(dcp_backend, "prepare_load") as reads,
                  self.assertRaisesRegex(CheckpointError, "world size differs")):
                manager.load(states={"store": target}, expected_compatibility={})
            reads.assert_not_called()
            _equal(target.state_dict(), before)
            # Establish that this fixture is otherwise a readable checkpoint.
            manager.load(states={"store": target}, expected_compatibility={}, reshard=True)
            self.assertEqual(target.store.entries["w"].optimizer_step, 2)

    def test_reshard_rejects_bad_covers_counters_and_replica_values_before_apply(self):
        sources = [self.provider(rank, 2) for rank in range(2)]
        target = self.provider(0, 1)
        before = target.state_dict()
        for fault, reason in (("gap", "sliced regions"), ("overlap", "sliced regions"), ("counter", "optimizer step"),
                              ("replica", "source replicas disagree")):
            with self.subTest(fault=fault), TemporaryDirectory() as root, CheckpointManager(Path(root)) as manager:
                self.write_source(manager, sources, fault)
                with (patch.object(target, "load_state_dict") as apply,
                      patch.object(dcp_backend, "prepare_reads", wraps=dcp_backend.prepare_reads) as reads,
                      self.assertRaisesRegex(CheckpointError, "(?i)" + reason)):
                    manager.load(states={"store": target}, expected_compatibility={}, reshard=True)
                apply.assert_not_called()
                if fault != "replica":
                    reads.assert_not_called()
                _equal(target.state_dict(), before)
