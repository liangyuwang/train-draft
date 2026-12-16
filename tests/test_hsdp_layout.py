"""Hybrid rank coordinates and checkpoint replica checks on a single CPU."""
from dataclasses import replace
import importlib.util
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from tests.test_hsdp_preview import hybrid_mesh
from tests.test_sliced_muon_preview import muon
from tests.test_sliced_preview import GROUP, description
from tierweave.core import GroupSpec, ParameterShard
from tierweave.training import (
    CheckpointError, CheckpointManager, HybridShardGroups, OptimizerConfig,
    ParameterSpec, ParameterStore, ParameterStoreState,
)
from tierweave.training.checkpointing.resharding.planner import plan_store_reshard
from tierweave.training.state.sliced import plan_optimizer_partition


def _plan(model, hybrid):
    return plan_optimizer_partition("sliced", model.layout_plan, weight_partition="sharded",
                                    hybrid_groups={GROUP: hybrid})


class HybridLayoutTests(unittest.TestCase):
    def test_interleaved_rows_pack_valid_intervals_by_column(self):
        model = description((5, 3), (1, 1), size=4)
        parent, grid, _ = hybrid_mesh(2)
        interleaved = HybridShardGroups(grid.replicas, grid.shards)
        plan = _plan(model, interleaved)
        self.assertEqual(plan.for_key("w0").ranks, parent.ranks)
        self.assertEqual((plan.width("w0"), plan.width("w1")), (8, 1))
        for rank in parent.ranks:
            column = rank // 2
            self.assertEqual(interleaved.canonical(rank), 2 * column)
            self.assertEqual(interleaved.shard_for(rank).ranks, (rank % 2, rank % 2 + 2))
            self.assertEqual(plan.slices(rank), plan.slices(2 * column))
            self.assertEqual(plan.valid_numel(rank), 7 if column else 9)
            self.assertEqual(plan.optimizer_slices(rank)["regions"],
                             {"w0": [8, 15], "w1": None} if column else {"w0": [0, 8], "w1": [0, 1]})
            if not column:
                self.assertEqual(plan.local_region(rank, "w1").offset, 8)

    def test_degenerate_axes_allocate_no_empty_fields_or_wire_padding(self):
        model = description((1, 3), size=4)
        for degree, lengths in ((1, (3, 3, 3, 3)), (4, (1, 1, 1, 0))):
            _, grid, _ = hybrid_mesh(degree)
            plan = _plan(model, grid)
            self.assertEqual(plan.for_key("w0").shard_degree, degree)
            for rank, length in enumerate(lengths):
                self.assertEqual(sum(b.nbytes for b in plan.persistent_buffers(rank)), length * 16)

    def test_invalid_grids_and_incompatible_partitions_are_rejected(self):
        model = description((5, 3), size=4)
        parent, grid, _ = hybrid_mesh(2)
        a, b = grid.shards
        for kwargs, reason in (
            (dict(shards=(a, replace(b, ranks=(2,)))), "equal width"),
            (dict(shards=(a, replace(b, ranks=(1, 3)))), "disjoint"),
            (dict(shards=(a, replace(b, name=a.name))), "unique"),
            (dict(replicas=grid.replicas[::-1]), "transpose"),
            (dict(replicas=set(grid.replicas)), "ordered"),
            (dict(shards=(replace(a, ranks=(1, 0)), b)), "ascending"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                replace(grid, **kwargs)
        with self.assertRaisesRegex(ValueError, "cover"):
            grid.validate(replace(parent, ranks=(0, 1, 2, 4)))
        with self.assertRaisesRegex(ValueError, "registered"):
            _plan(model, replace(grid, shards=(replace(a, name=parent.name), b)))
        with self.assertRaisesRegex(ValueError, "full parent"):
            plan_optimizer_partition("sliced", model.layout_plan, weight_partition="sharded",
                                     hybrid_groups={"wrong": grid})
        with self.assertRaisesRegex(ValueError, "sharded"):
            plan_optimizer_partition("sliced", model.layout_plan, hybrid_groups={GROUP: grid})
        with self.assertRaisesRegex(ValueError, "AdamW"):
            _plan(muon(model), grid)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class HybridRestoreTests(unittest.TestCase):
    def provider(self, rank, degree):
        import torch

        model = description((5, 3), size=4 if degree else 1)
        options = {}
        if degree:
            parent, grid, mesh = hybrid_mesh(degree)
            # Each fixture represents one real store. Replay its setup packet
            # for peer admission and audit actual rank payloads on restore.
            comm = Mock()
            comm.groups.rank, comm.groups.mesh, comm.groups.cpu_layout = rank, mesh, None
            comm.groups.exchange_cpu_metadata.side_effect = lambda packet: [packet] * parent.size
            options = dict(optimizer_partition="sliced", weight_partition="sharded",
                           hybrid_groups={GROUP: grid}, communicator=comm)
        spec = ParameterSpec("w0", optimizer=OptimizerConfig(kind="adamw"), dtype="float32",
                             master_weight_residency="device", optimizer_state_residency="device")
        initial = torch.arange(15, dtype=torch.float32).view(5, 3) if degree else torch.zeros(5, 3)
        store = ParameterStore.from_plan(model.layout_plan, {"w0": spec}, {"w0": initial},
                                         rank=rank, device="cpu", **options)
        self.addCleanup(store.close)
        return ParameterStoreState(store, parameter_shards={"w0": ParameterShard("weight", (5, 3))})

    def test_same_intervals_with_a_different_group_identity_require_reshard(self):
        provider = self.provider(0, 2)
        state = provider.state_dict()
        state["optimizer_slices"]["hybrid_groups"][GROUP]["replicas"][0]["name"] = "new-context"
        with self.assertRaisesRegex(ValueError, "geometry"):
            provider.validate_state_dict(state)

    def test_changed_degree_validates_source_geometry_and_reads_each_interval_once(self):
        from tests.test_checkpoint_resharding import CheckpointReshardingTests

        sources = [self.provider(rank, 2) for rank in range(4)]
        targets = [self.provider(rank, 1) for rank in range(4)]
        records, _ = CheckpointReshardingTests.sources(sources)
        descriptors = [p.descriptor().as_dict() for p in targets]
        for target in targets:
            plan = plan_store_reshard(records[::-1], target, descriptors)
            self.assertEqual(len(plan.checks), 6)
            for check in plan.checks:
                ranks = (0, 2) if check.region.ranges == ((0, 8),) else (1, 3)
                self.assertEqual(tuple(ref.rank for ref in check.references), ranks)
            master = plan.template["parameters"]["w0"]["master"]
            self.assertEqual(sorted(offset for _, offset in master.fragments), [0, 8])
        for record in records:
            for node in (record["state"], record["descriptor"]["layout"]):
                node["optimizer_slices"]["hybrid_groups"][GROUP]["replicas"].reverse()
        with self.assertRaisesRegex(ValueError, "transpose"):
            plan_store_reshard(records, targets[0], descriptors)

    def test_reshard_audits_unselected_master_and_moments_before_apply(self):
        import torch
        import torch.distributed.checkpoint as dcp
        from tierweave.training.checkpointing import dcp_backend, filesystem
        from tierweave.training.checkpointing.manager import BACKEND, FORMAT, FORMAT_VERSION

        sources = [self.provider(rank, 2) for rank in range(4)]
        for fault in ("master", "first_moment", None):
            target = self.provider(0, None)
            with self.subTest(fault=fault), TemporaryDirectory() as root, CheckpointManager(root) as manager:
                header = {"format": FORMAT, "format_version": FORMAT_VERSION, "step": 0}
                directory = manager.directory / filesystem.step_name(0)
                payloads = {}
                for rank, source in enumerate(sources):
                    state = source.state_dict()
                    if rank == 3 and fault:
                        entry = state["parameters"]["w0"]
                        value = entry["master"] if fault == "master" else entry["optimizer_state"][fault]
                        value[-1] += 1
                    record = {"descriptor": source.descriptor().as_dict(), "state": state}
                    payloads[f"rank_{rank:05d}"] = dcp_backend._encode(
                        {**header, "rank": rank, "states": {"store": record}})
                dcp.save({"rank_state": payloads}, checkpoint_id=directory / "data")
                _, _, registry = manager._providers({"store": sources[0]})
                manager._publish(directory, {**header, "backend": BACKEND, "world_size": 4,
                                 "compatibility": {}, "metadata": {}, "providers": registry}, None)
                if fault:
                    with (patch.object(target, "load_state_dict") as apply,
                          self.assertRaisesRegex(CheckpointError, "source replicas disagree")):
                        manager.load(states={"store": target}, expected_compatibility={}, reshard=True)
                    apply.assert_not_called()
                else:
                    manager.load(states={"store": target}, expected_compatibility={}, reshard=True)
                    actual = target.store.entries["w0"]
                    for value in (actual.master, actual.backing):
                        torch.testing.assert_close(value, torch.arange(15, dtype=torch.float32).view(5, 3))
