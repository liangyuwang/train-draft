"""Strict, rank-local checks for snapshots whose only weight is a master shard."""
from copy import deepcopy
import importlib.util
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tests.test_checkpoint_distributed import _equal
from tierweave.core import GroupSpec, ParameterShard
from tierweave.training import OptimizerConfig, ParameterLayoutSpec, ParameterSpec, ParameterStore
from tierweave.training.checkpointing import CheckpointError, CheckpointManager, ParameterStoreState
from tierweave.training.checkpointing.contracts import state_tensor_bytes
from tierweave.training.planning import plan_bucket_layout


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class FSDPCheckpointTests(unittest.TestCase):
    def provider(self, rank=0, shapes=((5, 3),), *, first_lr=.01, partition="sharded"):
        import torch

        group = GroupSpec("dp", "replica", (0, 1))
        fields = dict(dtype="float32", master_weight_residency="device", optimizer_state_residency="device")
        params = [ParameterLayoutSpec(f"w{i}", shape, 0, group.name, owner_rank=0,
                  state_names=("first_moment", "second_moment"), **fields) for i, shape in enumerate(shapes)]
        layout = plan_bucket_layout(params, (group,), rank_stages={0: 0, 1: 0})
        specs = {p.key: ParameterSpec(p.key, optimizer=OptimizerConfig(
            kind="adamw", lr=first_lr if i == 0 else .02), **fields) for i, p in enumerate(params)}
        initial = {p.key: torch.arange(p.numel, dtype=torch.float32).view(p.shape) for p in params}
        store = ParameterStore.from_plan(layout, specs, initial, rank=rank, device="cpu",
                                         optimizer_partition="sliced", weight_partition=partition)
        self.addCleanup(store.close)
        # Exercise the ordinary load path in one process. Tests can substitute
        # a different peer's real validation packet to check disagreement.
        exchange = Mock(side_effect=lambda packet: [packet, packet])
        store._communicator = SimpleNamespace(groups=SimpleNamespace(exchange_cpu_metadata=exchange))
        return ParameterStoreState(store, parameter_shards={p.key: ParameterShard(p.key, p.shape) for p in params})

    def test_reshard_empty_target_rejects_unexpected_source_fields(self):
        from tests.test_checkpoint_resharding import CheckpointReshardingTests
        from tierweave.training.checkpointing.resharding.planner import plan_store_reshard

        stores = [self.provider(rank, ((1, 1),)) for rank in (0, 1)]
        records, _ = CheckpointReshardingTests.sources(stores)
        descriptors = [p.descriptor().as_dict() for p in stores]
        empty = plan_store_reshard(records, stores[1], descriptors).template
        stores[1].validate_state_dict(empty)
        state = records[0]["state"]
        for node in (state, state["parameters"]["w0"]):
            node["gradient"] = None
            with self.assertRaisesRegex(ValueError, "sharded checkpoint fields"):
                plan_store_reshard(records, stores[1], descriptors)
            del node["gradient"]
        descriptors[1]["layout"]["packs"] = ["undeclared"]
        with self.assertRaisesRegex(ValueError, "parameter_layouts"):
            plan_store_reshard(records, stores[1], descriptors)

    def test_restore_uses_only_valid_shards_and_resets_the_gradient_epoch(self):
        import torch

        for rank, shape, valid in ((0, (5, 3), 8), (1, (5, 3), 7), (1, (1, 1), 0)):
            provider = self.provider(rank, (shape,))
            store = provider.store
            entry = store.entries["w0"]
            with (
                self.subTest(rank=rank, shape=shape),
                patch.object(store.weights, "materialize_backing", side_effect=AssertionError("full snapshot")),
                patch.object(store.weights, "restore_many", side_effect=AssertionError("full restore")),
            ):
                with patch.object(torch.Tensor, "to", side_effect=AssertionError("unexpected copy")):
                    self.assertEqual(provider.estimate_snapshot_bytes(), 12 * valid)
                state = provider.state_dict()
                self.assertEqual(state_tensor_bytes(state), 12 * valid)
                self.assertEqual(state["format_version"], 5)
                self.assertEqual(state["optimizer_slices"]["weight_partition"], "sharded")
                descriptor = provider.descriptor().as_dict()
                self.assertEqual(descriptor["logical"]["parameters"][0]["global_shape"], list(shape))
                self.assertEqual(descriptor["layout"]["optimizer_slices"], state["optimizer_slices"])
                buffers = descriptor["layout"]["plan"]["buffers"]
                self.assertEqual({b["kind"] for b in buffers}, {"master", "state", "gradient"})
                self.assertEqual(sum(b["numel"] for b in buffers if rank in b["ranks"]), valid * 4)
                saved = state["parameters"]["w0"]
                self.assertIsNone(saved["backing"])
                self.assertNotIn("gradient", saved)
                saved["version"] = 3
                if valid:
                    saved["optimizer_step"] = 2
                    saved["master"].add_(10)
                    saved["optimizer_state"]["second_moment"].fill_(3.)
                    self.assertFalse(torch.equal(saved["master"], entry.master))
                else:
                    self.assertIsNone(saved["master"])
                    self.assertEqual(saved["optimizer_state"], {})
                entry.gradient.fill_(9)
                store._gradient_version = 0
                provider.load_state_dict(state)
                self.assertEqual((entry.version, entry.gpu_version, store._sliced_version), (3, 3, 3))
                self.assertEqual(entry.master_version, 3 if valid else 0)
                self.assertIsNone(entry.backing)
                self.assertIsNone(entry.gpu_weight)
                self.assertEqual(store._gradient_version, -1)
                self.assertEqual(entry.gradient.count_nonzero().item(), 0)
                _equal(provider.state_dict(), state)

    def test_schema_errors_cannot_write_an_earlier_key(self):
        import torch

        provider = self.provider(1, ((5, 3), (1, 1)))
        before = provider.state_dict()
        for error in ("version", "marker", "range", "mirror", "padding", "empty_step", "gradient"):
            state = deepcopy(before)
            valid, empty = (state["parameters"][key] for key in ("w0", "w1"))
            valid["master"].fill_(9.)
            if error == "version":
                state["format_version"] = 4
            elif error == "marker":
                del state["optimizer_slices"]["weight_partition"]
            elif error == "range":
                state["optimizer_slices"]["regions"]["w0"] = [7, 14]
            elif error == "mirror":
                empty["backing"] = torch.zeros(1, 1)
            elif error == "padding":
                empty["master"] = torch.zeros(1)
            elif error == "empty_step":
                empty["version"] = valid["version"] = empty["optimizer_step"] = 1
            else:
                empty["gradient"] = torch.empty(0)
            with self.subTest(error=error), self.assertRaises(ValueError):
                provider.load_state_dict(state)
            _equal(provider.state_dict(), before)

    def test_equal_local_lengths_still_require_the_same_shape_and_weight_partition(self):
        target = self.provider()
        with self.assertRaisesRegex(ValueError, "plan changed"):
            target.validate_state_dict(self.provider(shapes=((3, 5),)).state_dict())
        replicated = self.provider(partition="replicated").state_dict()
        self.assertEqual(replicated["format_version"], 4)
        self.assertNotIn("weight_partition", replicated["optimizer_slices"])
        with self.assertRaisesRegex(ValueError, "format"):
            target.validate_state_dict(replicated)

    def test_first_recipe_cannot_be_hidden_by_a_second_key_in_the_same_group(self):
        shapes = ((1, 3), (1, 3))
        local, peer = self.provider(0, shapes), self.provider(1, shapes, first_lr=.04)
        peer.validate_distributed_state_dict(peer.state_dict())
        remote = peer.store._communicator.groups.exchange_cpu_metadata.call_args.args[0]
        local.store._communicator.groups.exchange_cpu_metadata.side_effect = lambda packet: [packet, remote]
        with self.assertRaisesRegex(ValueError, "recipes disagree.*w0"):
            local.validate_distributed_state_dict(local.state_dict())

    def test_staging_limit_rejects_before_snapshot_capture(self):
        provider = self.provider()
        with TemporaryDirectory() as root, CheckpointManager(root, max_staging_bytes=95) as manager:
            with patch.object(provider, "state_dict") as capture, self.assertRaisesRegex(CheckpointError, "96 > 95"):
                manager.save(step=0, states={"model": provider}, compatibility={})
            capture.assert_not_called()
