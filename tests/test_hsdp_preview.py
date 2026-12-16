"""Four-rank hybrid sharding manifests and physical storage without a runtime."""
from dataclasses import replace
import unittest

from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
from tierweave.training import EngineConfig, HybridShardGroups, compile_training_preview
from tierweave.training.planning import plan_bucket_layout
from tests.test_sliced_preview import GROUP, description


def hybrid_mesh(degree):
    parent = GroupSpec(GROUP, "replica", (0, 1, 2, 3))
    rows = tuple(GroupSpec(f"shard-{i}", "replica", parent.ranks[i * degree:(i + 1) * degree])
                 for i in range(parent.size // degree))
    columns = tuple(GroupSpec(f"replica-{i}", "replica", parent.ranks[i::degree]) for i in range(degree))
    hybrid = HybridShardGroups(shards=rows, replicas=columns)
    mesh = ParallelTopology(GroupRegistry(parent.size, (parent, *rows, *columns)))
    return parent, hybrid, mesh


def _preview(degree, shape=(5, 3), *, transpose=False):
    parent, hybrid, mesh = hybrid_mesh(degree)
    if transpose:
        hybrid = HybridShardGroups(shards=hybrid.replicas, replicas=hybrid.shards)
    model = description(shape, size=parent.size)
    plan = plan_bucket_layout(model.layout_plan.parameters, (parent,), rank_stages=dict.fromkeys(parent.ranks, 0))
    return compile_training_preview(replace(model, mesh=mesh, layout_plan=plan), optimizer_partition="sliced",
        weight_partition="sharded", hybrid_groups={parent.name: hybrid},
        config=EngineConfig(max_grad_norm=.1)).to_dict()


class HybridPreviewTests(unittest.TestCase):
    def test_rows_gather_and_scatter_then_columns_sum_same_shards(self):
        result = _preview(2)
        meta = result["metadata"]
        key = meta["fsdp"]["keys"]["w0"]
        self.assertEqual(key["shard_groups"], [[0, 1], [2, 3]])
        self.assertEqual(key["replica_groups"], [[0, 2], [1, 3]])
        self.assertEqual((key["shard_degree"], key["copies"]), (2, 2))
        self.assertEqual(key["padding_elements"], 1)
        self.assertEqual(key["gather_temporary_bytes"], 32)
        self.assertEqual(key["reduce_temporary_bytes"], 96)
        for report in result["ranks"]:
            rank = report["rank"]
            row, column = f"shard-{rank // 2}", f"replica-{rank % 2}"
            calls = report["manifest"]
            gather = ("all_gather_into_tensor", row, [8])
            reduce = ("reduce_scatter", row, [16])
            replica = ("all_reduce_sum", column, [8])
            finish = [("all_reduce_sum", "world", [2]), ("all_reduce_sum", "world", [1])]
            self.assertEqual([(c["operation"], c["group"], c["shape"]) for c in calls],
                             [gather, gather, reduce, replica] * 2 + finish)
            for c in (c for c in calls if c["group"] == row):
                self.assertEqual(c["rank_order"], key["shard_groups"][rank // 2])
                self.assertEqual(c["output_shape"], [8] if c["operation"] == "reduce_scatter" else [16])

    def test_only_valid_shards_persist_on_each_copy(self):
        for shape, sizes, padded in (((5, 3), (8, 7, 8, 7), 16), ((1, 1), (1, 0, 1, 0), 2)):
            with self.subTest(shape=shape):
                meta = _preview(2, shape)["metadata"]
                transfer, = meta["field_map"]["transfers"]
                owners = [rank for rank, size in enumerate(sizes) if size]
                self.assertEqual(transfer["owners"], owners)
                self.assertEqual(transfer["norm_owners"], [r for r in owners if r < 2])
                self.assertEqual(meta["gradient_statistics"]["norm_parameter_counting"], "canonical_valid_owner_slices")
                self.assertEqual(meta["gradient_statistics"]["finite_parameter_counting"], "valid_owner_slices")
                for resource, valid in zip(meta["resources"], sizes, strict=True):
                    self.assertEqual(resource["cpu_backing_bytes"], 0)
                    self.assertEqual(resource["resident_compute_weight_bytes"], 0)
                    self.assertEqual(resource["compute_gradient_bytes"], valid * 4)
                    self.assertEqual(resource["device_owner_master_bytes"], valid * 4)
                    self.assertEqual(resource["device_owner_optimizer_state_bytes"], valid * 8)
                    self.assertEqual(resource["known_persistent_compute_bytes"], valid * 16)
                    self.assertEqual(resource["wire_padding_bytes"], (padded // 2 - valid) * 4)
                    slots = resource["transfer_slots"]["device"]
                    for name in ("sharded_weights", "sharded_gradients"):
                        self.assertEqual(slots[name]["element_capacity_by_dtype"], {"float32": padded})

    def test_swapping_axes_changes_ownership_despite_identical_collective_sizes(self):
        original, transposed = _preview(2), _preview(2, transpose=True)
        self.assertNotEqual(original["plan_id"], transposed["plan_id"])
        meta = transposed["metadata"]
        self.assertEqual(meta["fsdp"]["keys"]["w0"]["valid_elements_per_owner"], [8, 8, 7, 7])
        self.assertEqual(meta["field_map"]["transfers"][0]["norm_owners"], [0, 2])
        parts = meta["field_map"]["parameters"]["w0"]["owner_slices"]
        self.assertEqual([(p["rank"], p["start"], p["stop"]) for p in parts],
                         [(0, 0, 8), (1, 0, 8), (2, 8, 15), (3, 8, 15)])

    def test_degenerate_axes_omit_singleton_collectives(self):
        for degree in (1, 4):
            result = _preview(degree)
            for report in result["ranks"]:
                rank = report["rank"]
                expected = ([("all_reduce_sum", "replica-0")] if degree == 1 else
                            [("all_gather_into_tensor", "shard-0")] * 2 + [("reduce_scatter", "shard-0")])
                calls = [(c["operation"], c["group"]) for c in report["manifest"] if c["group"] != "world"]
                self.assertEqual(calls, expected * 2, (degree, rank))
