"""Inspect existing training storage without allocating any model tensors."""
from dataclasses import replace
import unittest

from tierweave.core import GroupSpec
from tierweave.core.parameter_sharding import ParameterShard
from tierweave.core.topology import MemoryDomain, ResourceTopology
from tierweave.resharding import Piece
from tierweave.training import ParameterLayoutSpec, TrainingFieldMap
from tierweave.training.planning import plan_bucket_layout


def _two_fields():
    parameters = [ParameterLayoutSpec(key, (size,), 0, "dp", ready_order=index,
                                      state_names=("first_moment", "second_moment"))
                  for index, (key, size) in enumerate((("a", 5), ("b", 7)))]
    return plan_bucket_layout(parameters, (GroupSpec("dp", "dp", (0,)),),
                              rank_stages={0: 0}, bucket_target_bytes=1024)


class TrainingFieldMapTests(unittest.TestCase):
    def test_transfer_order_and_arena_offsets_survive_a_cut_between_elements_of_b(self):
        layout = _two_fields()
        bucket, = layout.buckets
        gradient, _ = layout.region("a", "gradient")
        fields = TrainingFieldMap(layout)
        left = fields.bucket_interval(bucket.id, 0, 6)
        right = fields.bucket_interval(bucket.id, 6, 12)
        self.assertEqual([(part.key, part.start, part.stop) for part in left + right],
                         [("a", 0, 5), ("b", 0, 1), ("b", 1, 7)])
        self.assertEqual(fields.arena_interval(gradient.id, 0, 6), left)
        self.assertEqual(fields.arena_offsets("b", "gradient", right[0].pieces), (gradient.id, 6, 12))
        self.assertEqual(fields.to_dict()["parameters"]["b"]["wire_offset"], 5)
        with self.assertRaisesRegex(ValueError, "padding"):
            fields.bucket_interval(bucket.id, 6, 13)

    def test_physical_padding_is_excluded_from_state_views_and_transfers(self):
        layout = _two_fields()
        state, _ = layout.region("a", "state", "first_moment")
        a, b = state.regions
        # The first moment has leading, internal and trailing gaps, unlike the wire layout.
        padded = replace(state, numel=17, regions=(replace(a, offset_elements=2), replace(b, offset_elements=9)))
        layout = replace(layout, buffers=tuple(padded if buf is state else buf for buf in layout.buffers),
                         state_bytes_by_rank={0: layout.state_bytes_by_rank[0] + padded.nbytes - state.nbytes})
        fields = TrainingFieldMap(layout)
        self.assertEqual(fields.to_dict()["arenas"][state.id]["padding"], 5)
        part, = fields.arena_interval(state.id, 10, 16)
        self.assertEqual((part.key, part.start, part.stop), ("b", 1, 7))
        self.assertEqual(fields.arena_offsets("b", "state", part.pieces, state_name="first_moment"),
                         (state.id, 10, 16))
        for start, stop in ((0, 1), (6, 10), (7, 9), (16, 17)):
            with self.subTest(start=start), self.assertRaisesRegex(ValueError, "padding"):
                fields.arena_interval(state.id, start, stop)

    def test_direct_storage_keys_must_cover_one_complete_logical_field(self):
        layout = _two_fields()
        for size, split in ((13, 6), (12, 4)):
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "direct shards.*weight"):
                TrainingFieldMap(layout, {"a": ParameterShard("weight", (size,), 0, ((0, 5),)),
                                          "b": ParameterShard("weight", (size,), 0, ((split, split + 7),))})

    def test_direct_shards_share_field_definitions_but_keep_their_own_placement(self):
        states = ("first_moment", "second_moment")
        a = ParameterLayoutSpec("a", (5,), 0, "dp", owner_rank=0, dtype="float32", state_names=states)
        b = replace(a, key="b", shape=(7,), owner_rank=1, state_names=states[::-1], optimizer_state_residency="device")
        shards = {"a": ParameterShard("weight", (12,), 0, ((0, 5),)),
                  "b": ParameterShard("weight", (12,), 0, ((5, 12),))}

        def plan(second):
            return plan_bucket_layout((a, second), (GroupSpec("dp", "dp", (0, 1)),), rank_stages={0: 0, 1: 0})

        layout = plan(b)
        fields = TrainingFieldMap(layout, shards)
        self.assertEqual(set(fields.storage_keys["weight"]), {"a", "b"})
        self.assertEqual([layout.region(key, "state", states[0])[0].location for key in ("a", "b")],
                         ["cpu", "device"])
        for changed, reason in ((replace(b, dtype="bfloat16"), "dtype"),
                                (replace(b, state_names=("first_moment", "momentum")), "state names")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, f"{reason}.*weight"):
                TrainingFieldMap(plan(changed), shards)

    def test_cpu_sharing_locations_are_distinct_from_optimizer_subgroup_owners(self):
        ranks = (0, 1, 2, 3)
        subgroups = (GroupSpec("first", "optimizer_shard", (0, 1)), GroupSpec("second", "optimizer_shard", (2, 3)))
        parameters = [ParameterLayoutSpec(key, (2, 2), 0, "dp", ready_order=i,
                                          gradient_residency="cpu", residency="streamed")
                      for i, key in enumerate(("a", "b"))]
        layout = plan_bucket_layout(parameters, (GroupSpec("dp", "dp", ranks),), bucket_target_bytes=16,
            rank_stages=dict.fromkeys(ranks, 0), optimizer_shard_groups={"dp": subgroups},
            topology=ResourceTopology(dict.fromkeys(ranks, 0), (MemoryDomain("shared", ranks),)))
        report = TrainingFieldMap(layout).to_dict()
        transfer = report["transfers"][1]
        self.assertEqual((transfer["keys"], transfer["norm_owner"], transfer["owners"]), (("b",), 1, (1, 3)))
        self.assertEqual(transfer["subgroups"], [("first", 1), ("second", 3)])
        gradient, = [a for a in report["arenas"].values() if a["kind"] == "gradient"]
        self.assertEqual((gradient["ranks"], gradient["cpu_locations"]), (ranks, (0, 0, 2, 2)))

    def test_qkv_masters_are_local_but_momentum_is_recorded_once_per_task(self):
        from tests.optimizer_task_fixtures import fixture, plan

        layout = plan(*fixture(units=("qkv",), qkv=True))
        signature = layout.signature
        fields = TrainingFieldMap(layout)
        keys = ("qkv/storage/0", "qkv/storage/1")
        self.assertEqual(fields.storage_keys["qkv"], keys)
        arena, _ = layout.region(keys[0], "master")
        part, = fields.arena_interval(arena.id, 8, 16)
        self.assertEqual(part.pieces, (Piece((4, 0), (2, 0), (2, 4)),))
        self.assertEqual(fields.arena_offsets(keys[0], "master", part.pieces), (arena.id, 8, 16))
        report = fields.to_dict()
        (task_id, task), = report["optimizer_tasks"].items()
        self.assertEqual(task["states"], [{"name": "momentum", "shape": (12, 4), "dtype": "float32"}])
        self.assertNotIn("state", {a["kind"] for a in report["arenas"].values()})
        for key in keys:
            self.assertEqual(report["parameters"][key]["optimizer_tasks"], [task_id])
        task["states"].clear()
        self.assertEqual(fields.to_dict()["optimizer_tasks"][task_id]["states"][0]["shape"], (12, 4))
        self.assertEqual(layout.signature, signature)
