"""Pure metadata regression definitions; no tensor runtime is required."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json
import unittest

from tierweave.core.communication import GroupSpec
from tierweave.training.state.layout import BucketLayout, ParameterLayoutSpec, PersistentBufferSpec
from tierweave.core.storage import ParameterRegion
from tierweave.training.planning.buckets import plan_bucket_layout
from tierweave.training.planning.profiles import InfeasiblePlacementError


def parameter(key, *, shape=(2, 2), stage=0, group="replicas", dtype="bfloat16",
              residency="resident", state_names=("momentum",), owner_rank=None,
              ready_order=0, optimizer_seconds=None):
    return ParameterLayoutSpec(key, shape, stage, group, dtype, residency, state_names,
                               owner_rank, optimizer_seconds, ready_order)


def plan(parameters, *, target=32, groups=None, stages=None, limits=None, balance="state_bytes"):
    return plan_bucket_layout(parameters, groups or (GroupSpec("replicas", "custom", (0, 1)),),
        rank_stages={0: 0, 1: 0} if stages is None else stages,
        bucket_target_bytes=target, state_memory_limits=limits, balance_by=balance)


class BucketOwnershipTests(unittest.TestCase):
    def test_reduction_device_partitions_buckets_without_moving_device_accumulators(self):
        original = tuple(parameter(key) for key in ("a", "b", "c"))
        baseline = plan(original, target=1024)
        selected = (original[0], replace(original[1], gradient_reduction_device="cpu"),
                    replace(original[2], gradient_reduction_device="device"))
        result = plan(selected, target=1024)
        self.assertCountEqual([b.keys for b in result.buckets], [("a", "c"), ("b",)])
        self.assertNotEqual(result.signature, baseline.signature)
        for b in result.buckets:
            self.assertEqual(b.host_gradient_reduction, b.keys == ("b",))
            self.assertEqual(b.gradient_residency, "device")
        self.assertFalse(result.hierarchies)
        self.assertTrue(all(arena.location == "device" for arena in result.buffers if arena.kind == "gradient"))
        self.assertEqual(plan(tuple(replace(p, gradient_reduction_device="device") for p in original),
                              target=1024).signature, baseline.signature)

    def test_default_bucket_holds_256_mib_of_gradient_storage(self):
        # Two 128 MiB FP32 gradients fit exactly. The BF16 compute weights
        # and the optimizer state do not contribute to the target.
        items = [parameter("a", shape=(1 << 25,)), parameter("b", shape=(1 << 25,)), parameter("c", shape=(1,))]
        layout = plan_bucket_layout(items, (GroupSpec("replicas", "custom", (0,)),), rank_stages={0: 0})
        self.assertEqual([bucket.keys for bucket in layout.buckets], [("a", "b"), ("c",)])

    def test_whole_buckets_are_owner_units_and_multiple_buckets_share_a_shard(self):
        result = plan([parameter(f"p{index}", ready_order=index) for index in range(6)])
        self.assertEqual([bucket.keys for bucket in result.buckets], [("p0", "p1"), ("p2", "p3"), ("p4", "p5")])
        self.assertEqual([bucket.owner_rank for bucket in result.buckets], [0, 1, 0])
        self.assertEqual(result.state_bytes_by_rank, {0: 128, 1: 64})
        shard = next(item for item in result.shards if item.owner_rank == 0)
        self.assertEqual(shard.bucket_ids, ("bucket0", "bucket2"))
        self.assertEqual(result.parameter_order, tuple(f"p{index}" for index in range(6)))
        self.assertEqual([placement.owner_rank for placement in result.placements], [0, 0, 1, 1, 0, 0])

    def test_shared_global_rank_loads_include_more_constrained_domains_first(self):
        groups = (GroupSpec("wide", "arbitrary", (0, 1)), GroupSpec("narrow", "arbitrary", (0,)))
        result = plan([parameter("dense", group="wide"), parameter("expert", group="narrow")], groups=groups)
        self.assertEqual(result.bucket_for_parameter("expert").owner_rank, 0)
        self.assertEqual(result.bucket_for_parameter("dense").owner_rank, 1)
        self.assertEqual(result.state_bytes_by_rank, {0: 32, 1: 32})
        self.assertEqual(len(result.buckets), 2)

    def test_explicit_owner_constraints_remain_whole_bucket_constraints(self):
        result = plan([parameter("a", owner_rank=1), parameter("b"), parameter("c", owner_rank=0)], target=1024)
        self.assertEqual([bucket.keys for bucket in result.buckets], [("a", "b"), ("c",)])
        self.assertEqual([bucket.owner_rank for bucket in result.buckets], [1, 0])
        with self.assertRaisesRegex(ValueError, "outside its replica group"):
            plan([parameter("bad", owner_rank=9)])

    def test_shape_is_never_split_even_when_larger_than_target(self):
        result = plan([parameter("batched_matrices", shape=(3, 8, 4)), parameter("small")], target=16)
        bucket = result.bucket_for_parameter("batched_matrices")
        self.assertEqual(bucket.keys, ("batched_matrices",))
        self.assertEqual(bucket.regions[0].shape, (3, 8, 4))
        self.assertEqual(bucket.numel, 96)
        self.assertEqual(bucket.wire_shape, (96,))

    def test_memory_rejection_is_explicit_and_smaller_whole_buckets_can_fit(self):
        items = [parameter("a"), parameter("b")]
        with self.assertRaisesRegex(InfeasiblePlacementError, "smaller bucket_target_bytes"):
            plan(items, target=32, limits={0: 32, 1: 32})
        result = plan(items, target=16, limits={0: 32, 1: 32})
        self.assertEqual(result.state_bytes_by_rank, {0: 32, 1: 32})
        with self.assertRaises(InfeasiblePlacementError):
            plan([parameter("whole", shape=(4, 4))], target=1, limits={0: 32, 1: 32})

    def test_time_balance_uses_supplied_estimates_and_rejects_unknowns(self):
        items = [parameter("a", optimizer_seconds=4), parameter("b", optimizer_seconds=3),
                 parameter("c", optimizer_seconds=1)]
        result = plan(items, target=16, balance="compute_seconds")
        self.assertEqual(result.seconds_by_rank, {0: 4.0, 1: 4.0})
        with self.assertRaisesRegex(ValueError, "requires optimizer_seconds"):
            plan([parameter("unknown")], balance="compute_seconds")
        unknown = plan([parameter("unknown")])
        self.assertIsNone(unknown.seconds_by_rank[0])
        self.assertEqual(unknown.seconds_by_rank[1], 0.0)

    def test_replica_domains_use_explicit_stage_mapping_and_no_group_name_rules(self):
        groups = (GroupSpec("first", "custom", (0, 2)), GroupSpec("second", "custom", (1, 3)))
        result = plan([parameter("a", group="first"), parameter("b", stage=1, group="second")],
                      groups=groups, stages={0: 0, 1: 1, 2: 0, 3: 1})
        self.assertEqual([bucket.stage for bucket in result.buckets], [0, 1])
        with self.assertRaisesRegex(ValueError, "PP stage"):
            plan([parameter("bad", group="cross")], groups=(GroupSpec("cross", "custom", (0, 1)),),
                 stages={0: 0, 1: 1})
        with self.assertRaisesRegex(ValueError, "PP stage"):
            plan([parameter("missing_rank")], stages={0: 0})


class PackedBufferTests(unittest.TestCase):
    def test_multiple_buckets_share_contiguous_compatible_replica_arenas(self):
        result = plan([parameter(f"p{index}", ready_order=index) for index in range(4)], target=16)
        backing = [buffer for buffer in result.buffers if buffer.kind == "backing"]
        self.assertEqual(len(backing), 1)
        self.assertEqual(backing[0].numel, 16)
        self.assertEqual([region.offset_elements for region in backing[0].regions], [0, 4, 8, 12])
        for key in result.parameter_order:
            arena, absolute = result.region(key, "gradient")
            _, weight = result.region(key, "backing")
            self.assertEqual(absolute.offset_elements, weight.offset_elements)
            self.assertEqual(arena.dtype, "float32")
            self.assertEqual(result.bucket_for_parameter(key).regions[0].offset_elements, 0)

    def test_mixed_optimizer_state_arenas_are_owner_only_and_compact(self):
        result = plan([
            parameter("muon", owner_rank=0),
            parameter("adam", shape=(3,), state_names=("first_moment", "second_moment"), owner_rank=0),
        ], target=64)
        self.assertEqual(len(result.buckets), 1)
        master, master_region = result.region("muon", "master")
        self.assertEqual(master.numel, 7)
        self.assertEqual(master.ranks, (0,))
        _, adam_master = result.region("adam", "master")
        # Deterministic equal-ready ordering is by key, so Adam comes first.
        self.assertEqual(adam_master.offset_elements, 0)
        self.assertEqual(master_region.offset_elements, 3)
        momentum, momentum_region = result.region("muon", "state", "momentum")
        first, first_region = result.region("adam", "state", "first_moment")
        self.assertEqual((momentum.numel, momentum_region.offset_elements), (4, 0))
        self.assertEqual((first.numel, first_region.offset_elements), (3, 0))
        self.assertEqual(result.state_bytes_by_rank, {0: 68, 1: 0})
        self.assertFalse(any(buffer.kind in {"master", "state"} for buffer in result.buffers_for_rank(1)))

    def test_dtype_residency_and_stage_do_not_share_incompatible_arenas(self):
        result = plan([parameter("resident"), parameter("streamed", residency="streamed"),
                       parameter("fp32", dtype="float32")], target=4096)
        self.assertEqual(len(result.buckets), 3)
        self.assertEqual(len([item for item in result.buffers if item.kind == "backing"]), 3)
        with self.assertRaises(KeyError):
            result.region("streamed", "resident")
        arena, _ = result.region("resident", "backing")
        self.assertEqual(arena.nbytes, 8)
        arena, _ = result.region("fp32", "backing")
        self.assertEqual(arena.nbytes, 16)

    def test_plan_snapshots_inputs_and_has_stable_json_signature(self):
        shape, names = [2, 2], ["momentum"]
        first = parameter("a", shape=shape, state_names=names)
        shape.append(7)
        names.append("unexpected")
        result = plan([first, parameter("b")])
        reordered = plan([parameter("b"), first])
        self.assertEqual(result.signature, reordered.signature)
        self.assertEqual(len(result.signature), 64)
        self.assertEqual(json.loads(json.dumps(result.to_dict())), result.to_dict())
        exported = result.to_dict()
        exported["buffers"][0]["regions"][0]["offset_elements"] = 100
        self.assertEqual(result.signature, reordered.signature)
        with self.assertRaises(TypeError):
            result.state_bytes_by_rank[0] = 100
        with self.assertRaises(FrozenInstanceError):
            result.buckets[0].owner_rank = 1

    def test_malformed_regions_and_noncontiguous_bucket_arenas_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            ParameterRegion("a", 0, 3, (2, 2))
        with self.assertRaisesRegex(ValueError, "nonoverlapping"):
            PersistentBufferSpec("bad", "gradient", "float32", 8, (0,),
                (ParameterRegion("a", 0, 4, (2, 2)), ParameterRegion("b", 2, 4, (2, 2))))
        with self.assertRaisesRegex(ValueError, "contiguous"):
            BucketLayout("bad", ("a",), "replicas", 0, 0, "float32", "resident", 4,
                         (ParameterRegion("a", 1, 4, (2, 2)),))
        result = plan([parameter("a"), parameter("b")])
        buffers = list(result.buffers)
        original = next(item for item in buffers if item.kind == "backing")
        bad = replace(original, numel=12, regions=(original.regions[0],
            replace(original.regions[1], offset_elements=8)))
        buffers[buffers.index(original)] = bad
        with self.assertRaisesRegex(ValueError, "contiguous"):
            replace(result, buffers=tuple(buffers))

    def test_invalid_metadata_and_duplicate_keys_fail_before_planning(self):
        for options in ({"owner_rank": True}, {"ready_order": -1}, {"optimizer_seconds": float("inf")},
                        {"state_names": ("momentum", "momentum")}, {"shape": (0, 2)}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                parameter("bad", **options)
        with self.assertRaisesRegex(ValueError, "unique"):
            plan([parameter("same"), parameter("same")])
        with self.assertRaises(ValueError):
            plan([parameter("a")], target=True)
        with self.assertRaisesRegex(ValueError, "exactly"):
            plan([parameter("a")], limits={0: 32})


if __name__ == "__main__":
    unittest.main()
