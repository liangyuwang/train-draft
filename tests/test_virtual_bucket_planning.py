"""VPP chunks keep whole parameters and share physical owner budgets."""
from dataclasses import replace
import unittest

from tierweave.core import GroupSpec
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.planning.buckets import plan_bucket_layout
from tierweave.training.planning.profiles import InfeasiblePlacementError


class VirtualBucketPlanningTests(unittest.TestCase):
    def setUp(self):
        self.groups = (GroupSpec("copies/a", "opaque", (0, 2)),
                       GroupSpec("copies/b", "opaque", (1, 3)))
        self.stages = {0: (0, 2), 1: (1, 3), 2: (0, 2), 3: (1, 3)}

    def parameter(self, name, stage, **kwargs):
        return ParameterLayoutSpec(name, (2, 2), stage,
                                   f"copies/{'a' if stage % 2 == 0 else 'b'}", **kwargs)

    def plan(self, parameters, **kwargs):
        return plan_bucket_layout(parameters, self.groups, rank_stages=self.stages,
                                  bucket_target_bytes=4096, **kwargs)

    def test_multiple_chunks_share_owner_loads_and_preserve_whole_matrices(self):
        parameters = tuple(self.parameter(f"matrix{stage}", stage) for stage in range(4))
        result = self.plan(parameters)
        self.assertEqual(len(result.buckets), 4)
        self.assertEqual(result.state_bytes_by_rank, {0: 32, 1: 32, 2: 32, 3: 32})
        self.assertEqual([result.bucket_for_parameter(item.key).stage for item in parameters], [0, 1, 2, 3])
        self.assertTrue(all(bucket.keys == (bucket.regions[0].key,) for bucket in result.buckets))
        self.assertTrue(all(bucket.regions[0].shape == (2, 2) for bucket in result.buckets))

    def test_owner_limits_are_not_reset_at_chunk_boundaries(self):
        parameters = (self.parameter("early", 0, owner_rank=0),
                      self.parameter("late", 2, owner_rank=0))
        with self.assertRaises(InfeasiblePlacementError):
            self.plan(parameters, state_memory_limits={0: 32, 2: 32})
        result = self.plan(parameters, state_memory_limits={0: 64, 2: 32})
        self.assertEqual(result.state_bytes_by_rank, {0: 64, 2: 0})

    def test_mixed_optimizer_and_offload_metadata_stays_per_chunk(self):
        parameters = (self.parameter("muon", 0, state_names=("momentum",), residency="streamed"),
                      self.parameter("adam", 2, state_names=("first_moment", "second_moment"),
                                     gradient_residency="cpu"))
        result = self.plan(parameters, rank_hosts={0: 0, 2: 0})
        self.assertEqual(result.bucket_for_parameter("muon").gradient_residency, "device")
        self.assertEqual(result.bucket_for_parameter("adam").gradient_residency, "cpu")
        self.assertEqual({bucket.stage for bucket in result.buckets}, {0, 2})
        self.assertEqual(sum(result.state_bytes_by_rank.values()), 80)

    def test_replica_group_must_host_the_specific_logical_stage(self):
        bad = replace(self.parameter("bad", 2), group="copies/b")
        with self.assertRaisesRegex(ValueError, "PP stage"):
            self.plan((bad,))
        self.stages[2] = (0,)
        with self.assertRaisesRegex(ValueError, "PP stage"):
            self.plan((self.parameter("missing_chunk", 2),))

    def test_layout_retains_immutable_hosted_stage_metadata(self):
        result = self.plan((self.parameter("early", 0), self.parameter("late", 2)))
        self.assertEqual(result.rank_stages, {0: (0, 2), 2: (0, 2)})
        self.assertEqual(result.to_dict()["rank_stages"], {"0": [0, 2], "2": [0, 2]})
        self.assertEqual(result.to_dict()["schema_version"], 6)
        with self.assertRaises(TypeError):
            result.rank_stages[0] = (0,)
        with self.assertRaisesRegex(ValueError, "cannot span"):
            replace(result, rank_stages={})
        with self.assertRaisesRegex(ValueError, "not hosted"):
            replace(result, rank_stages={0: (0,), 2: (0, 2)})
        with self.assertRaisesRegex(ValueError, "cover exactly"):
            replace(result, rank_stages={0: (0, 2)})

    def test_invalid_stage_sets_are_rejected(self):
        for stages in ((), (0, 0), (-1,), (True,), True, "0,2", {0, 2}):
            with self.subTest(stages=stages), self.assertRaises((TypeError, ValueError)):
                plan_bucket_layout((self.parameter("weight", 0),), self.groups,
                                   rank_stages={0: stages, 2: (0, 2)}, bucket_target_bytes=64)

    def test_singleton_stage_sequence_is_identical_to_legacy_mapping(self):
        parameters = (self.parameter("a", 0), self.parameter("b", 1))
        kwargs = dict(bucket_target_bytes=4096)
        legacy = plan_bucket_layout(parameters, self.groups,
                                    rank_stages={0: 0, 1: 1, 2: 0, 3: 1}, **kwargs)
        explicit = plan_bucket_layout(parameters, self.groups,
                                      rank_stages={0: (0,), 1: (1,), 2: (0,), 3: (1,)}, **kwargs)
        self.assertEqual(legacy.signature, explicit.signature)
        self.assertEqual(legacy.to_dict(), explicit.to_dict())


if __name__ == "__main__":
    unittest.main()
