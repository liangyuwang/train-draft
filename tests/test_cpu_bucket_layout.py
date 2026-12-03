"""CPU hierarchy regression definitions; execution is intentionally deferred."""
from __future__ import annotations

from dataclasses import replace
import unittest

from tierweave.training.state.layout import BucketHierarchy, ParameterLayoutSpec
from tierweave.core import GroupSpec, ParallelMesh
from tierweave.training.planning.buckets import plan_bucket_layout


def parameter(key, *, group="replicas", gradient="cpu", weight="streamed", owner=None, order=0):
    return ParameterLayoutSpec(key, (4, 4), 0, group, residency=weight,
                               owner_rank=owner, ready_order=order, gradient_residency=gradient)


def plan(parameters, *, groups=None, hosts=None, target=64):
    return plan_bucket_layout(
        parameters, groups or (GroupSpec("replicas", "arbitrary", (0, 1, 2, 3)),),
        rank_stages={0: 0, 1: 0, 2: 0, 3: 0}, bucket_target_bytes=target,
        rank_hosts={0: 0, 1: 0, 2: 1, 3: 1} if hosts is None else hosts,
    )


class CpuBucketLayoutTests(unittest.TestCase):
    def test_local_gradients_share_one_region_per_host_and_keep_global_owner(self):
        result = plan([parameter("a", owner=1)])
        bucket = result.bucket_for_parameter("a")
        hierarchy = result.hierarchy(bucket.id)
        self.assertEqual([group.ranks for group in hierarchy.local_groups], [(0, 1), (2, 3)])
        self.assertEqual(hierarchy.representative(0), 1)
        self.assertEqual(hierarchy.representative(2), 2)
        self.assertEqual(hierarchy.representative_group.ranks, (1, 2))
        self.assertEqual(bucket.owner_rank, 1)
        self.assertEqual(result.shared_cpu_bytes_by_host, {0: 96, 1: 96})
        self.assertEqual(result.state_bytes_by_rank, {0: 0, 1: 128, 2: 0, 3: 0})
        gradient, _ = result.region("a", "gradient")
        self.assertEqual((gradient.location, gradient.ranks), ("cpu", (0, 1, 2, 3)))

    def test_gradient_residency_is_independent_of_weight_residency(self):
        result = plan([parameter("cpu_resident", weight="resident"),
                       parameter("cpu_streamed"), parameter("device_streamed", gradient="device")], target=4096)
        self.assertEqual(len(result.buckets), 3)
        self.assertEqual(len(result.hierarchies), 2)
        self.assertEqual(result.region("cpu_resident", "gradient")[0].location, "cpu")
        self.assertEqual(result.region("cpu_resident", "resident")[0].location, "device")
        self.assertEqual(result.region("device_streamed", "gradient")[0].location, "device")
        with self.assertRaises(KeyError):
            result.hierarchy(result.bucket_for_parameter("device_streamed").id)

    def test_representatives_balance_across_other_host_and_reuse_groups(self):
        result = plan([parameter("a", owner=0, order=0), parameter("b", owner=0, order=1)])
        self.assertEqual([item.representative(2) for item in result.hierarchies], [2, 3])
        self.assertEqual(len([group for group in result.cpu_groups if group.kind == "cpu_dp_local"]), 2)
        self.assertEqual([bucket.regions[0].shape for bucket in result.buckets], [(4, 4), (4, 4)])

    def test_expert_replica_group_has_single_local_contributor(self):
        result = plan([parameter("expert", group="edp")], groups=(GroupSpec("edp", "custom", (1, 3)),))
        hierarchy = result.hierarchies[0]
        self.assertEqual([group.ranks for group in hierarchy.local_groups], [(1,), (3,)])
        self.assertEqual(hierarchy.representative_group.ranks, (1, 3))

    def test_noncontiguous_rank_topology_is_used_without_rank_arithmetic(self):
        result = plan([parameter("a", owner=2)], hosts={0: 8, 1: 9, 2: 8, 3: 9})
        hierarchy = result.hierarchies[0]
        self.assertEqual(hierarchy.local_group(2).ranks, (0, 2))
        self.assertEqual(hierarchy.representative(0), 2)
        self.assertEqual(result.shared_cpu_bytes_by_host, {8: 96, 9: 96})
        self.assertEqual(ParallelMesh(2, 2).rank_hosts, {0: 0, 1: 0, 2: 1, 3: 1})

    def test_topology_and_residency_are_validated_and_signed(self):
        result = plan([parameter("a")])
        changed = plan([parameter("a")], hosts={0: 0, 1: 1, 2: 2, 3: 3})
        self.assertNotEqual(result.signature, changed.signature)
        with self.assertRaisesRegex(ValueError, "rank_hosts"):
            plan_bucket_layout([parameter("a")], (GroupSpec("replicas", "custom", (0, 1)),),
                               rank_stages={0: 0, 1: 0}, bucket_target_bytes=64)
        with self.assertRaisesRegex(ValueError, "cover"):
            plan([parameter("a")], hosts={0: 0})
        with self.assertRaisesRegex(ValueError, "gradient_residency"):
            parameter("bad", gradient="automatic")
        with self.assertRaisesRegex(ValueError, "exactly one hierarchy"):
            replace(result, hierarchies=())
        hierarchy = result.hierarchies[0]
        wrong = BucketHierarchy(hierarchy.bucket_id,
                                (GroupSpec("wrong", "cpu_dp_local", (0, 2)),
                                 GroupSpec("other", "cpu_dp_local", (1, 3))), (0, 1))
        with self.assertRaisesRegex(ValueError, "cross shared-memory domains"):
            replace(result, hierarchies=(wrong,))


if __name__ == "__main__":
    unittest.main()
