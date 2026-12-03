"""Whole-parameter optimizer sharding scope and independent CPU sharing plans."""
from dataclasses import replace
import json
import unittest

from tierweave.core.communication import GroupSpec
from tierweave.core.storage import ParameterRegion
from tierweave.core.topology import MemoryDomain, ResourceTopology
from tierweave.training import OptimizerOwnership
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.planning.buckets import plan_bucket_layout
from tierweave.training.planning.profiles import InfeasiblePlacementError


REPLICAS = GroupSpec("replicas", "dp", (0, 1, 2, 3))
SUBGROUPS = (GroupSpec("first", "optimizer_shard", (0, 1)),
             GroupSpec("second", "optimizer_shard", (2, 3)))


def parameter(key="weight", **kwargs):
    return ParameterLayoutSpec(key, kwargs.pop("shape", (2, 2)), 0, "replicas", **kwargs)


def plan(parameters=None, *, subgroups=SUBGROUPS, **kwargs):
    return plan_bucket_layout(parameters or (parameter(),), (REPLICAS,),
                              rank_stages={rank: 0 for rank in REPLICAS.ranks}, bucket_target_bytes=16,
                              optimizer_shard_groups=None if subgroups is None else {"replicas": subgroups},
                              **kwargs)


def merged_shared_arenas(*, compatible, first_kind="backing", explicit_locations=True):
    """Describe an externally supplied arena shared by two replica groups."""
    replicas = (GroupSpec("A", "dp", REPLICAS.ranks), GroupSpec("B", "dp", REPLICAS.ranks))
    second = (SUBGROUPS if compatible else (
        GroupSpec("even", "optimizer_shard", (0, 2)), GroupSpec("odd", "optimizer_shard", (1, 3))))
    original = plan_bucket_layout(
        tuple(ParameterLayoutSpec(key, (2, 2), 0, group, gradient_residency="cpu", residency="streamed")
              for key, group in (("a", "A"), ("b", "B"))),
        replicas, rank_stages={rank: 0 for rank in REPLICAS.ranks}, bucket_target_bytes=16,
        optimizer_shard_groups={"A": SUBGROUPS, "B": second},
        topology=ResourceTopology({rank: 0 for rank in REPLICAS.ranks},
                                  (MemoryDomain("shared", REPLICAS.ranks),)),
    )
    buffers = []
    kinds = (first_kind, "gradient" if first_kind == "backing" else "backing")
    for kind in kinds:
        first, _ = original.region("a", kind)
        buffers.append(replace(first, id=f"merged/{kind}", numel=8,
            regions=(ParameterRegion("a", 0, 4, (2, 2)), ParameterRegion("b", 4, 4, (2, 2))),
            cpu_locations=first.cpu_locations if explicit_locations else ()))
    buffers.extend(buffer for buffer in original.buffers if buffer.kind not in kinds)
    return original, tuple(buffers)


class OptimizerShardLayoutTests(unittest.TestCase):
    def test_default_keeps_single_owner_and_original_serialization(self):
        legacy = plan(subgroups=None)
        explicit_empty = plan_bucket_layout((parameter(),), (REPLICAS,),
            rank_stages={rank: 0 for rank in REPLICAS.ranks}, bucket_target_bytes=16,
            optimizer_shard_groups={})
        self.assertEqual(legacy.signature, explicit_empty.signature)
        self.assertEqual(legacy.to_dict()["schema_version"], 5)
        self.assertNotIn("optimizer_owners", legacy.to_dict()["buckets"][0])
        self.assertEqual(legacy.optimizer_groups, ())
        bucket = legacy.buckets[0]
        self.assertEqual(bucket.owner_ranks, (bucket.owner_rank,))
        self.assertEqual(bucket.cpu_route_for(3), bucket.id)
        self.assertIsNone(bucket.owner_group)
        self.assertIsNone(bucket.optimizer_group_for(3))

    def test_each_subgroup_shards_whole_units_and_owns_one_state_replica(self):
        result = plan(tuple(parameter(f"p{index}", ready_order=index) for index in range(4)))
        self.assertEqual(result.state_bytes_by_rank, {0: 64, 1: 64, 2: 64, 3: 64})
        self.assertEqual([bucket.owner_ranks for bucket in result.buckets], [(0, 2), (1, 3), (0, 2), (1, 3)])
        for bucket in result.buckets:
            self.assertEqual(len(bucket.optimizer_owners), 2)
            self.assertIn(bucket.owner_rank, bucket.owner_ranks)
            for rank in REPLICAS.ranks:
                selected = SUBGROUPS[0 if rank < 2 else 1]
                self.assertEqual(bucket.optimizer_group_for(rank), selected)
                self.assertIn(bucket.owner_for(rank), selected.ranks)
            for key in bucket.keys:
                self.assertEqual(result.region(key, "master")[0].ranks, bucket.owner_ranks)
                self.assertEqual(result.region(key, "state", "momentum")[0].ranks, bucket.owner_ranks)
        self.assertEqual(len(result.parameters), 4)
        self.assertEqual(len(result.shards), 2)
        self.assertEqual(result.placements[0].optimizer_owners, result.buckets[0].optimizer_owners)
        self.assertEqual(result.placements[0].owner_for(3), 2)
        self.assertEqual({group.ranks for group in result.optimizer_groups}, {(0, 1), (2, 3), (0, 2), (1, 3)})

    def test_explicit_owner_remains_canonical_even_in_later_subgroup(self):
        result = plan((parameter(owner_rank=3),))
        bucket = result.buckets[0]
        self.assertEqual(bucket.owner_rank, 3)
        self.assertEqual(bucket.owner_for(2), 3)
        self.assertEqual(bucket.owner_ranks, (0, 3))
        self.assertEqual(bucket.owner_group.ranks, (0, 3))
        self.assertEqual(bucket.owner_group.name, "optimizer/owners/replicas/0,3")

    def test_full_parameter_matrices_are_never_split(self):
        result = plan((parameter(shape=(3, 8, 4)),))
        self.assertEqual(result.buckets[0].regions[0].shape, (3, 8, 4))
        self.assertEqual(result.buckets[0].numel, 96)
        self.assertEqual(sum(result.state_bytes_by_rank.values()), 2 * 96 * 8)
        with self.assertRaises(InfeasiblePlacementError):
            plan((parameter(shape=(3, 8, 4)),), state_memory_limits={rank: 700 for rank in REPLICAS.ranks})

    def test_state_limits_and_timing_include_all_replicas(self):
        result = plan((parameter(optimizer_seconds=2.0),), balance_by="compute_seconds")
        self.assertEqual(sum(result.seconds_by_rank.values()), 4.0)
        self.assertEqual(sum(result.state_bytes_by_rank.values()), 64)
        with self.assertRaises(InfeasiblePlacementError):
            plan(state_memory_limits={0: 32, 1: 32, 2: 0, 3: 0})

    def test_partition_validation_rejects_missing_overlapping_and_unknown_ranks(self):
        invalid = ((), (GroupSpec("only", "optimizer_shard", (0, 1)),),
                   (GroupSpec("a", "optimizer_shard", (0, 1)), GroupSpec("b", "optimizer_shard", (1, 2, 3))),
                   (GroupSpec("a", "optimizer_shard", (0, 1)), GroupSpec("b", "optimizer_shard", (2, 3, 4))),
                   (GroupSpec("same", "optimizer_shard", (0, 1)), GroupSpec("same", "optimizer_shard", (2, 3))),
                   (GroupSpec("a", "optimizer_shard", (1, 0)), GroupSpec("b", "optimizer_shard", (2, 3))))
        for groups in invalid:
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                plan(subgroups=groups)
        with self.assertRaisesRegex(ValueError, "unknown or unused"):
            plan_bucket_layout((parameter(),), (REPLICAS,), rank_stages={rank: 0 for rank in REPLICAS.ranks},
                               bucket_target_bytes=16, optimizer_shard_groups={"missing": SUBGROUPS})
        with self.assertRaises(ValueError):
            OptimizerOwnership(SUBGROUPS[0], 3)

    def test_scope_metadata_is_signed_and_order_is_canonical(self):
        result = plan()
        self.assertEqual(result.signature, plan(subgroups=tuple(reversed(SUBGROUPS))).signature)
        self.assertNotEqual(result.signature, plan(subgroups=None).signature)
        self.assertEqual(result.to_dict()["schema_version"], 7)
        self.assertEqual(json.loads(json.dumps(result.to_dict())), result.to_dict())
        with self.assertRaisesRegex(ValueError, "partition"):
            replace(result, buckets=(replace(result.buckets[0], optimizer_owners=(
                OptimizerOwnership(SUBGROUPS[0], result.buckets[0].owner_rank),)),))

    def test_cpu_sharing_refines_accumulation_by_scope_without_changing_topology(self):
        topology = ResourceTopology({rank: 0 for rank in REPLICAS.ranks},
                                    (MemoryDomain("shared", REPLICAS.ranks),))
        result = plan((parameter(gradient_residency="cpu", residency="streamed"),), topology=topology)
        self.assertEqual(result.topology.accumulation_groups, (REPLICAS.ranks,))
        hierarchy = result.hierarchies[0]
        self.assertEqual(tuple(group.ranks for group in hierarchy.local_groups), ((0, 1), (2, 3)))
        self.assertEqual(result.shared_cpu_bytes_by_domain, {"shared": 48})
        self.assertEqual(result.cpu_bytes_by_domain, {"shared": 112})
        gradient, _ = result.region("weight", "gradient")
        self.assertEqual(gradient.cpu_locations, (0, 0, 2, 2))
        routes = result.cpu_communication_plan().routes
        self.assertEqual(len(routes), 2)
        for binding in result.buckets[0].optimizer_owners:
            route = result.cpu_communication_plan().route(result.buckets[0].cpu_route_for(binding.owner_rank))
            self.assertEqual((route.group, route.root_rank), (binding.group, binding.owner_rank))
            self.assertEqual(route.local_groups[0].ranks, binding.group.ranks)
        self.assertTrue(set(result.optimizer_groups).issubset(result.cpu_groups))

    def test_cpu_scope_can_cross_physical_accumulation_domains(self):
        groups = (GroupSpec("even", "optimizer_shard", (0, 2)), GroupSpec("odd", "optimizer_shard", (1, 3)))
        result = plan((parameter(gradient_residency="cpu"),), subgroups=groups,
                      rank_hosts={0: 0, 1: 0, 2: 1, 3: 1})
        self.assertEqual(tuple(group.ranks for group in result.hierarchies[0].local_groups),
                         ((0,), (1,), (2,), (3,)))
        for route in result.cpu_communication_plan().routes:
            self.assertEqual(len(route.local_groups), 2)
            self.assertEqual(route.representative_group.ranks, route.group.ranks)
        self.assertEqual(result.shared_cpu_bytes_by_domain, {"host/0": 48, "host/1": 48})

    def test_shared_arena_rejects_later_regions_with_different_optimizer_partition(self):
        for first_kind in ("backing", "gradient"):
            for explicit_locations in (True, False):
                with self.subTest(first_kind=first_kind, explicit_locations=explicit_locations):
                    original, buffers = merged_shared_arenas(
                        compatible=False, first_kind=first_kind, explicit_locations=explicit_locations)
                    with self.assertRaisesRegex(ValueError, "same accumulation partition"):
                        replace(original, buffers=buffers)

    def test_shared_arena_accepts_different_replica_groups_with_identical_sharing(self):
        for explicit_locations in (True, False):
            with self.subTest(explicit_locations=explicit_locations):
                original, buffers = merged_shared_arenas(compatible=True, explicit_locations=explicit_locations)
                result = replace(original, buffers=buffers)
                self.assertEqual(result.cpu_bytes_by_domain, original.cpu_bytes_by_domain)
                for key in ("a", "b"):
                    for kind in ("backing", "gradient"):
                        buffer, _ = result.region(key, kind)
                        self.assertEqual(buffer.id, f"merged/{kind}")
                        self.assertEqual(buffer.cpu_locations, (0, 0, 2, 2))

    def test_merged_shared_arena_still_requires_valid_allocation_targets(self):
        original, buffers = merged_shared_arenas(compatible=True)
        buffers = tuple(replace(buffer, cpu_locations=(2, 2, 0, 0))
                        if buffer.kind in ("backing", "gradient") else buffer for buffer in buffers)
        with self.assertRaisesRegex(ValueError, "allocation target"):
            replace(original, buffers=buffers)

    def test_cpu_domain_capacity_counts_refined_sharing_and_every_state_copy(self):
        for capacity, succeeds in ((100, False), (112, True)):
            topology = ResourceTopology({rank: 0 for rank in REPLICAS.ranks},
                (MemoryDomain("shared", REPLICAS.ranks, capacity_bytes=capacity),))
            if succeeds:
                result = plan((parameter(gradient_residency="cpu", residency="streamed"),), topology=topology)
                self.assertEqual(result.cpu_bytes_by_domain["shared"], 112)
            else:
                with self.assertRaises(InfeasiblePlacementError):
                    plan((parameter(gradient_residency="cpu", residency="streamed"),), topology=topology)

    def test_singleton_scopes_replicate_state_on_every_rank(self):
        groups = tuple(GroupSpec(f"rank{rank}", "optimizer_shard", (rank,)) for rank in REPLICAS.ranks)
        result = plan((parameter(master_weight_residency="device", optimizer_state_residency="device"),),
                      subgroups=groups)
        self.assertEqual(result.buckets[0].owner_ranks, REPLICAS.ranks)
        self.assertEqual(result.state_bytes_by_rank, {rank: 32 for rank in REPLICAS.ranks})
        self.assertEqual(result.device_bytes_by_rank, {rank: 56 for rank in REPLICAS.ranks})


if __name__ == "__main__":
    unittest.main()
