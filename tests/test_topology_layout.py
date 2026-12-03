"""Shared-domain layout and capacity definitions; runtime execution is deferred."""
from dataclasses import replace
import unittest

from tierweave.training.state.layout import BucketHierarchy, ParameterLayoutSpec
from tierweave.core import GroupSpec
from tierweave.core.topology import MemoryDomain, ResourceTopology, TopologyLink
from tierweave.training.planning.profiles import InfeasiblePlacementError
from tierweave.training.planning.buckets import plan_bucket_layout


def parameter(key="weight", *, group="replicas", owner=None, gradient="cpu"):
    return ParameterLayoutSpec(key, (4, 4), 0, group, owner_rank=owner,
                               residency="streamed", gradient_residency=gradient)


def plan(parameters, topology, *, groups=None, **kwargs):
    return plan_bucket_layout(
        parameters, groups or (GroupSpec("replicas", "arbitrary", (0, 1, 2, 3)),),
        rank_stages={rank: 0 for rank in range(4)}, bucket_target_bytes=64,
        topology=topology, **kwargs,
    )


class TopologyLayoutTests(unittest.TestCase):
    def test_coherent_domain_can_preserve_smaller_accumulation_partials(self):
        topology = ResourceTopology({0: 0, 1: 0, 2: 1, 3: 1}, (
            MemoryDomain("fabric", (0, 1, 2, 3), backend="fabric", capacity_bytes=320),
        ), accumulation_groups=((0, 1), (2, 3)))
        result = plan((parameter(owner=0),), topology)
        self.assertEqual(tuple(group.ranks for group in result.hierarchies[0].local_groups), ((0, 1), (2, 3)))
        self.assertEqual(result.region("weight", "backing")[0].cpu_locations, (0, 0, 2, 2))
        self.assertEqual(result.shared_cpu_bytes_by_domain, {"fabric": 192})
        self.assertEqual(result.cpu_bytes_by_domain, {"fabric": 320})
        self.assertEqual(result.cpu_bytes_by_location, {0: 224, 2: 96})
        limited = replace(topology, cpu_domains=(replace(topology.cpu_domains[0], capacity_bytes=319),))
        with self.assertRaises(InfeasiblePlacementError):
            plan((parameter(owner=0),), limited)

    def test_complete_costs_choose_one_shared_target_for_the_entire_merged_arena(self):
        links = tuple(TopologyLink("cpu", source, target, 1000 if 2 in (source, target) else 1)
                      for source in range(4) for target in range(4) if source != target)
        topology = ResourceTopology({}, (MemoryDomain("fabric", (0, 1, 2, 3), backend="fabric"),), links)
        result = plan((parameter("a", owner=0), parameter("b", owner=0)), topology)
        first, region = result.region("a", "backing")
        second, next_region = result.region("b", "backing")
        self.assertEqual(first.id, second.id)
        self.assertEqual(first.numel, 32)
        self.assertEqual(next_region.offset_elements, region.offset_elements + region.numel)
        self.assertEqual(first.cpu_locations, (2, 2, 2, 2))
        self.assertEqual(result.region("a", "gradient")[0].cpu_locations, first.cpu_locations)
        self.assertEqual(result.buckets[0].owner_rank, 0)
        self.assertEqual(result.hierarchies[0].representative(2), 0)
        self.assertEqual(result.cpu_bytes_by_location, {0: 256, 2: 192})
        self.assertEqual(result.to_dict()["cpu_bytes_by_location"], {"0": 256, "2": 192})

    def test_partial_costs_do_not_bias_target_selection_against_unknown_paths(self):
        links = tuple(TopologyLink("cpu", source, target, 1000 if 2 in (source, target) else 1)
                      for source in range(4) for target in range(4) if source != target and (source, target) != (0, 3))
        topology = ResourceTopology({}, (MemoryDomain("fabric", (0, 1, 2, 3), backend="fabric"),), links)
        result = plan((parameter(owner=0),), topology)
        self.assertEqual(result.region("weight", "backing")[0].cpu_locations, (0, 0, 0, 0))

    def test_overflowed_transfer_estimates_disable_cost_comparison(self):
        links = tuple(TopologyLink("cpu", source, target,
                                   1e-308 if (source, target) == (0, 3) else 1000 if 2 in (source, target) else 1)
                      for source in range(4) for target in range(4) if source != target)
        topology = ResourceTopology({}, (MemoryDomain("fabric", (0, 1, 2, 3), backend="fabric"),), links)
        result = plan((parameter(owner=0),), topology)
        self.assertEqual(result.region("weight", "backing")[0].cpu_locations, (0, 0, 0, 0))

    def test_device_owner_costs_break_balanced_ties_without_overriding_load(self):
        topology = ResourceTopology.from_hosts({rank: rank for rank in range(4)})
        links = tuple(TopologyLink("device", source, target, 1000 if 2 in (source, target) else 1)
                      for source in range(4) for target in range(4) if source != target)
        result = plan((parameter("a", gradient="device"), parameter("b", gradient="device")),
                      replace(topology, links=links))
        self.assertEqual([bucket.owner_rank for bucket in result.buckets], [2, 0])
        partial = replace(topology, links=tuple(link for link in links if (link.source, link.target) != (0, 3)))
        fallback = plan((parameter(gradient="device"),), partial)
        self.assertEqual(fallback.buckets[0].owner_rank, 0)

    def test_cpu_owner_costs_use_only_selected_accumulation_representatives(self):
        links = tuple(TopologyLink("cpu", source, target, 1000 if 2 in (source, target) else 1)
                      for source in range(4) for target in range(4) if source != target)
        topology = ResourceTopology({}, (MemoryDomain("fabric", (0, 1, 2, 3), backend="fabric"),),
                                    links, accumulation_groups=((0,), (1,), (2,), (3,)))
        result = plan((parameter(),), topology)
        self.assertEqual(result.buckets[0].owner_rank, 2)
        self.assertEqual(result.hierarchies[0].representatives, (0, 1, 2, 3))
        self.assertEqual(result.region("weight", "backing")[0].cpu_locations, (0, 1, 2, 3))
        self.assertEqual(result.cpu_bytes_by_domain, {"fabric": 512})

    def test_representative_costs_preserve_work_balancing_and_owner_membership(self):
        links = tuple(TopologyLink("cpu", source, target, 1000 if 2 in (source, target) else 1)
                      for source in range(4) for target in range(4) if source != target)
        topology = ResourceTopology({}, (MemoryDomain("fabric", (0, 1, 2, 3), backend="fabric"),),
                                    links, accumulation_groups=((0,), (1, 2, 3)))
        result = plan((parameter("a", owner=0), parameter("b", owner=0)), topology)
        self.assertEqual([hierarchy.representatives for hierarchy in result.hierarchies], [(0, 2), (0, 1)])
        self.assertEqual(result.region("a", "backing")[0].cpu_locations, (0, 2, 2, 2))

    def test_allocation_vectors_are_checked_and_legacy_omissions_are_normalized(self):
        topology = ResourceTopology.from_hosts({0: 0, 1: 0, 2: 1, 3: 1})
        result = plan((parameter(),), topology)
        backing, _ = result.region("weight", "backing")
        with self.assertRaisesRegex(ValueError, "allocation target"):
            replace(result, buffers=tuple(replace(buffer, cpu_locations=(2, 2, 2, 2)) if buffer.id == backing.id
                                          else buffer for buffer in result.buffers))
        with self.assertRaisesRegex(ValueError, "same CPU locations"):
            replace(result, buffers=tuple(replace(buffer, cpu_locations=(1, 1, 2, 2)) if buffer.id == backing.id
                                          else buffer for buffer in result.buffers))
        legacy = replace(result, buffers=tuple(replace(buffer, cpu_locations=()) for buffer in result.buffers))
        self.assertEqual(legacy.signature, result.signature)
        self.assertEqual(legacy.region("weight", "gradient")[0].cpu_location(1), 0)
        with self.assertRaises(KeyError):
            backing.cpu_location(4)

    def test_cross_host_domain_shares_one_partial_and_preserves_global_owner(self):
        topology = ResourceTopology({0: 0, 1: 0, 2: 1, 3: 1}, (
            MemoryDomain("supernode", (0, 1, 2, 3), backend="coherent_fabric"),
        ))
        result = plan((parameter(owner=2),), topology)
        hierarchy = result.hierarchies[0]
        self.assertEqual(tuple(group.ranks for group in hierarchy.local_groups), ((0, 1, 2, 3),))
        self.assertEqual(hierarchy.representatives, (2,))
        self.assertEqual(hierarchy.representative_group.ranks, (2,))
        self.assertEqual(result.buckets[0].owner_rank, 2)
        self.assertEqual(result.shared_cpu_bytes_by_domain, {"supernode": 96})
        self.assertEqual(result.cpu_bytes_by_domain, {"supernode": 224})
        with self.assertRaisesRegex(ValueError, "spans physical hosts"):
            _ = result.shared_cpu_bytes_by_host
        document = result.to_dict()
        self.assertIsNone(document["shared_cpu_bytes_by_host"])
        self.assertEqual(document["cpu_bytes_by_domain"], {"supernode": 224})
        self.assertEqual(document["topology"]["cpu_domains"][0]["backend"], "coherent_fabric")

    def test_one_host_can_contain_distinct_shared_domains(self):
        topology = ResourceTopology({rank: 7 for rank in range(4)}, (
            MemoryDomain("left", (0, 1)), MemoryDomain("right", (2, 3)),
        ))
        result = plan((parameter(owner=1),), topology)
        hierarchy = result.hierarchies[0]
        self.assertEqual(tuple(group.ranks for group in hierarchy.local_groups), ((0, 1), (2, 3)))
        self.assertEqual(hierarchy.representatives, (1, 2))
        self.assertEqual(result.shared_cpu_bytes_by_domain, {"left": 96, "right": 96})
        self.assertEqual(result.cpu_bytes_by_domain, {"left": 224, "right": 96})
        self.assertEqual(result.shared_cpu_bytes_by_host, {7: 192})

    def test_replica_groups_intersect_domains_without_sharing_unrelated_parameters(self):
        topology = ResourceTopology({}, (MemoryDomain("pool", (0, 1, 2, 3), backend="fabric"),))
        result = plan((parameter("dense", owner=2), parameter("expert", group="experts", owner=1)),
                      topology, groups=(GroupSpec("replicas", "dense", (0, 1, 2, 3)),
                                        GroupSpec("experts", "expert", (1, 3))))
        dense = result.hierarchy(result.bucket_for_parameter("dense").id)
        expert = result.hierarchy(result.bucket_for_parameter("expert").id)
        self.assertEqual(dense.local_groups[0].ranks, (0, 1, 2, 3))
        self.assertEqual(expert.local_groups[0].ranks, (1, 3))
        self.assertEqual(expert.representatives, (1,))
        self.assertEqual(result.shared_cpu_bytes_by_domain, {"pool": 192})
        self.assertEqual(result.cpu_bytes_by_domain, {"pool": 448})
        with self.assertRaisesRegex(ValueError, "physical host attribution"):
            _ = result.shared_cpu_bytes_by_host

    def test_capacity_counts_private_backing_and_owner_state_as_well_as_shared_gradients(self):
        topology = ResourceTopology({0: 0, 1: 0, 2: 1, 3: 1}, (
            MemoryDomain("a", (0, 1), capacity_bytes=288),
            MemoryDomain("b", (2, 3), capacity_bytes=288),
        ))
        parameters = (parameter("cpu", owner=0), parameter("device", owner=2, gradient="device"))
        result = plan(parameters, topology)
        self.assertEqual(result.shared_cpu_bytes_by_domain, {"a": 96, "b": 96})
        self.assertEqual(result.cpu_bytes_by_domain, {"a": 288, "b": 288})
        smaller = replace(topology, cpu_domains=(replace(topology.cpu_domains[0], capacity_bytes=287),
                                                 topology.cpu_domains[1]))
        with self.assertRaises(InfeasiblePlacementError):
            plan(parameters, smaller)
        with self.assertRaisesRegex(ValueError, "persistent bytes"):
            replace(result, topology=smaller)

    def test_domain_capacity_participates_in_optimizer_owner_selection(self):
        topology = ResourceTopology({0: 0, 1: 0, 2: 1, 3: 1}, (
            MemoryDomain("a", (0, 1), capacity_bytes=96),
            MemoryDomain("b", (2, 3), capacity_bytes=224),
        ))
        result = plan((parameter(),), topology)
        self.assertEqual(result.buckets[0].owner_rank, 2)
        self.assertEqual(result.hierarchies[0].representatives, (0, 2))
        self.assertEqual(result.cpu_bytes_by_domain, {"a": 96, "b": 224})
        insufficient = replace(topology, cpu_domains=(replace(topology.cpu_domains[0], capacity_bytes=95),
                                                      topology.cpu_domains[1]))
        with self.assertRaisesRegex(InfeasiblePlacementError, "backing/gradient"):
            plan((parameter(),), insufficient)

    def test_declared_hierarchy_cannot_cross_or_split_a_memory_domain(self):
        topology = ResourceTopology.from_hosts({0: 0, 1: 0, 2: 1, 3: 1})
        result = plan((parameter(),), topology)
        identifier = result.buckets[0].id
        crossed = BucketHierarchy(identifier, (GroupSpec("cross0", "cpu_dp_local", (0, 2)),
                                                GroupSpec("cross1", "cpu_dp_local", (1, 3))), (0, 1))
        with self.assertRaisesRegex(ValueError, "cross shared-memory domains"):
            replace(result, hierarchies=(crossed,))
        split = BucketHierarchy(identifier, tuple(GroupSpec(f"rank{rank}", "cpu_dp_local", (rank,))
                                                  for rank in range(4)), (0, 1, 2, 3))
        with self.assertRaisesRegex(ValueError, "exactly one local group"):
            replace(result, hierarchies=(split,))

    def test_legacy_hosts_are_a_compatible_adapter_and_mixed_metadata_cannot_conflict(self):
        hosts = {0: 5, 1: 5, 2: 8, 3: 8}
        explicit = plan((parameter(),), ResourceTopology.from_hosts(hosts))
        legacy = plan((parameter(),), None, rank_hosts=hosts)
        self.assertEqual(explicit.signature, legacy.signature)
        with self.assertRaisesRegex(ValueError, "physical metadata"):
            plan((parameter(),), explicit.topology, rank_hosts={0: 10})
        partial = ResourceTopology({}, (MemoryDomain("fabric", (0, 1, 2, 3), backend="fabric"),))
        enriched = plan((parameter(),), partial, rank_hosts=hosts)
        self.assertEqual(enriched.rank_hosts, hosts)
        self.assertEqual(enriched.topology.rank_hosts, hosts)
        with self.assertRaisesRegex(ValueError, "cover every participating rank"):
            plan((parameter(),), ResourceTopology({}, (MemoryDomain("partial", (0, 1)),)))

    def test_legacy_partial_host_mapping_does_not_invent_physical_hosts_for_other_ranks(self):
        groups = (GroupSpec("replicas", "dense", (0, 1)), GroupSpec("device", "dense", (2, 3)))
        result = plan((parameter(owner=0), parameter("device", group="device", owner=2, gradient="device")),
                      None, groups=groups, rank_hosts={0: 4, 1: 4})
        self.assertEqual(result.rank_hosts, {0: 4, 1: 4})
        self.assertEqual(result.topology.cpu_domain(2).ranks, (2,))
        self.assertEqual(result.cpu_bytes_by_domain, {"host/4": 224, "rank/2": 160, "rank/3": 32})
        no_topology = plan((parameter(gradient="device"),), None)
        self.assertIsNone(no_topology.topology)
        self.assertIsNone(no_topology.to_dict()["cpu_bytes_by_domain"])

    def test_singleton_cpu_fallback_declares_no_physical_hosts(self):
        groups = (GroupSpec("expert0", "expert_dp", (0,)), GroupSpec("expert1", "expert_dp", (1,)))
        parameters = (parameter("expert0", group="expert0", owner=0),
                      parameter("expert1", group="expert1", owner=1))
        result = plan(parameters, None, groups=groups)
        self.assertEqual(result.rank_hosts, {})
        self.assertEqual(result.topology.rank_hosts, {})
        self.assertEqual(tuple(domain.ranks for domain in result.topology.cpu_domains), ((0,), (1,)))
        self.assertEqual(result.cpu_bytes_by_domain, {"rank/0": 224, "rank/1": 224})
        # Physical metadata can later place both singleton domains on one host
        # without changing which allocations may be shared.
        located = plan(parameters, replace(result.topology, rank_hosts={0: 0, 1: 0}), groups=groups)
        self.assertEqual(tuple(domain.ranks for domain in located.topology.cpu_domains), ((0,), (1,)))
        self.assertEqual(located.rank_hosts, {0: 0, 1: 0})

    def test_backend_capacity_and_link_changes_are_part_of_the_layout_signature(self):
        topology = ResourceTopology.from_hosts({0: 0, 1: 0, 2: 1, 3: 1})
        original = plan((parameter(),), topology)
        for changed in (
            replace(topology, cpu_domains=(replace(topology.cpu_domains[0], backend="other"),
                                            topology.cpu_domains[1])),
            replace(topology, cpu_domains=(replace(topology.cpu_domains[0], capacity_bytes=1 << 20),
                                            topology.cpu_domains[1])),
            replace(topology, links=(TopologyLink("cpu", 0, 2, 1e9),)),
        ):
            with self.subTest(topology=changed):
                self.assertNotEqual(original.signature, plan((parameter(),), changed).signature)


if __name__ == "__main__":
    unittest.main()
