"""Neutral participation, replication and PP paths need no EP coordinate axis."""
from dataclasses import FrozenInstanceError
import pickle
import unittest

from tierweave.core import (
    GroupRegistry, GroupSpec, ParallelMesh, ParallelTopology, PipelinePath,
    ResourceTopology, as_parallel_topology,
)


class GroupRegistryTests(unittest.TestCase):
    def test_canonical_creation_order_and_distinct_contexts_with_equal_members(self):
        groups = [GroupSpec("replicas/a", "replica", (0, 2)),
                  GroupSpec("module/b", "module", (0, 1)),
                  GroupSpec("module/a", "module", (0, 1))]
        registry = GroupRegistry(4, groups)
        groups.clear()
        self.assertEqual([group.name for group in registry.groups],
                         ["world", "module/a", "module/b", "replicas/a"])
        self.assertEqual(registry.resolve("world").ranks, (0, 1, 2, 3))
        self.assertNotEqual(registry.resolve("module/a"), registry.resolve("module/b"))
        self.assertEqual(registry, GroupRegistry(4, tuple(reversed(registry.groups))))
        with self.assertRaises(KeyError):
            registry.resolve("missing")
        with self.assertRaises(FrozenInstanceError):
            registry.world_size = 5

    def test_rejects_invalid_rank_membership_names_and_collective_order(self):
        for world_size in (0, -1, True, 2.0):
            with self.subTest(world_size=world_size), self.assertRaises(ValueError):
                GroupRegistry(world_size)
        bad_groups = (
            (GroupSpec("same", "module", (0,)), GroupSpec("same", "replica", (1,))),
            (GroupSpec("outside", "module", (0, 2)),),
            (GroupSpec("unordered", "module", (1, 0)),),
            (GroupSpec("world", "world", (0,)),),
        )
        for groups in bad_groups:
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                GroupRegistry(2, groups)
        for groups in ("invalid", ("invalid",)):
            with self.subTest(groups=groups), self.assertRaises(TypeError):
                GroupRegistry(2, groups)


class PipelinePathTests(unittest.TestCase):
    def test_stage_order_is_independent_of_communicator_rank_order(self):
        topology = ParallelTopology(GroupRegistry(4, (
            GroupSpec("route/z", "application_label", (1, 3)),
            GroupSpec("route/a", "another_label", (0, 2)),
        )), (PipelinePath((3, 1), "route/z"), PipelinePath((2, 0), "route/a")))
        self.assertEqual(topology.world_size, 4)
        self.assertEqual(topology.pp_degree, 2)
        self.assertEqual(topology.pipeline_width, 2)
        self.assertEqual(topology.path_for_rank(3).ranks, (3, 1))
        self.assertEqual(topology.stage_of(0), 1)
        self.assertEqual(topology.path_index(2), 1)
        self.assertEqual(topology.registry.resolve("route/z").ranks, (1, 3))
        self.assertEqual(topology.rank_hosts, {})
        self.assertFalse(hasattr(topology, "ep_degree"))
        self.assertFalse(hasattr(topology, "coordinates"))
        # Route order supplies deterministic communication ordinals; unlike
        # registry creation order it is intentionally not sorted by name/rank.
        reordered = ParallelTopology(topology.registry, tuple(reversed(topology.pipeline_paths)))
        self.assertNotEqual(topology, reordered)
        self.assertEqual(reordered.path_index(2), 0)

    def test_default_single_stage_has_no_inferred_parallel_algorithm(self):
        topology = ParallelTopology(GroupRegistry(4))
        self.assertEqual(topology.pipeline_paths, tuple(PipelinePath((rank,)) for rank in range(4)))
        self.assertEqual(topology.pp_degree, 1)
        self.assertEqual(topology.pipeline_width, 4)
        self.assertEqual([group.name for group in topology.groups()], ["world"])
        self.assertEqual([topology.stage_of(rank) for rank in range(4)], [0] * 4)
        with self.assertRaisesRegex(ValueError, "Expected one"):
            topology.group_for_rank("ep", 0)

    def test_group_labels_do_not_define_pipeline_routing_or_parameter_semantics(self):
        groups = (GroupSpec("route", "expert_dp", (0, 1)),
                  GroupSpec("module", "pp", (0, 1)))
        topology = ParallelTopology(GroupRegistry(2, groups), (PipelinePath((1, 0), "route"),))
        self.assertEqual(topology.path_for_rank(0).group, "route")
        self.assertEqual(topology.path_for_rank(0).ranks, (1, 0))
        # A label remains available for inspection but does not select the
        # path communicator. The declaration explicitly names "route".
        self.assertEqual(topology.group_for_rank("pp", 0).name, "module")

    def test_module_groups_and_parameter_groups_may_overlap_independently(self):
        topology = ParallelTopology(GroupRegistry(4, (
            GroupSpec("module/first", "module", (0, 1)),
            GroupSpec("module/second", "module", (2, 3)),
            GroupSpec("module/third", "module", (0, 1, 2, 3)),
            GroupSpec("copies/a", "replica", (0, 2)),
            GroupSpec("copies/b", "replica", (1, 3)),
        )))
        self.assertEqual(topology.registry.resolve("module/first").ranks, (0, 1))
        self.assertEqual(topology.registry.resolve("copies/a").ranks, (0, 2))
        # Per-block lookup is by explicit name, not "the module group" of a
        # rank: a rank may participate in many module protocols.
        with self.assertRaisesRegex(ValueError, "Expected one"):
            topology.group_for_rank("module", 0)

    def test_path_rejects_duplicate_invalid_or_missing_members(self):
        for ranks, group in (((), None), ((0, 0), "path"), ((-1,), None),
                             ((True,), None), ((0, 1), None), ((0,), "")):
            with self.subTest(ranks=ranks, group=group), self.assertRaises(ValueError):
                PipelinePath(ranks, group)
        with self.assertRaises(TypeError):
            PipelinePath("01", "path")

    def test_topology_rejects_unequal_incomplete_and_ambiguous_paths(self):
        registry = GroupRegistry(4, (
            GroupSpec("left", "anything", (0, 1)),
            GroupSpec("right", "anything", (2, 3)),
        ))
        paths = (
            (PipelinePath((0,)),),
            (PipelinePath((0, 1), "left"), PipelinePath((0, 1), "left")),
            (PipelinePath((0, 1), "missing"), PipelinePath((2, 3), "right")),
            (PipelinePath((0, 2), "left"), PipelinePath((1, 3), "right")),
            (PipelinePath((0, 1), "left"), PipelinePath((2,)), PipelinePath((3,))),
            (PipelinePath((0, 1), "left"), PipelinePath((2, 4), "right")),
        )
        for invalid in paths:
            with self.subTest(paths=invalid), self.assertRaises(ValueError):
                ParallelTopology(registry, invalid)
        with self.assertRaises(TypeError):
            ParallelTopology(registry, ("invalid",))
        with self.assertRaises(TypeError):
            ParallelTopology("invalid")

    def test_physical_topology_stays_explicit_and_pickle_friendly(self):
        physical = ResourceTopology.from_hosts({0: 10, 1: 11, 2: 10, 3: 11})
        topology = ParallelTopology(GroupRegistry(4), topology=physical)
        restored = pickle.loads(pickle.dumps(topology))
        self.assertEqual(restored, topology)
        self.assertEqual(hash(restored), hash(topology))
        self.assertEqual(dict(topology.rank_hosts), {0: 10, 1: 11, 2: 10, 3: 11})
        with self.assertRaisesRegex(ValueError, "cover exactly"):
            ParallelTopology(GroupRegistry(4), topology=ResourceTopology.from_hosts({0: 0}))
        with self.assertRaises(TypeError):
            ParallelTopology(GroupRegistry(4), topology="invalid")

    def test_rank_queries_reject_bool_negative_and_outside_world(self):
        topology = ParallelTopology(GroupRegistry(2))
        for rank in (True, -1, 2, 0.0):
            for query in (topology.stage_of, topology.path_index, topology.path_for_rank):
                with self.subTest(rank=rank, query=query), self.assertRaises(ValueError):
                    query(rank)


class LegacyTopologyTests(unittest.TestCase):
    def test_legacy_conversion_preserves_members_paths_hosts_and_lane_ordinals(self):
        for mesh in (ParallelMesh(4, 2, 2), ParallelMesh(1, 4),
                     ParallelMesh.from_logical_shape(expert_dp_degree=2, pp_degree=2, ep_degree=2,
                         rank_order=(7, 2, 0, 5, 4, 1, 3, 6),
                         extra_groups=(GroupSpec("opaque_module", "adapter", (2, 7)),))):
            with self.subTest(mesh=mesh):
                topology = mesh.to_topology()
                self.assertIs(topology, mesh.to_topology())
                self.assertEqual(set(topology.groups()), set(mesh.groups()))
                self.assertEqual(topology.rank_hosts, mesh.rank_hosts)
                self.assertEqual(topology.pp_degree, mesh.pp_degree)
                self.assertEqual(topology.pipeline_width, mesh.expert_dp_degree * mesh.ep_degree)
                self.assertEqual(topology.pipeline_paths, mesh.pipeline_paths)
                for rank in range(mesh.world_size):
                    replica, stage, lane = mesh.coordinates(rank)
                    self.assertEqual(topology.stage_of(rank), stage)
                    self.assertEqual(mesh.stage_of(rank), stage)
                    self.assertEqual(topology.path_index(rank), replica * mesh.ep_degree + lane)
                    self.assertEqual(mesh.path_index(rank), topology.path_index(rank))
                    self.assertEqual(topology.path_for_rank(rank), mesh.path_for_rank(rank))
                    path = topology.path_for_rank(rank)
                    self.assertEqual(path.group, mesh.group_for_rank("pp", rank).name)
                    self.assertEqual(path.ranks[stage], rank)
                self.assertEqual(pickle.loads(pickle.dumps(topology)), topology)

    def test_normalization_accepts_only_explicit_core_layouts(self):
        legacy = ParallelMesh(2, 2)
        topology = as_parallel_topology(legacy)
        self.assertEqual(topology, legacy.to_topology())
        self.assertIs(as_parallel_topology(topology), topology)
        with self.assertRaises(TypeError):
            as_parallel_topology(object())


if __name__ == "__main__":
    unittest.main()
