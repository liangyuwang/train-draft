"""Shared storage and CPU routes do not require training state descriptions."""
from dataclasses import replace
import unittest

from tierweave.core import (
    CpuCommunicationPlan, GroupRegistry, GroupSpec, MemoryDomain, ParameterRegion,
    ParallelTopology, ResourceTopology, SharedCollectiveRoute, StorageArena,
)
from tierweave.runtime import ProcessGroups
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.planning import plan_bucket_layout


class SharedStorageContractsTests(unittest.TestCase):
    def test_weight_only_arena_has_no_training_storage_requirements(self):
        weights = StorageArena("weights", "bfloat16", 8, (0,),
                               (ParameterRegion("projection", 0, 8, (2, 4)),), "device")
        self.assertEqual(weights.nbytes, 16)
        self.assertEqual(weights.regions[0].shape, (2, 4))
        with self.assertRaisesRegex(ValueError, "nonoverlapping"):
            replace(weights, regions=(ParameterRegion("a", 0, 6, (6,)),
                                      ParameterRegion("b", 4, 4, (4,))))
        with self.assertRaisesRegex(ValueError, "capacity"):
            replace(weights, numel=7)

    def test_workload_owns_training_requirements_and_projects_storage(self):
        group = GroupSpec("copies", "replica", (0,))
        plan = plan_bucket_layout((ParameterLayoutSpec("weight", (2, 4), 0, group.name),),
                                  (group,), rank_stages={0: 0}, bucket_target_bytes=1024)
        for buffer in plan.buffers:
            arena = buffer.storage
            self.assertIsInstance(arena, StorageArena)
            self.assertEqual(arena.nbytes, buffer.nbytes)
            self.assertEqual(arena.regions, buffer.regions)
            self.assertEqual(arena.ranks, buffer.ranks)
            self.assertEqual(arena.location, buffer.location)
        with self.assertRaisesRegex(ValueError, "required persistent storage"):
            replace(plan, buffers=tuple(b for b in plan.buffers if b.kind != "gradient"))

    def test_cpu_routes_can_be_configured_without_parameter_layout(self):
        participants = GroupSpec("samples", "replica", (0, 1, 2, 3))
        local = (GroupSpec("local/a", "shared", (0, 1)),
                 GroupSpec("local/b", "shared", (2, 3)))
        representatives = GroupSpec("representatives", "collective", (0, 3))
        route = SharedCollectiveRoute("values", participants, 8, 3,
                                      "float32", "float16", local, (0, 3), representatives)
        plan = CpuCommunicationPlan((participants, *local, representatives), (route,))
        topology = ParallelTopology(GroupRegistry(4, (participants,)))
        groups = ProcessGroups(topology, 2, {}, "gloo")
        groups.configure_cpu(plan, create=False)
        self.assertIs(groups.cpu_layout, plan)
        self.assertEqual(groups.cpu_local("values"), (local[1], None))
        self.assertEqual(groups.cpu_layout.route("values").root_rank, 3)
        changed = replace(plan, routes=(replace(route, numel=16),))
        self.assertNotEqual(changed.signature, plan.signature)
        with self.assertRaisesRegex(ValueError, "different layout"):
            groups.configure_cpu(changed, create=False)

    def test_training_projection_preserves_payloads_and_hierarchy(self):
        group = GroupSpec("copies", "replica", (0, 1, 2, 3))
        topology = ResourceTopology(dict.fromkeys(group.ranks, 0),
                                    (MemoryDomain("shared", group.ranks),),
                                    accumulation_groups=((0, 1), (2, 3)))
        layout = plan_bucket_layout((ParameterLayoutSpec(
            "weight", (2, 4), 0, group.name, gradient_residency="cpu", owner_rank=3,
        ),), (group,), rank_stages=dict.fromkeys(group.ranks, 0), topology=topology,
            bucket_target_bytes=1024)
        plan = layout.cpu_communication_plan()
        self.assertEqual(plan.source_signature, layout.signature)
        self.assertEqual(plan.groups, (*layout.groups, *layout.cpu_groups))
        for bucket in layout.buckets:
            route, hierarchy = plan.route(bucket.id), layout.hierarchy(bucket.id)
            self.assertEqual((route.numel, route.root_rank), (bucket.numel, bucket.owner_rank))
            self.assertEqual((route.reduce_dtype, route.broadcast_dtype),
                             (bucket.grad_storage_dtype, bucket.dtype))
            for rank in group.ranks:
                self.assertEqual(route.local_group(rank), hierarchy.local_group(rank))
                self.assertEqual(route.representative(rank), hierarchy.representative(rank))
        # Both the old plan input and the explicit projection resolve to the
        # same neutral runtime state during the import-compatibility period.
        parallel = ParallelTopology(GroupRegistry(4, (group,)))
        legacy, explicit = (ProcessGroups(parallel, 0, {}, "gloo") for _ in range(2))
        legacy.configure_cpu(layout, create=False)
        explicit.configure_cpu(plan, create=False)
        self.assertEqual(legacy.cpu_layout, explicit.cpu_layout)
        self.assertEqual(legacy.cpu_specs, explicit.cpu_specs)


if __name__ == "__main__":
    unittest.main()
