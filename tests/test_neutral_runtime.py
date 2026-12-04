"""Neutral topology routing preserves whole-parameter training semantics."""
from dataclasses import replace
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core import GroupRegistry, GroupSpec, ParallelMesh, ParallelTopology
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.planning.buckets import plan_bucket_layout
from tierweave.runtime import Communicator, ProcessGroups
from tierweave.training import Microbatch, TrainingEngine

from test_pipeline_offload import TensorDescription, descriptor_engine


class NeutralRuntimeTests(unittest.TestCase):
    def test_legacy_and_neutral_inputs_create_identical_ordered_contexts(self):
        legacy = ParallelMesh(2, 2, extra_groups=(
            GroupSpec("z/module", "module", (0, 1)),
            GroupSpec("a/module", "replica", (0, 1)),
        ))
        topology = legacy.to_topology()
        reordered = replace(topology, registry=GroupRegistry(
            topology.world_size, tuple(reversed(topology.groups()))))
        recorded = []
        for source in (legacy, topology, reordered):
            calls, destroyed = [], []
            torch, dist = ModuleType("torch"), ModuleType("torch.distributed")
            world = object()
            dist.group = SimpleNamespace(WORLD=world)
            dist.is_initialized = lambda: True
            dist.get_world_size = lambda: 4
            dist.get_rank = lambda: 0
            dist.all_gather_object = lambda outputs, packet, **kw: outputs.__setitem__(slice(None), [packet] * len(outputs))

            def create_group(*, ranks, backend):
                handle = object()
                calls.append((tuple(ranks), backend, handle))
                return handle

            dist.new_group = create_group
            dist.destroy_process_group = destroyed.append
            torch.distributed = dist
            with patch.dict("sys.modules", {"torch": torch, "torch.distributed": dist}):
                groups = ProcessGroups.create(source, backend="gloo", warmup=False)
                self.assertIs(groups.mesh, source)
                self.assertEqual(groups.parallel, topology)
                self.assertEqual(tuple(groups.specs), tuple(group.name for group in topology.groups()))
                self.assertIsNot(groups.handles["a/module"], groups.handles["z/module"])
                self.assertEqual(groups.resolve("a/module")[0].ranks, (0, 1))
                groups.close()
                self.assertNotIn(world, destroyed)
                self.assertEqual(len(destroyed), sum(
                    0 in group.ranks for group in topology.groups() if group.name != "world"))
            recorded.append([(ranks, backend) for ranks, backend, _ in calls])
        self.assertEqual(recorded[0], recorded[1])
        self.assertEqual(recorded[1], recorded[2])

    def test_engine_legacy_and_neutral_inputs_certify_the_same_training_plan(self):
        legacy = ParallelMesh.from_logical_shape(
            expert_dp_degree=2, pp_degree=2, ep_degree=2,
            rank_order=(7, 2, 0, 5, 4, 1, 3, 6))
        topology = legacy.to_topology()
        for rank in range(topology.world_size):
            previous = descriptor_engine(legacy, rank)
            groups = ProcessGroups(topology, rank, {group.name: None for group in topology.groups()}, "gloo")
            neutral = TrainingEngine(previous.store, previous.invocations, previous.executor,
                communicator=Communicator(groups), pipeline=previous.pipeline,
                config=previous.config, parameter_order=previous.parameter_order)
            stage = topology.stage_of(rank)
            batches = tuple(Microbatch(TensorDescription((2, 4)) if stage == 0 else None,
                TensorDescription((2, 4)) if stage == topology.pp_degree - 1 else None) for _ in range(3))
            loss = (lambda *_: None) if stage == topology.pp_degree - 1 else None
            old_plan, new_plan = (engine.compile_step(batches, loss) for engine in (previous, neutral))
            self.assertEqual(old_plan.certificate, new_plan.certificate)
            self.assertEqual(old_plan.manifest, new_plan.manifest)
            self.assertEqual(old_plan.graph.execution_signature(), new_plan.graph.execution_signature())
            self.assertEqual(previous.slot_layouts(), neutral.slot_layouts())
            self.assertEqual(previous.retained_memory(3), neutral.retained_memory(3))
            # Rebinding a canonical definition must invalidate the engine even
            # if its backwards-compatible .mesh view has not changed.
            groups.parallel = replace(topology, pipeline_paths=tuple(reversed(topology.pipeline_paths)))
            with self.assertRaisesRegex(ValueError, "changed"):
                neutral._cached_step(batches, loss, 1.0, "default")

    def test_module_participation_does_not_split_or_replicate_optimizer_units(self):
        topology = ParallelTopology(GroupRegistry(4, (
            GroupSpec("module/first", "replica", (0, 1)),
            GroupSpec("module/second", "replica", (2, 3)),
            GroupSpec("copies/A", "module", (0, 2)),
            GroupSpec("copies/B", "module", (1, 3)),
        )))
        # Deliberately misleading kind labels cannot determine parameter roles.
        parameters = (
            ParameterLayoutSpec("expertA.weight", (8, 4), 0, "copies/A", owner_rank=0),
            ParameterLayoutSpec("expertB.weight", (2, 8, 4), 0, "copies/B", owner_rank=1),
        )
        layout = plan_bucket_layout(parameters, topology.groups(),
            rank_stages={rank: topology.stage_of(rank) for rank in range(4)}, bucket_target_bytes=1)
        self.assertEqual(len(layout.buckets), 2)
        self.assertEqual({group.name for group in layout.groups}, {"copies/A", "copies/B"})
        for parameter in parameters:
            bucket = layout.bucket_for_parameter(parameter.key)
            self.assertEqual(bucket.owner_rank, parameter.owner_rank)
            self.assertEqual(bucket.keys, (parameter.key,))
            self.assertEqual(bucket.regions[0].shape, parameter.shape)
            self.assertEqual(bucket.regions[0].numel, parameter.numel)
            owners = [shard.owner_rank for shard in layout.shards if bucket.id in shard.bucket_ids]
            self.assertEqual(owners, [parameter.owner_rank])


if __name__ == "__main__":
    unittest.main()
