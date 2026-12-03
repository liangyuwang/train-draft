"""Interleaved PP, module protocols and owner updates share a certified order."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from tierweave.training.adapters.contracts import BlockCommunication, BlockPlan
from tierweave.training.state.layout import BucketLayout
from tierweave.core import (
    FusedOpContract,
    GroupRegistry,
    GroupSpec,
    ParallelTopology,
    ParameterRegion,
    PipelinePath,
    PipelineLayout,
    TensorSpec,
    validate_manifests,
)
from tierweave.training.state.ownership import ParameterPlacement
from tierweave.training import PipelineGraphBuilder, StageCallbacks, plan_joint_communication


def topology():
    paths = tuple(PipelinePath(ranks, f"path/{index}") for index, ranks in enumerate(
        ((6, 1), (2, 5), (0, 7), (4, 3))))
    groups = [GroupSpec(path.group, "transport", tuple(sorted(path.ranks))) for path in paths]
    groups.extend(GroupSpec(name, "opaque", ranks) for name, ranks in (
        ("module/wide0", (0, 2, 4, 6)), ("module/wide1", (1, 3, 5, 7)),
        ("module/narrow0", (0, 2)), ("module/narrow1", (4, 6)),
        ("module/narrow2", (1, 7)), ("module/narrow3", (3, 5)),
        ("copies/0", (0, 6)), ("copies/1", (2, 4)),
        ("copies/2", (1, 5)), ("copies/3", (3, 7)),
    ))
    return ParallelTopology(GroupRegistry(8, tuple(groups)), paths)


def pipeline(mesh, *, chunks=2, microbatches=4, rank=0):
    communicator = SimpleNamespace(groups=SimpleNamespace(parallel=mesh, rank=rank))
    callbacks = StageCallbacks(lambda *_: None, lambda *_: None)
    return PipelineGraphBuilder(mesh, rank, tuple(
        TensorSpec((2, 4), "float32") for _ in range(mesh.pp_degree * chunks - 1)),
        communicator, virtual_chunks=chunks).build(microbatches,
            callbacks if chunks == 1 else {
                stage: callbacks for stage in range(mesh.stage_of(rank), mesh.pp_degree * chunks, mesh.pp_degree)
            }, input_fn=lambda _: None, loss_grad_fn=lambda *_: None, synchronize_step=False)


def parameters(mesh, *, chunks=2):
    return tuple(ParameterPlacement(f"chunk{chunk}/{group.name}",
        chunk * mesh.pp_degree + mesh.stage_of(group.ranks[0]), group.name,
        group.ranks[-1], (4, 4), "float32")
        for chunk in range(chunks)
        for group in mesh.groups() if group.name.startswith("copies/"))


def module_plans(mesh, *, chunks=2):
    result, assigned = {}, {}
    for rank in range(mesh.world_size):
        plans, stages = [], {}
        for chunk in range(chunks):
            for family in ("wide", "narrow"):
                group = next(group.name for group in mesh.groups()
                             if group.name.startswith(f"module/{family}") and rank in group.ranks)
                identifier = f"chunk{chunk}/{family}"
                plans.append(BlockPlan(identifier, "recompute", BlockCommunication(
                    FusedOpContract("adapter.forward", group, "fp32/full-matrix"),
                    FusedOpContract("adapter.backward", group, "fp32/full-matrix"))))
                stages[identifier] = chunk * mesh.pp_degree + mesh.stage_of(rank)
        result[rank], assigned[rank] = tuple(plans), stages
    return result, assigned


class VirtualJointScheduleTests(unittest.TestCase):
    def setUp(self):
        self.mesh = topology()
        self.parameters = parameters(self.mesh)
        self.pipeline = pipeline(self.mesh)
        self.blocks, self.stages = module_plans(self.mesh)

    def plan(self, **kwargs):
        return plan_joint_communication(self.mesh, self.pipeline, self.parameters,
            microbatches=4, parameter_order=tuple(item.key for item in self.parameters), **kwargs)

    def test_chunk_reductions_wait_their_own_final_gradients_across_paths(self):
        plan = self.plan(statistics=False)
        for item in self.parameters:
            expected = {f"pp/path{self.mesh.path_index(rank)}/pipeline.stage{item.stage}.mb3.backward"
                        for rank in self.mesh.registry.resolve(item.group).ranks}
            self.assertEqual(set(plan.global_dependencies[f"reduce/{item.key}"]), expected)
        expected_tail = {f"pp/path{path}/pipeline.stage{stage}.mb3.backward"
                         for path in range(self.mesh.pipeline_width) for stage in range(4)}
        self.assertTrue(expected_tail.issubset(plan.global_dependencies["commit"]))
        validate_manifests(self.mesh.groups(), plan.manifests)

    def test_canonical_layout_supplies_block_mapping_and_rejects_overrides(self):
        expected = self.plan(block_plans=self.blocks, block_stages=self.stages)
        chunks = tuple(tuple(tuple(plan.id for plan in self.blocks[rank]
                                   if self.stages[rank][plan.id] == stage)
                             for stage in (self.mesh.stage_of(rank), self.mesh.stage_of(rank) + 2))
                       for rank in range(self.mesh.world_size))
        layout = PipelineLayout(self.mesh, 2, chunks)
        self.pipeline = replace(self.pipeline, layout=layout)
        self.assertEqual(self.plan(block_plans=self.blocks), expected)
        changed = {rank: dict(stages) for rank, stages in self.stages.items()}
        changed[0]["chunk0/wide"], changed[0]["chunk1/wide"] = 2, 0
        with self.assertRaisesRegex(ValueError, "canonical pipeline layout"):
            self.plan(block_plans=self.blocks, block_stages=changed)
        self.pipeline = replace(self.pipeline, virtual_chunks=1)
        with self.assertRaisesRegex(ValueError, "chunk count differs"):
            self.plan()

    def test_pipeline_layout_cannot_silently_rebind_physical_paths(self):
        changed = replace(self.mesh, pipeline_paths=tuple(
            replace(path, ranks=tuple(reversed(path.ranks))) for path in self.mesh.pipeline_paths))
        self.pipeline = replace(self.pipeline, layout=PipelineLayout(changed, 2))
        with self.assertRaisesRegex(ValueError, "topology differs"):
            self.plan()

    def test_publication_waits_all_local_chunks_without_statistics(self):
        plan = self.plan(statistics=False)
        for item in self.parameters:
            required = {f"pp/path{self.mesh.path_index(rank)}/pipeline.stage{stage}.mb3.backward"
                        for rank in self.mesh.registry.resolve(item.group).ranks
                        for stage in range(self.mesh.stage_of(rank), 4, 2)}
            self.assertTrue(required.issubset(plan.global_dependencies[f"publish/{item.key}"]))
        self.assertNotIn("statistics", plan.update_orders)

    def test_module_protocols_remain_separate_from_replica_groups_with_mixed_offload(self):
        buckets = tuple(BucketLayout(item.key, (item.key,), item.group, item.stage,
            item.owner_rank, item.dtype, "streamed", 16,
            (ParameterRegion(item.key, 0, 16, item.shape),),
            gradient_residency="cpu" if item.stage >= 2 else "device")
            for item in self.parameters)
        plan = self.plan(buckets=buckets, block_plans=self.blocks, block_stages=self.stages, clipping=True)
        for rank, calls in plan.manifests.items():
            fused = [call for call in calls if call.operation == "fused"]
            self.assertEqual(len(fused), 2 * 2 * 4 * 2)
            self.assertTrue(all(call.group.startswith("module/") for call in fused))
            for item in self.parameters:
                reduced = [call for call in calls if call.order == plan.update_orders[f"reduce/{item.key}"]]
                member = rank in self.mesh.registry.resolve(item.group).ranks
                self.assertEqual(len(reduced), int(member))
                if member:
                    self.assertEqual((reduced[0].root, reduced[0].domain),
                                     (item.owner_rank, "cpu" if item.stage >= 2 else "device"))
            statistics = next(call for call in calls if call.order == plan.update_orders["statistics"])
            self.assertEqual((statistics.domain, statistics.dtype, statistics.shape), ("cpu", "float32", (2,)))
            for block in self.blocks[rank]:
                stage = self.stages[rank][block.id]
                for mb in range(4):
                    for phase in ("forward", "backward"):
                        ordinal = plan.block_orders[rank, mb, block.id, phase]
                        node = plan.communication_nodes[ordinal]
                        stage_node = f"pp/path{self.mesh.path_index(rank)}/pipeline.stage{stage}.mb{mb}.{phase}"
                        pending, ancestors = [stage_node], set()
                        while pending:
                            current = pending.pop()
                            if current not in ancestors:
                                ancestors.add(current)
                                pending.extend(plan.global_dependencies[current])
                        self.assertIn(node, ancestors)
        validate_manifests(self.mesh.groups(), plan.manifests)

    def test_vpp_module_registry_requires_explicit_valid_chunk_mapping(self):
        with self.assertRaisesRegex(ValueError, "explicit block_stages"):
            self.plan(block_plans=self.blocks)
        with self.assertRaisesRegex(ValueError, "requires block_plans"):
            self.plan(block_stages=self.stages)
        invalid = {rank: dict(stages) for rank, stages in self.stages.items()}
        del invalid[0]["chunk0/wide"]
        with self.assertRaisesRegex(ValueError, "every rank-local invocation"):
            self.plan(block_plans=self.blocks, block_stages=invalid)
        invalid[0]["chunk0/wide"] = 1
        with self.assertRaisesRegex(ValueError, "hosted"):
            self.plan(block_plans=self.blocks, block_stages=invalid)
        invalid[0]["chunk0/wide"] = 4
        with self.assertRaisesRegex(ValueError, "hosted"):
            self.plan(block_plans=self.blocks, block_stages=invalid)

    def test_inconsistent_communicating_chunk_order_is_rejected(self):
        invalid = {rank: dict(stages) for rank, stages in self.stages.items()}
        invalid[0]["chunk0/wide"], invalid[0]["chunk1/wide"] = 2, 0
        with self.assertRaisesRegex(ValueError, "cycle"):
            self.plan(block_plans=self.blocks, block_stages=invalid)

    def test_invalid_parameter_chunk_and_replica_mapping_is_rejected(self):
        original = self.parameters
        for invalid in (replace(original[0], stage=4), replace(original[0], stage=1)):
            self.parameters = (invalid, *original[1:])
            with self.assertRaisesRegex(ValueError, "spans pipeline stages"):
                self.plan()

    def test_single_chunk_explicit_mapping_preserves_joint_schedule(self):
        self.parameters = parameters(self.mesh, chunks=1)
        self.pipeline = pipeline(self.mesh, chunks=1)
        blocks, stages = module_plans(self.mesh, chunks=1)
        self.assertEqual(self.plan(block_plans=blocks),
                         self.plan(block_plans=blocks, block_stages=stages))


if __name__ == "__main__":
    unittest.main()
