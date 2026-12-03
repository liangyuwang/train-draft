"""Explicit PP paths and adapter groups preserve whole-parameter update plans."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from tierweave.training.adapters.contracts import BlockCommunication, BlockPlan
from tierweave.training.state.layout import BucketLayout
from tierweave.core import (
    FusedOpContract,
    GroupRegistry,
    GroupSpec,
    ParallelMesh,
    ParallelTopology,
    ParameterRegion,
    PipelinePath,
    SchedulingPolicy,
    TensorSpec,
    validate_manifests,
)
from tierweave.training.state.ownership import ParameterPlacement
from tierweave.compiler import describe_rank_graph, validate_joint_graphs
from tierweave.training import PipelineGraphBuilder, StageCallbacks, plan_joint_communication


def topology():
    paths = tuple(PipelinePath(ranks, f"route/{index}") for index, ranks in enumerate(
        ((6, 1), (2, 5), (0, 7), (4, 3))))
    groups = [GroupSpec(path.group, "transport", tuple(sorted(path.ranks))) for path in paths]
    groups.extend(GroupSpec(name, "opaque", ranks) for name, ranks in (
        ("attention/0", (0, 2, 4, 6)), ("attention/1", (1, 3, 5, 7)),
        ("moe/0", (0, 2)), ("moe/1", (4, 6)),
        ("moe/2", (1, 7)), ("moe/3", (3, 5)),
        ("copies/0", (0, 6)), ("copies/1", (2, 4)),
        ("copies/2", (1, 5)), ("copies/3", (3, 7)),
    ))
    return ParallelTopology(GroupRegistry(8, tuple(groups)), paths)


def pipeline(layout, rank, microbatches, *, fence=False, communication_layout=None):
    # Exercise explicit canonical runtime metadata with no legacy mesh field.
    communicator = SimpleNamespace(groups=SimpleNamespace(
        parallel=communication_layout or layout, rank=rank))
    return PipelineGraphBuilder(layout, rank, tuple(
        TensorSpec((2, 4), "float32") for _ in range(layout.pp_degree - 1)), communicator).build(
            microbatches, StageCallbacks(lambda *_: None, lambda *_: None),
            input_fn=lambda _: None, loss_grad_fn=lambda *_: None,
            synchronize_step=fence)


def placements(layout):
    return tuple(ParameterPlacement(f"matrix{index}", layout.stage_of(group.ranks[0]),
        group.name, group.ranks[-1], (4, 4), "float32")
        for index, group in enumerate(group for group in layout.groups() if group.name.startswith("copies/")))


def module_plans(layout):
    def contract(group):
        return BlockCommunication(
            FusedOpContract("adapter.forward.v1", group, "complete-matrix;float32"),
            FusedOpContract("adapter.backward.v1", group, "complete-matrix;float32"))
    return {rank: tuple(BlockPlan(name, "recompute", contract(next(
                group.name for group in layout.groups()
                if group.name.startswith(name + "/") and rank in group.ranks)))
            for name in ("attention", "moe"))
        for rank in range(layout.world_size)}


class NeutralPipelineTests(unittest.TestCase):
    def test_explicit_stage_order_drives_peers_not_group_kind_or_sorted_ranks(self):
        layout = topology()
        for microbatches in (1, 5):
            for concurrent in (False, True):
                with self.subTest(microbatches=microbatches, concurrent=concurrent):
                    plans = {rank: pipeline(layout, rank, microbatches, fence=True)
                             for rank in range(layout.world_size)}
                    reference = plans[0].manifests
                    for rank, plan in plans.items():
                        self.assertEqual(plan.manifests, reference)
                        path = layout.path_for_rank(rank)
                        for call in plan.manifests[rank]:
                            if call.group == "world":
                                continue
                            self.assertEqual(call.group, path.group)
                            peer = next(member for member in path.ranks if member != rank)
                            if call.operation == "batch_p2p":
                                self.assertEqual(tuple(message.peer for message in call.transfers), (peer, peer))
                                self.assertEqual(len(call.transfers), 2)
                            else:
                                self.assertEqual(call.peer, peer)
                            expected_stage = layout.stage_of(rank)
                            if call.order < layout.pipeline_width:
                                self.assertEqual(call.operation, "send" if expected_stage == 0 else "recv")
                        plan.graph.scheduling = SchedulingPolicy(max_in_flight=64)
                        plan.graph.communication_concurrency = concurrent
                    validate_joint_graphs(layout,
                        {rank: describe_rank_graph(plan.graph) for rank, plan in plans.items()}, reference)

    def test_legacy_and_explicit_inputs_preserve_task_and_communication_structure(self):
        for stages, replicas, lanes, microbatches in ((1, 2, 2, 3), (2, 2, 2, 1), (4, 1, 2, 5)):
            size = stages * replicas * lanes
            legacy = ParallelMesh.from_logical_shape(expert_dp_degree=replicas, pp_degree=stages,
                ep_degree=lanes, rank_order=tuple(reversed(range(size))))
            explicit = legacy.to_topology()
            registry = tuple(ParameterPlacement(f"stage{stage}", stage, f"dense_dp/{stage}",
                legacy.rank(0, stage, 0), (4, 4), "float32") for stage in range(stages))
            for rank in range(size):
                old, new = pipeline(legacy, rank, microbatches), pipeline(explicit, rank, microbatches)
                self.assertEqual(old.graph.execution_signature(), new.graph.execution_signature())
                self.assertEqual(old.manifests, new.manifests)
                self.assertEqual(old.retirement_ids, new.retirement_ids)
            args = dict(microbatches=microbatches, parameter_order=tuple(item.key for item in registry), clipping=True)
            left = plan_joint_communication(legacy, old, registry, **args)
            right = plan_joint_communication(explicit, new, registry, **args)
            self.assertEqual(left, right)
            # A normalized runtime and legacy caller must interoperate too.
            mixed = pipeline(legacy, 0, microbatches, communication_layout=explicit)
            self.assertEqual(mixed.manifests, new.manifests)

    def test_module_groups_and_parameter_replicas_are_independent_with_cpu_offload(self):
        layout = topology()
        registry = placements(layout)
        buckets = tuple(BucketLayout(item.key, (item.key,), item.group, item.stage,
            item.owner_rank, item.dtype, "streamed", 16,
            (ParameterRegion(item.key, 0, 16, item.shape),),
            gradient_residency="cpu" if index % 2 else "device")
            for index, item in enumerate(registry))
        result = plan_joint_communication(layout, pipeline(layout, 0, 5), registry,
            microbatches=5, parameter_order=tuple(item.key for item in registry),
            buckets=buckets, block_plans=module_plans(layout), clipping=True)
        for rank, calls in result.manifests.items():
            for item in registry:
                reduction = [call for call in calls if call.order == result.update_orders[f"reduce/{item.key}"]]
                member = rank in layout.registry.resolve(item.group).ranks
                self.assertEqual(len(reduction), int(member))
                if member:
                    self.assertEqual((reduction[0].group, reduction[0].root, reduction[0].shape),
                                     (item.group, item.owner_rank, (16,)))
            fused = [call for call in calls if call.operation == "fused"]
            self.assertEqual(len(fused), 4 * 5)
            self.assertTrue(all(call.group.startswith(("attention/", "moe/")) for call in fused))
            self.assertFalse(any(call.group.startswith("copies/") for call in fused))
            statistics = next(call for call in calls if call.order == result.update_orders["statistics"])
            self.assertEqual((statistics.domain, statistics.dtype, statistics.shape), ("cpu", "float32", (2,)))
        # kind is diagnostic metadata; even misleading labels cannot select
        # a parameter, module or PP algorithm.
        relabeled = ParallelTopology(GroupRegistry(layout.world_size, tuple(
            replace(group, kind="unclassified") for group in layout.groups())), layout.pipeline_paths)
        other = plan_joint_communication(relabeled, pipeline(relabeled, 0, 5), registry,
            microbatches=5, parameter_order=tuple(item.key for item in registry),
            buckets=buckets, block_plans=module_plans(relabeled), clipping=True)
        self.assertEqual(result, other)
        validate_manifests(layout.groups(), result.manifests)

    def test_cross_stage_parameter_replicas_and_mismatched_runtime_paths_are_rejected(self):
        layout = topology()
        invalid = ParameterPlacement("matrix", 0, "route/0", 6, (4, 4), "float32")
        with self.assertRaisesRegex(ValueError, "spans pipeline stages"):
            plan_joint_communication(layout, pipeline(layout, 0, 1), (invalid,),
                                     microbatches=1, parameter_order=("matrix",))
        reversed_paths = replace(layout, pipeline_paths=tuple(
            replace(path, ranks=tuple(reversed(path.ranks))) for path in layout.pipeline_paths))
        with self.assertRaisesRegex(ValueError, "rank/mesh"):
            pipeline(layout, 0, 1, communication_layout=reversed_paths)


if __name__ == "__main__":
    unittest.main()
