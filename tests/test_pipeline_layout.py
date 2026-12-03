"""Canonical chunk placement is immutable metadata, not a scheduling policy."""
from dataclasses import FrozenInstanceError, replace
import pickle
from types import SimpleNamespace
import unittest

from tierweave.core import (
    GroupRegistry,
    GroupSpec,
    ParallelMesh,
    ParallelTopology,
    PipelineLayout,
    PipelinePath,
    TensorSpec,
    normalize_pipeline_chunks,
)
from tierweave.training.pipeline.schedule_contracts import normalize_stage_costs
from tierweave.training import PipelineGraphBuilder, StageCallbacks


def topology():
    paths = (PipelinePath((2, 0), "path/a"), PipelinePath((1, 3), "path/b"))
    return ParallelTopology(GroupRegistry(4, tuple(
        GroupSpec(path.group, "transport", tuple(sorted(path.ranks))) for path in paths)), paths)


class PipelineLayoutTests(unittest.TestCase):
    def test_permuted_paths_and_unequal_chunk_sizes_have_one_mapping(self):
        mesh = topology()
        chunks = ((("b0", "b1"), ("b2",)), (("x0",), ("x1", "x2", "x3")),
                  (("a0",), ("a1",)), (("y0", "y1"), ("y2",)))
        layout = PipelineLayout(mesh, 2, chunks)
        self.assertEqual((layout.physical_stages, layout.logical_stages), (2, 4))
        self.assertEqual(layout.stages_for_rank(2), (0, 2))
        self.assertEqual(layout.stages_for_rank(0), (1, 3))
        self.assertEqual(layout.rank_for_stage(0, 3), 0)
        self.assertEqual(layout.rank_for_stage(1, 2), 1)
        self.assertEqual(layout.stage_for_chunk(0, 1), 3)
        self.assertEqual(layout.chunks_for_rank(1), {0: ("x0",), 2: ("x1", "x2", "x3")})
        self.assertEqual(layout.invocation_stages(0), {"b0": 1, "b1": 1, "b2": 3})
        layout.validate_invocations(0, ("b0", "b1", "b2"))
        layout.validate_hosted_stages({0: (3,), 1: (0, 2)})
        self.assertFalse(layout.hosts(2, 1))
        self.assertFalse(layout.hosts(2, 4))

    def test_layout_is_frozen_picklable_and_does_not_expose_mutable_state(self):
        supplied = [[["a"], ["b"]], [["c"], ["d"]]]
        mesh = ParallelMesh.from_logical_shape(pp_degree=2, expert_dp_degree=1)
        layout = PipelineLayout(mesh, 2, supplied)
        supplied[0][0].append("changed")
        self.assertEqual(layout.chunks[0][0], ("a",))
        self.assertEqual(pickle.loads(pickle.dumps(layout)), layout)
        with self.assertRaises(FrozenInstanceError):
            layout.virtual_chunks = 1
        mapping = layout.rank_stages
        mapping[0] = (99,)
        self.assertEqual(layout.stages_for_rank(0), (0, 2))
        self.assertEqual(layout, PipelineLayout(mesh.to_topology(), 2, layout.chunks))

    def test_topology_only_layout_and_invocation_validation(self):
        mesh = topology()
        ordinary = PipelineLayout(mesh)
        ordinary.validate_invocations(0, ("any", "local", "ids"))
        virtual = PipelineLayout(mesh, 2)
        self.assertEqual(virtual.chunks_for_rank(0), {})
        with self.assertRaisesRegex(ValueError, "explicit chunk registry"):
            virtual.validate_invocations(0, ("a", "b"))
        explicit = replace(virtual, chunks=((('a',), ('b',)),) * 4)
        with self.assertRaisesRegex(ValueError, "concatenate"):
            explicit.validate_invocations(0, ("b", "a"))

    def test_invalid_dimensions_ids_and_membership_fail_explicitly(self):
        mesh = topology()
        for count in (0, -1, True, 1.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                PipelineLayout(mesh, count)
        for chunks in ("abc", ((("a",),),), ((("a",), ()),) * 4,
                       ((("a",), ("a",)),) * 4):
            with self.subTest(chunks=chunks), self.assertRaises((TypeError, ValueError)):
                PipelineLayout(mesh, 2, chunks)
        layout = PipelineLayout(mesh, 2)
        for function, args in ((layout.physical_stage, (4,)), (layout.physical_stage, (True,)),
                               (layout.stages_for_rank, (4,)), (layout.rank_for_stage, (2, 0)),
                               (layout.stage_for_chunk, (0, 2))):
            with self.assertRaises(ValueError):
                function(*args)
        with self.assertRaisesRegex(ValueError, "hosted stages"):
            layout.validate_hosted_stages({0: (0,)})
        with self.assertRaisesRegex(ValueError, "topology differs"):
            layout.require_topology(replace(mesh, pipeline_paths=tuple(
                replace(path, ranks=tuple(reversed(path.ranks))) for path in mesh.pipeline_paths)))

    def test_cost_estimates_are_complete_finite_and_frozen(self):
        self.assertEqual(normalize_stage_costs([[1, 2], [3, 0]], 2), ((1.0, 2.0), (3.0, 0.0)))
        self.assertEqual(normalize_stage_costs((), 4), ())
        for costs in (((1, 2),), ((True, 2), (1, 2)), ((float("inf"), 2), (1, 2)),
                      ((1, -1), (1, 2)), ((1, 2, 3), (1, 2)), "wrong"):
            with self.subTest(costs=costs), self.assertRaises((ValueError, TypeError)):
                normalize_stage_costs(costs, 2)
        self.assertEqual(normalize_pipeline_chunks(1, [[["a", "b"]]]), ((("a", "b"),),))

    def test_builder_consumes_canonical_layout_and_rejects_conflicts(self):
        mesh = topology()
        layout = PipelineLayout(mesh, 2)
        communicator = SimpleNamespace(groups=SimpleNamespace(parallel=mesh, rank=0))
        boundaries = (TensorSpec((2, 4), "float32"),) * 3
        builder = PipelineGraphBuilder(mesh, 0, boundaries, communicator, layout=layout)
        callbacks = {stage: StageCallbacks(lambda *_: None, lambda *_: None)
                     for stage in layout.stages_for_rank(0)}
        plan = builder.build(4, callbacks, loss_grad_fn=lambda *_: None)
        self.assertIs(plan.layout, layout)
        with self.assertRaisesRegex(ValueError, "differs"):
            PipelineGraphBuilder(mesh, 0, boundaries, communicator, layout=layout, virtual_chunks=1)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            PipelineGraphBuilder(mesh, 0, boundaries, communicator, layout=layout, virtual_chunks=True)

    def test_ordinary_callback_costs_are_metadata_without_reordering(self):
        mesh = topology()
        communicator = SimpleNamespace(groups=SimpleNamespace(parallel=mesh, rank=0))
        arguments = (mesh, 0, (TensorSpec((2, 4), "float32"),), communicator)
        callback = StageCallbacks(lambda *_: None, lambda *_: None)
        plain = PipelineGraphBuilder(*arguments).build(3, callback, loss_grad_fn=lambda *_: None)
        profiled = PipelineGraphBuilder(*arguments, stage_costs=((1, 2), (3, 4))).build(
            3, callback, loss_grad_fn=lambda *_: None)
        self.assertEqual(plain.manifests, profiled.manifests)
        self.assertEqual(plain.global_dependencies, profiled.global_dependencies)
        for task in profiled.forward_ids.values():
            self.assertEqual(profiled.graph.tasks[task].estimated_seconds, 3)
        for task in profiled.backward_ids.values():
            self.assertEqual(profiled.graph.tasks[task].estimated_seconds, 4)


if __name__ == "__main__":
    unittest.main()
