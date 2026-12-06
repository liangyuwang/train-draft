"""Inference graph inspection shares execution topology without native setup."""
from functools import partial
import gc
from pathlib import Path
import subprocess
import sys
import unittest
import weakref

from tierweave.compiler.preview import describe_execution_plan
from tierweave.compiler.validation import describe_rank_graph
from tierweave.core.communication import GroupRegistry, GroupSpec, ParallelTopology, PipelinePath
from tierweave.core.pipeline_layout import PipelineLayout
from tierweave.inference.contracts import DistributedExecution, PipelineExecution
from tierweave.inference.engine.execution import InferenceEngine
from tierweave.inference.engine.graph import build_execution_graph
from tierweave.inference.engine.pipeline import _compute_stage, _transfer, build_pipeline_graph


class UnusableHandle:
    def __repr__(self):
        raise AssertionError("Graph inspection must not inspect native handles")


def parallel(kind, *, size=3, rank=0):
    group = GroupSpec(kind, kind, tuple(range(size)))
    pipeline = None
    if kind == "pp":
        topology = ParallelTopology(GroupRegistry(size, (group,)), (PipelinePath(group.ranks, group.name),))
        layout = PipelineLayout(topology, chunks=tuple(((f"blocks.{stage}",),) for stage in range(size)))
        pipeline = PipelineExecution(layout, rank, 8)
    return DistributedExecution(group, UnusableHandle(), rank, "inference.test.v1", pipeline=pipeline)


def pipeline_graph(execution, owner=None):
    if owner is None:
        return build_pipeline_graph(execution, InferenceEngine._prepare_compute,
                                    _compute_stage, _transfer, InferenceEngine._download)
    return build_pipeline_graph(execution, partial(InferenceEngine._prepare_compute, owner),
                                partial(_compute_stage, owner), partial(_transfer, owner),
                                partial(InferenceEngine._download, owner))


class InferencePlanGraphTests(unittest.TestCase):
    def test_local_and_collective_previews_require_no_native_binding(self):
        for kind in (None, "tp", "ep"):
            with self.subTest(kind=kind):
                execution = None if kind is None else parallel(kind)
                graph = build_execution_graph(InferenceEngine._compute, InferenceEngine._download, execution)
                preview = describe_execution_plan({0: graph})
                rank = preview.to_dict()["ranks"][0]
                self.assertEqual({task["id"] for task in rank["tasks"]}, {"compute", "logits"})
                self.assertEqual(rank["counts"]["communication_tasks"], 0 if kind is None else 1)
                self.assertTrue(all("action" not in task for task in rank["tasks"]))
                self.assertEqual(graph.fused_certificate is not None, kind is not None)

    def test_pipeline_preview_matches_bound_execution_graph_at_every_stage(self):
        for size in (2, 3):
            for rank in range(size):
                with self.subTest(size=size, rank=rank):
                    execution = parallel("pp", size=size, rank=rank)
                    unbound = pipeline_graph(execution)
                    bound = pipeline_graph(execution, owner=object())
                    self.assertEqual(describe_rank_graph(unbound), describe_rank_graph(bound))
                    self.assertEqual(describe_execution_plan({rank: unbound}).plan_id,
                                     describe_execution_plan({rank: bound}).plan_id)
                    self.assertEqual(len(unbound.tasks), 2 * size + 2)
                    self.assertEqual(unbound.tasks["logits"].dependencies, ("pipeline.logits",))
                    self.assertEqual(unbound.tasks["pipeline.logits"].dependencies,
                                     (f"pipeline.stage{size - 1}",))
                    self.assertIsNotNone(unbound.fused_certificate)

    def test_preview_does_not_retain_execution_owner_or_handle(self):
        class Owner:
            pass
        owner = Owner()
        execution = parallel("pp")
        owner_ref, handle_ref = weakref.ref(owner), weakref.ref(execution.process_group)
        graph = pipeline_graph(execution, owner)
        preview = describe_execution_plan({0: graph})
        del graph, owner, execution
        gc.collect()
        self.assertIsNone(owner_ref())
        self.assertIsNone(handle_ref())
        self.assertTrue(preview.plan_id)

    def test_graph_preview_remains_torch_and_optional_library_free(self):
        script = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'flashinfer', 'triton', 'transformer_engine'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from tests.test_inference_plan_graph import parallel, pipeline_graph
from tierweave.compiler.preview import describe_execution_plan
from tierweave.inference.engine.execution import InferenceEngine
from tierweave.inference.engine.graph import build_execution_graph
for kind in (None, 'tp', 'ep', 'pp'):
    binding = None if kind is None else parallel(kind)
    graph = (pipeline_graph(binding) if kind == 'pp' else
             build_execution_graph(InferenceEngine._compute, InferenceEngine._download, binding))
    assert describe_execution_plan({0: graph}).to_json()
"""
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True,
                                text=True, cwd=Path(__file__).resolve().parents[1], timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
