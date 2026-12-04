"""Neutral module/replica mappings pass through the actual metadata compiler."""
from dataclasses import replace
import json
import unittest

from tierweave.compiler import describe_execution_plan
from tierweave.core import (
    GroupRegistry,
    GroupSpec,
    Lane,
    ParallelTopology,
    PipelinePath,
    Task,
    TaskGraph,
)
from tierweave.training.inspection.preview import compile_training_preview
from test_training_preview import description


class NeutralTopologyPreviewTests(unittest.TestCase):
    def test_explicit_preview_exports_paths_without_inventing_legacy_axes(self):
        registry = GroupRegistry(4, (
            GroupSpec("pipe/a", "arbitrary", (0, 3)),
            GroupSpec("pipe/b", "arbitrary", (1, 2)),
        ))
        topology = ParallelTopology(registry, (
            PipelinePath((3, 0), "pipe/a"), PipelinePath((2, 1), "pipe/b"),
        ))
        graph = TaskGraph()
        graph.add(Task("local", Lane.CPU, lambda _: None))
        preview = describe_execution_plan({3: graph}, mesh=topology)
        payload = preview.to_dict()
        self.assertEqual(json.loads(preview.to_json()), payload)
        self.assertEqual(payload["mesh"]["pipeline_paths"], [
            {"ranks": [3, 0], "group": "pipe/a"}, {"ranks": [2, 1], "group": "pipe/b"},
        ])
        self.assertEqual(payload["mesh"]["pipeline_width"], 2)
        for field in ("ep_degree", "expert_dp_degree", "logical_shape", "rank_order", "nodes", "gpus_per_node"):
            self.assertNotIn(field, payload["mesh"])
        changed = replace(topology, pipeline_paths=(
            PipelinePath((0, 3), "pipe/a"), PipelinePath((2, 1), "pipe/b"),
        ))
        self.assertNotEqual(preview.plan_id, describe_execution_plan({3: graph}, mesh=changed).plan_id)


    def test_legacy_conversion_preserves_training_tasks_manifests_and_storage(self):
        legacy = description(stages=2, replicas=2, microbatches=3)
        neutral = replace(legacy, mesh=legacy.mesh.to_topology())
        before = compile_training_preview(legacy).to_dict()
        after = compile_training_preview(neutral).to_dict()
        self.assertEqual(before["ranks"], after["ranks"])
        self.assertEqual(before["metadata"], after["metadata"])
        self.assertEqual(before["mesh"]["pipeline_paths"], after["mesh"]["pipeline_paths"])
        self.assertIn("ep_degree", before["mesh"])
        self.assertNotIn("ep_degree", after["mesh"])


if __name__ == "__main__":
    unittest.main()
