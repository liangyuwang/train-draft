"""Neutral module/replica mappings pass through the actual metadata compiler."""
import builtins
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from examples.inspect_module_groups import module_description
from tierweave.compiler import describe_execution_plan
from tierweave.training.adapters.contracts import BlockCommunication
from tierweave.core import (
    FusedOpContract,
    GroupRegistry,
    GroupSpec,
    Lane,
    ParallelTopology,
    PipelinePath,
    Task,
    TaskGraph,
)
from tierweave.runtime import ProcessGroups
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

    def test_four_rank_module_and_replica_mapping_compiles_without_torch(self):
        model = module_description()
        original_import = builtins.__import__

        def no_torch(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("Metadata previews must not import PyTorch")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", no_torch), patch.object(
            ProcessGroups, "create", side_effect=AssertionError("No process group allocation"),
        ):
            payload = compile_training_preview(model).to_dict()
        self.assertEqual(payload["validation"]["joint_graphs"], "passed")
        self.assertFalse(payload["metadata"]["runtime_verified"])
        for rank in payload["ranks"]:
            number = rank["rank"]
            module = "module/moe0" if number < 2 else "module/moe1"
            replica = "replica/expertA" if number % 2 == 0 else "replica/expertB"
            fused = [call for call in rank["manifest"] if call["operation"] == "fused"]
            self.assertTrue(fused)
            self.assertEqual({call["group"] for call in fused}, {module})
            reductions = [call for call in rank["manifest"] if call["operation"] == "reduce"]
            self.assertEqual({call["group"] for call in reductions}, {replica, "replica/dense"})
            self.assertEqual({call["root"] for call in reductions if call["group"] == replica}, {number % 2})
            # The complete registered matrices remain 16-element optimizer units.
            self.assertEqual({tuple(call["shape"]) for call in reductions}, {(16,)})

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

    def test_group_declaration_order_and_diagnostic_kinds_do_not_change_execution(self):
        model = module_description()
        original = compile_training_preview(model)
        reversed_registry = GroupRegistry(4, tuple(reversed(model.mesh.registry.groups)))
        reordered = replace(model, mesh=replace(model.mesh, registry=reversed_registry))
        self.assertEqual(original.plan_id, compile_training_preview(reordered).plan_id)
        renamed_kinds = GroupRegistry(4, tuple(replace(group, kind="application_label")
            if group.name != "world" else group for group in model.mesh.registry.groups))
        relabelled = replace(model, mesh=replace(model.mesh, registry=renamed_kinds))
        self.assertEqual(original.to_dict()["ranks"], compile_training_preview(relabelled).to_dict()["ranks"])

    def test_each_block_selects_its_own_participant_group(self):
        model = module_description()
        registry = GroupRegistry(4, (*model.mesh.registry.groups,
                                    GroupSpec("module/dense", "module", (0, 1, 2, 3))))
        protocol = BlockCommunication(
            forward=FusedOpContract("example.dense.forward.v1", "module/dense", "whole-parameters"),
            backward=FusedOpContract("example.dense.backward.v1", "module/dense", "whole-parameters"),
        )
        ranks = tuple(replace(rank, invocations=(
            replace(rank.invocations[0], communication=protocol), rank.invocations[1],
        )) for rank in model.ranks)
        payload = compile_training_preview(replace(model,
            mesh=replace(model.mesh, registry=registry), ranks=ranks)).to_dict()
        for rank in payload["ranks"]:
            groups = {call["group"] for call in rank["manifest"] if call["operation"] == "fused"}
            self.assertEqual(groups, {"module/dense", "module/moe0" if rank["rank"] < 2 else "module/moe1"})


if __name__ == "__main__":
    unittest.main()
