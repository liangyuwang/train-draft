"""Block-communication preview definitions; no project execution during development."""
import builtins
from dataclasses import asdict, replace
import json
import unittest
from unittest.mock import patch

from tierweave.training.adapters.contracts import BlockCommunication, BlockPlan
from tierweave.core import FusedOpContract, GroupSpec, ParallelMesh, SchedulingPolicy
from tierweave.training.state.ownership import ParameterPlacement
from tierweave.core.tensors import TensorSpec
from tierweave.runtime import ProcessGroups
from tierweave.training.inspection.preview import InvocationDescription, ParameterDescription, RankDescription, TrainingDescription, compile_training_preview


def communicating_description(stages=2, *, microbatches=3, policy="recompute", signature="float32[2,4]"):
    groups = tuple(GroupSpec(f"module/{stage}", "custom_module", (stage, stage + stages))
                   for stage in range(stages))
    mesh = ParallelMesh(stages * 2, 1, stages, extra_groups=groups)
    parameters = tuple(ParameterDescription(ParameterPlacement(
        f"stage{stage}.weight", stage, f"dense_dp/{stage}", stage, (4, 4), "float32",
    )) for stage in range(stages))
    ranks = []
    for rank in range(mesh.world_size):
        stage = mesh.coordinates(rank)[1]
        communication = BlockCommunication(
            forward=FusedOpContract("test.module.forward.v1", f"module/{stage}", signature),
            backward=FusedOpContract("test.module.backward.v1", f"module/{stage}", signature),
            forward_resources={"nic": 1}, backward_resources={"nic": 1},
        )
        ranks.append(RankDescription(rank, (
            InvocationDescription("distributed", (f"stage{stage}.weight",),
                                  activation_policy=policy, communication=communication),
            InvocationDescription("local", (f"stage{stage}.weight",)),
        )))
    return TrainingDescription(mesh, parameters, ranks,
        tuple(TensorSpec((2, 4), "float32") for _ in range(stages - 1)),
        microbatches=microbatches, scheduling=SchedulingPolicy({"nic": 1}, max_in_flight=64))


class BlockTrainingPreviewTests(unittest.TestCase):
    def test_declared_block_phases_share_the_training_manifest_and_resource_policy(self):
        for stages in (1, 2):
            for policy in ("recompute", "retain"):
                with self.subTest(stages=stages, policy=policy):
                    model = communicating_description(stages, policy=policy)
                    original_import = builtins.__import__

                    def no_torch(name, *args, **kwargs):
                        if name == "torch" or name.startswith("torch."):
                            raise AssertionError("Block communication previews must not import PyTorch")
                        return original_import(name, *args, **kwargs)

                    with patch("builtins.__import__", no_torch), patch.object(
                            ProcessGroups, "create", side_effect=AssertionError("No process groups")):
                        preview = compile_training_preview(model)
                    payload = preview.to_dict()
                    self.assertEqual(json.loads(preview.to_json()), payload)
                    self.assertEqual(payload["metadata"]["scheduling"]["capacities"], {"nic": 1})
                    for rank in payload["ranks"]:
                        communication = model.ranks[rank["rank"]].invocations[0].communication
                        plan = BlockPlan("distributed", policy, communication)
                        calls = {call["order"]: call for call in rank["manifest"]}
                        tasks = {task["id"]: task for task in rank["tasks"]}
                        self.assertEqual(sum(task["fused"] is not None for task in tasks.values()),
                                         2 * model.microbatches)
                        for microbatch in range(model.microbatches):
                            stage = model.mesh.coordinates(rank["rank"])[1]
                            for task_id, phase in ((f"step0/mb{microbatch}/f0", "forward"),
                                    (f"pipeline.stage{stage}.mb{microbatch}.backward", "backward")):
                                task = tasks[task_id]
                                self.assertEqual(task["fused"], asdict(plan.contract(phase)))
                                self.assertEqual(task["resources"], {"nic": 1})
                                self.assertEqual(calls[task["communication_order"]]["fused"], task["fused"])
                        declared = payload["metadata"]["invocations"][rank["rank"]]["calls"][0]["communication"]
                        self.assertEqual(declared["forward_resources"], {"nic": 1})

    def test_protocol_and_policy_changes_alter_plan_identity(self):
        baseline = compile_training_preview(communicating_description(1)).plan_id
        self.assertNotEqual(baseline, compile_training_preview(
            communicating_description(1, signature="float32[4,4]")).plan_id)
        self.assertNotEqual(baseline, compile_training_preview(
            communicating_description(1, policy="retain")).plan_id)

    def test_missing_participant_and_incompatible_replay_are_rejected(self):
        model = communicating_description(1)
        for change in ({"communication": None}, {"activation_policy": "retain"}):
            with self.subTest(change=change):
                ranks = list(model.ranks)
                ranks[1] = replace(ranks[1], invocations=(
                    replace(ranks[1].invocations[0], **change), ranks[1].invocations[1],
                ))
                with self.assertRaises(ValueError):
                    compile_training_preview(replace(model, ranks=tuple(ranks)))

    def test_pure_local_blocks_can_use_different_policies_across_participants(self):
        model = communicating_description(1)
        ranks = list(model.ranks)
        ranks[1] = replace(ranks[1], invocations=(ranks[1].invocations[0],
                           replace(ranks[1].invocations[1], activation_policy="retain")))
        compile_training_preview(replace(model, ranks=tuple(ranks)))

    def test_declarations_require_explicit_scheduling_and_valid_contract_metadata(self):
        model = communicating_description(1)
        with self.assertRaisesRegex(ValueError, "SchedulingPolicy"):
            replace(model, scheduling=None)
        with self.assertRaises(TypeError):
            replace(model, scheduling={"nic": 1})
        with self.assertRaises(TypeError):
            InvocationDescription("invalid", ("weight",), communication=object())


if __name__ == "__main__":
    unittest.main()
