"""Block protocol planning definitions; source-checked, not executed here."""
from dataclasses import replace
import pickle
from types import SimpleNamespace
import unittest

from tierweave.training.adapters.contracts import BlockCommunication, BlockPlan, Invocation
from tierweave.core import FusedOpContract, GroupSpec, ParallelMesh, TensorSpec, validate_manifests
from tierweave.training.state.ownership import ParameterPlacement
from tierweave.training import PipelineGraphBuilder, StageCallbacks, plan_joint_communication
from tierweave.training.compilation.joint import normalize_block_plans


def pipeline_metadata(mesh, microbatches):
    communicator = SimpleNamespace(groups=SimpleNamespace(mesh=mesh, rank=0))
    builder = PipelineGraphBuilder(mesh, 0, tuple(
        TensorSpec((2, 4), "float32") for _ in range(mesh.pp_degree - 1)), communicator)
    return builder.build(microbatches, StageCallbacks(lambda *_: None, lambda *_: None),
                         input_fn=lambda _: None, loss_grad_fn=lambda *_: None,
                         synchronize_step=False)


def parameters(mesh):
    return tuple(ParameterPlacement(f"stage{stage}.weight", stage, f"dense_dp/{stage}",
                                    mesh.rank(0, stage, 0), (4, 4), "float32")
                 for stage in range(mesh.pp_degree))


def communication(group, *, ordering="completion"):
    settings = {"ordering": ordering}
    if ordering == "launch":
        settings["launch_domain"] = "module.isolated.v1"
    return BlockCommunication(
        FusedOpContract("module.forward.v1", group, "float32;shape=2x4", **settings),
        FusedOpContract("module.backward.v1", group, "float32;shape=2x4", **settings),
        forward_resources={"module/context": 1}, backward_resources={"module/context": 1},
    )


def plans(mesh, policy="recompute"):
    return {rank: (BlockPlan("plain"), BlockPlan("first", policy, communication(
                f"module/{mesh.coordinates(rank)[1]}")), BlockPlan("second", policy, communication(
                f"module/{mesh.coordinates(rank)[1]}")))
            for rank in range(mesh.world_size)}


def with_module_groups(stages):
    base = ParallelMesh(stages * 2, 1, stages)
    return replace(base, extra_groups=tuple(
        GroupSpec(f"module/{stage}", "custom", tuple(
            rank for rank in range(base.world_size) if base.coordinates(rank)[1] == stage))
        for stage in range(stages)))


def compile_plan(mesh, block_plans, microbatches=3):
    registry = parameters(mesh)
    return plan_joint_communication(mesh, pipeline_metadata(mesh, microbatches), registry,
        microbatches=microbatches, parameter_order=tuple(item.key for item in registry),
        statistics=False, block_plans=block_plans)


class BlockCommunicationPlanTests(unittest.TestCase):
    def test_control_plane_pickle_preserves_contracts_and_resource_immutability(self):
        forward = FusedOpContract("forward.v1", "module/0", "layout=v1")
        backward = FusedOpContract("backward.v1", "module/0", "layout=v1")
        for declared in (BlockCommunication(forward=forward),
                         BlockCommunication(backward=backward),
                         communication("module/0", ordering="launch")):
            plan = BlockPlan("site", "retain", declared)
            for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
                with self.subTest(phase=declared.signature, protocol=protocol):
                    restored = pickle.loads(pickle.dumps((declared, plan), protocol=protocol))
                    self.assertEqual(restored, (declared, plan))
                    self.assertEqual(restored[1].signature, plan.signature)
                    for phase in ("forward", "backward"):
                        self.assertEqual(restored[1].contract(phase), plan.contract(phase))
                        resources = getattr(restored[0], f"{phase}_resources")
                        with self.assertRaises(TypeError):
                            resources["module/context"] = 2

    def test_invocation_exposes_inert_metadata_and_freezes_resources(self):
        resources = {"module/context": 1}
        contract = FusedOpContract("forward.v1", "world", "layout=v1")
        declared = BlockCommunication(forward=contract, forward_resources=resources)
        call = Invocation("site", SimpleNamespace(activation_policy="retain"), communication=declared)
        resources["module/context"] = 3
        self.assertEqual(call.plan, BlockPlan("site", "retain", declared))
        self.assertEqual(call.plan.communication.forward_resources["module/context"], 1)
        with self.assertRaises(TypeError):
            call.plan.communication.forward_resources["module/context"] = 2
        self.assertEqual(call.plan.contract("forward").protocol, contract.protocol)
        self.assertIn("site", call.plan.contract("forward").signature)

    def test_recompute_forward_needs_whole_backward_with_same_participants(self):
        forward = FusedOpContract("forward.v1", "world", "shape=4")
        with self.assertRaisesRegex(ValueError, "including replay"):
            BlockPlan("site", "recompute", BlockCommunication(forward=forward))
        with self.assertRaisesRegex(ValueError, "same participant group"):
            BlockPlan("site", "recompute", BlockCommunication(
                forward, FusedOpContract("backward.v1", "other", "shape=4")))
        with self.assertRaisesRegex(ValueError, "at least one"):
            BlockCommunication()
        with self.assertRaisesRegex(ValueError, "require a communication contract"):
            BlockCommunication(forward=forward, backward_resources={"module/context": 1})
        with self.assertRaisesRegex(ValueError, "positive integers"):
            BlockCommunication(forward=forward, forward_resources={"module/context": True})

    def test_joint_order_contains_whole_f_and_b_in_block_execution_order(self):
        for stages in (1, 2, 4):
            mesh = with_module_groups(stages)
            for policy in ("recompute", "retain"):
                with self.subTest(stages=stages, policy=policy):
                    plan = compile_plan(mesh, plans(mesh, policy))
                    validate_manifests(mesh.groups(), plan.manifests)
                    self.assertEqual(len(plan.block_orders), mesh.world_size * 3 * 4)
                    for rank, calls in plan.manifests.items():
                        for microbatch in range(3):
                            first_f = plan.block_orders[rank, microbatch, "first", "forward"]
                            second_f = plan.block_orders[rank, microbatch, "second", "forward"]
                            first_b = plan.block_orders[rank, microbatch, "first", "backward"]
                            second_b = plan.block_orders[rank, microbatch, "second", "backward"]
                            self.assertLess(first_f, second_f)
                            self.assertLess(second_f, second_b)
                            self.assertLess(second_b, first_b)
                            self.assertLess(first_b, plan.commit_order)
                        fused = [call for call in calls if call.operation == "fused"]
                        self.assertEqual(len(fused), 12)
                        self.assertTrue(all(call.fused.completion == "task" for call in fused))
                        self.assertEqual(calls[-1].order, plan.commit_order)

    def test_group_participants_share_ordinals_and_policy_sensitive_backward_signature(self):
        mesh = with_module_groups(2)
        declared = plans(mesh)
        plan = compile_plan(mesh, declared, microbatches=1)
        for stage in range(mesh.pp_degree):
            ranks = next(group.ranks for group in mesh.groups() if group.name == f"module/{stage}")
            for phase in ("forward", "backward"):
                self.assertEqual(len({plan.block_orders[rank, 0, "first", phase] for rank in ranks}), 1)
        retained = replace(declared[0][1], activation_policy="retain")
        self.assertEqual(retained.contract("forward"), declared[0][1].contract("forward"))
        self.assertNotEqual(retained.contract("backward"), declared[0][1].contract("backward"))
        declared[0] = (declared[0][0], retained, declared[0][2])
        with self.assertRaisesRegex(ValueError, "replay policy"):
            compile_plan(mesh, declared)

    def test_missing_unknown_and_nonparticipant_declarations_are_rejected(self):
        mesh = with_module_groups(1)
        declared = plans(mesh)
        declared[1] = (BlockPlan("plain"), BlockPlan("first"), declared[1][2])
        with self.assertRaisesRegex(ValueError, "missing a participant"):
            normalize_block_plans(mesh, declared)
        with self.assertRaisesRegex(ValueError, "every global rank"):
            normalize_block_plans(mesh, {0: plans(mesh)[0]})
        declared = {rank: (BlockPlan("site", "retain", BlockCommunication(forward=
            FusedOpContract("forward.v1", "not-registered", "shape=4"))),)
            for rank in range(mesh.world_size)}
        with self.assertRaisesRegex(ValueError, "unknown group"):
            normalize_block_plans(mesh, declared)
        nonmember = replace(mesh, extra_groups=(*mesh.extra_groups, GroupSpec("only-zero", "custom", (0,))))
        declared[1] = (BlockPlan("site", "retain", BlockCommunication(forward=
            FusedOpContract("forward.v1", "only-zero", "shape=4"))),)
        declared[0] = (BlockPlan("plain"),)
        with self.assertRaisesRegex(ValueError, "nonparticipant"):
            normalize_block_plans(nonmember, declared)

    def test_inconsistent_block_order_and_cross_stage_wait_cycles_are_rejected(self):
        mesh = with_module_groups(1)
        declared = plans(mesh)
        declared[1] = tuple(reversed(declared[1]))
        with self.assertRaisesRegex(ValueError, "cycle"):
            compile_plan(mesh, declared)
        pipeline = ParallelMesh(2, 1, 2)
        # Stage 1 cannot enter its forward before stage 0 sends the activation;
        # a forward protocol that waits for both stages creates a real cycle.
        declared = {rank: (BlockPlan("site", "recompute", communication("world")),)
                    for rank in range(pipeline.world_size)}
        with self.assertRaisesRegex(ValueError, "cycle"):
            compile_plan(pipeline, declared)

    def test_metadata_without_communication_preserves_legacy_joint_plan(self):
        mesh = with_module_groups(2)
        registry = parameters(mesh)
        metadata = pipeline_metadata(mesh, 3)
        kwargs = dict(microbatches=3, parameter_order=tuple(item.key for item in registry), statistics=False)
        legacy = plan_joint_communication(mesh, metadata, registry, **kwargs)
        declared = plan_joint_communication(mesh, metadata, registry, **kwargs,
            block_plans={rank: (BlockPlan("plain"),) for rank in range(mesh.world_size)})
        self.assertEqual(declared.manifests, legacy.manifests)
        self.assertEqual(declared.global_dependencies, legacy.global_dependencies)
        self.assertFalse(declared.block_orders)

    def test_launch_contract_is_preserved_without_splitting_the_backward_protocol(self):
        mesh = with_module_groups(1)
        declared = {rank: (BlockPlan("site", "recompute", communication("module/0", ordering="launch")),)
                    for rank in range(mesh.world_size)}
        plan = compile_plan(mesh, declared, microbatches=1)
        fused = [call for call in plan.manifests[0] if call.operation == "fused"]
        self.assertEqual(len(fused), 2)
        self.assertTrue(all(call.fused.ordering == "launch" for call in fused))
        self.assertTrue(all(call.fused.launch_domain == "module.isolated.v1" for call in fused))


if __name__ == "__main__":
    unittest.main()
