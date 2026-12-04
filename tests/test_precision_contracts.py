"""Precision metadata and wire-identity contracts without tensor execution."""
from dataclasses import FrozenInstanceError, replace
import json
import pickle
from types import SimpleNamespace
import unittest

from tierweave.core import (
    AdapterCommunicationPrecision,
    AdapterComputePrecision,
    AdapterPhasePrecision,
    FusedOpContract,
    GroupSpec,
    ParallelMesh,
)
from tierweave.training.policy.contracts import AdapterPrecisionProfile, ParameterPrecision, PrecisionPolicy, ResolvedBlockPrecision
from tierweave.training.adapters.contracts import BlockCommunication, BlockPlan, Invocation
from tierweave.training.compilation.joint import normalize_block_plans


def parameter(key="weight", **changes):
    values = dict(key=key, weight_dtype="bfloat16", grad_storage_dtype="float32",
                  weight_residency="resident", gradient_residency="device",
                  master_weight_residency="cpu", optimizer_state_residency="cpu",
                  optimizer_kind="muon", muon_orthogonal_dtype="float32")
    return ParameterPrecision(**(values | changes))


def profile(*, forward_recipe="test.forward.v1", wire_dtype="bfloat16"):
    return AdapterPrecisionProfile(
        phases={
            "forward": AdapterPhasePrecision(
                roles={"worker": AdapterComputePrecision(
                    forward_recipe, inputs={"weight": "bfloat16", "activation": "bfloat16"},
                    outputs={"activation": "bfloat16"}, guarantees={"gemm_accumulator": "float32"})},
                communication=(AdapterCommunicationPrecision("activation", wire_dtype),)),
            "backward": AdapterPhasePrecision(
                roles={"worker": AdapterComputePrecision(
                    "test.backward.v1", outputs={"weight_gradient": "float32", "input_gradient": "bfloat16"})}),
        },
        rank_roles={0: "worker", 1: "worker"},
    )


def communication():
    return BlockCommunication(
        forward=FusedOpContract("test.forward.v1", "module", "layout.v1"),
        backward=FusedOpContract("test.backward.v1", "module", "layout.v1"),
    )


class PrecisionPolicyTests(unittest.TestCase):
    def test_policy_inherits_and_rejects_unimplemented_precision(self):
        self.assertEqual(PrecisionPolicy().to_dict(), {
            "weight_dtype": None, "grad_storage_dtype": None, "muon_orthogonal_dtype": None})
        for kwargs in ({"weight_dtype": "float64"}, {"weight_dtype": "float8_e4m3fn"},
                       {"grad_storage_dtype": "float16"}, {"muon_orthogonal_dtype": "float64"},
                       {"weight_dtype": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PrecisionPolicy(**kwargs)
        with self.assertRaises(FrozenInstanceError):
            PrecisionPolicy().weight_dtype = "float32"

    def test_effective_placement_and_optimizer_precision_must_agree(self):
        for changes in ({"gradient_residency": "cpu", "grad_storage_dtype": "bfloat16"},
                        {"weight_residency": "streamed", "master_weight_residency": "device"},
                        {"optimizer_kind": "adamw"}, {"muon_orthogonal_dtype": None},
                        {"optimizer_state_residency": "disk"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                parameter(**changes)
        resolved = parameter(optimizer_kind="adamw", muon_orthogonal_dtype=None).to_dict()
        for field in ("master_weight_dtype", "optimizer_state_dtype", "gradient_add_dtype",
                      "optimizer_elementwise_dtype"):
            self.assertEqual(resolved[field], "float32")
        self.assertEqual(ResolvedBlockPrecision((parameter(),)).to_dict()["global_norm_dtype"], "float32")

    def test_parameter_records_are_unique_and_order_independent(self):
        first, second = parameter("a"), parameter("b")
        self.assertEqual(ResolvedBlockPrecision((first, second)).signature,
                         ResolvedBlockPrecision((second, first)).signature)
        with self.assertRaises(ValueError):
            ResolvedBlockPrecision((first, first))
        with self.assertRaises(TypeError):
            ResolvedBlockPrecision((object(),))


class AdapterPrecisionTests(unittest.TestCase):
    def test_complete_block_plan_can_be_exchanged_without_thawing_precision(self):
        declared = BlockPlan("site", "recompute", communication(),
            ResolvedBlockPrecision((parameter(),), profile()))
        signature = declared.signature
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            with self.subTest(protocol=protocol):
                restored = pickle.loads(pickle.dumps({0: (declared,)}, protocol=protocol))[0][0]
                self.assertEqual(restored, declared)
                self.assertEqual(restored.signature, signature)
                for phase in ("forward", "backward"):
                    self.assertEqual(restored.contract(phase), declared.contract(phase))
                adapter = restored.precision.adapter
                compute = adapter.phases["forward"].roles["worker"]
                for mapping, key, value in ((adapter.phases, "forward", None),
                        (adapter.rank_roles, 0, "other"),
                        (adapter.phases["forward"].roles, "worker", None),
                        (compute.inputs, "weight", "float32"),
                        (compute.outputs, "activation", "float32"),
                        (compute.guarantees, "gemm_accumulator", "unknown")):
                    with self.assertRaises(TypeError):
                        mapping[key] = value

    def test_inputs_are_copied_frozen_and_serialized_without_live_objects(self):
        guarantees = {"gemm_accumulator": "float32"}
        inputs = {"weight": "bfloat16"}
        compute = AdapterComputePrecision("vendor.mixed@2", inputs=inputs, guarantees=guarantees)
        roles = {"worker": compute}
        phases = {"forward": AdapterPhasePrecision(roles)}
        ranks = {1: "worker", 0: "worker"}
        declared = AdapterPrecisionProfile(phases, ranks)
        before = declared.signature
        inputs["weight"] = "float32"
        guarantees["gemm_accumulator"] = "unknown"
        roles.clear()
        phases.clear()
        ranks.clear()
        self.assertEqual(declared.signature, before)
        with self.assertRaises(TypeError):
            declared.phases["backward"] = declared.phases["forward"]
        with self.assertRaises(TypeError):
            compute.inputs["weight"] = "float32"
        payload = declared.to_dict()
        self.assertEqual(json.loads(json.dumps(payload)), payload)
        payload["phases"]["forward"]["roles"]["worker"]["inputs"]["weight"] = "float32"
        self.assertEqual(declared.signature, before)

    def test_different_local_roles_share_one_global_contract(self):
        declared = AdapterPrecisionProfile({"forward": AdapterPhasePrecision({
            "encoder": AdapterComputePrecision("vendor.fp8_encode.v1", outputs={"activation": "float8_e4m3fn"}),
            "decoder": AdapterComputePrecision("vendor.bf16_decode.v1", inputs={"activation": "bfloat16"}),
        })}, {0: "encoder", 1: "decoder"})
        declared.validate_participants((0, 1), phase="forward")
        self.assertNotEqual(declared.phases["forward"].roles["encoder"].signature,
                            declared.phases["forward"].roles["decoder"].signature)
        plans = [BlockPlan("block", "retain", communication(), ResolvedBlockPrecision(
            (parameter(master_weight_residency=placement),), declared)) for placement in ("cpu", "device")]
        self.assertEqual(plans[0].contract("forward"), plans[1].contract("forward"))
        self.assertNotEqual(plans[0].signature, plans[1].signature)

    def test_missing_phase_role_and_replay_role_are_rejected(self):
        compute = AdapterComputePrecision("test.compute.v1")
        declared = AdapterPrecisionProfile({
            "forward": AdapterPhasePrecision({"producer": compute}),
            "backward": AdapterPhasePrecision({"worker": compute}),
        }, {0: "worker", 1: "producer"})
        declared.validate_participants((0,), phase="backward")
        with self.assertRaisesRegex(ValueError, "participant 0"):
            declared.validate_participants((0,), phase="backward", replay=True)
        with self.assertRaisesRegex(ValueError, "participant 2"):
            declared.validate_participants((2,), phase="backward")
        with self.assertRaises(ValueError):
            declared.validate_participants((0, 0), phase="backward")
        with self.assertRaises(ValueError):
            replace(declared, rank_roles={0: "absent"})

    def test_unknown_arithmetic_is_explicit_not_a_wire_or_port_dtype(self):
        compute = AdapterComputePrecision("test.compute.v1", guarantees={"gemm_accumulator": "unknown"})
        self.assertEqual(compute.to_dict()["guarantees"]["gemm_accumulator"], "unknown")
        for kwargs in ({"inputs": {"activation": "unknown"}}, {"outputs": {"activation": "float128"}}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AdapterComputePrecision("test.compute.v1", **kwargs)
        with self.assertRaises(ValueError):
            AdapterCommunicationPrecision("gradient", "backend_defined")
        declared = AdapterCommunicationPrecision("gradient", "bfloat16", reduction="sum")
        self.assertEqual(declared.reduction_dtype, "backend_defined")

    def test_float64_reference_ports_do_not_expand_training_storage_precision(self):
        compute = AdapterComputePrecision(
            "test.float64_reference.v1", inputs={"activation": "float64", "weight": "float64"},
            outputs={"activation": "float64"}, guarantees={"recurrence_state": "float64"},
        )
        self.assertEqual(compute.inputs["activation"], "float64")
        self.assertEqual(compute.outputs["activation"], "float64")
        json.dumps(compute.to_dict())
        with self.assertRaises(ValueError):
            PrecisionPolicy(weight_dtype="float64")
        with self.assertRaises(ValueError):
            parameter(weight_dtype="float64")

    def test_quantized_payload_declares_scale_and_decode_reduction(self):
        payload = AdapterCommunicationPrecision("gradient", "uint8", codec="vendor.int8.v2",
            scale_dtype="float32", scale_schema="vendor.per_channel.v1",
            reduction="decode_sum", reduction_dtype="float32")
        self.assertEqual(payload.to_dict()["reduction"], "decode_sum")
        for changes in ({"scale_schema": None}, {"scale_dtype": None}, {"reduction": "sum"},
                        {"codec": "unversioned"}, {"scale_dtype": "float64"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(payload, **changes)
        with self.assertRaisesRegex(ValueError, "Encoded/scaled"):
            AdapterCommunicationPrecision("gradient", "bfloat16", scale_dtype="float32",
                scale_schema="app.tensor_scale.v1", reduction="sum")

    def test_map_and_payload_order_do_not_change_signature(self):
        one = AdapterComputePrecision("app.compute.v1", inputs={"weight": "bfloat16", "activation": "float32"})
        two = AdapterComputePrecision("app.compute.v1", inputs={"activation": "float32", "weight": "bfloat16"})
        payloads = (AdapterCommunicationPrecision("a", "bfloat16"),
                    AdapterCommunicationPrecision("b", "float32"))
        first = AdapterPhasePrecision({"z": one, "a": two}, payloads)
        second = AdapterPhasePrecision({"a": two, "z": one}, tuple(reversed(payloads)))
        self.assertEqual(first.signature, second.signature)
        with self.assertRaises(ValueError):
            AdapterPhasePrecision({"z": one}, (payloads[0], payloads[0]))
        for version in (True, 1.0, 2):
            with self.subTest(version=version), self.assertRaises(ValueError):
                AdapterPrecisionProfile({"forward": first}, schema_version=version)


class BlockPrecisionIdentityTests(unittest.TestCase):
    def test_local_storage_changes_plan_but_not_collective_contract(self):
        baseline = BlockPlan("block", "recompute", communication(),
                             ResolvedBlockPrecision((parameter(),), profile()))
        changed = replace(baseline, precision=ResolvedBlockPrecision(
            (parameter(master_weight_residency="device", optimizer_state_residency="device"),), profile()))
        self.assertNotEqual(baseline.signature, changed.signature)
        for phase in ("forward", "backward"):
            self.assertEqual(baseline.contract(phase), changed.contract(phase))

    def test_adapter_wire_change_enters_wire_identity(self):
        baseline = BlockPlan("block", "retain", communication(), ResolvedBlockPrecision((), profile()))
        changed = replace(baseline, precision=ResolvedBlockPrecision((), profile(wire_dtype="float32")))
        self.assertNotEqual(baseline.contract("forward"), changed.contract("forward"))
        self.assertEqual(baseline.contract("backward"), changed.contract("backward"))

    def test_recomputed_backward_identity_includes_forward_recipe(self):
        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy):
                baseline = BlockPlan("block", policy, communication(), ResolvedBlockPrecision((), profile()))
                changed = replace(baseline, precision=ResolvedBlockPrecision(
                    (), profile(forward_recipe="test.forward.v2")))
                self.assertNotEqual(baseline.contract("forward"), changed.contract("forward"))
                self.assertEqual(baseline.contract("backward") == changed.contract("backward"), policy == "retain")

    def test_adapter_communication_requires_corresponding_phase_contract(self):
        resolved = ResolvedBlockPrecision((), profile())
        for declared in (None, BlockCommunication(backward=communication().backward)):
            with self.subTest(communication=declared), self.assertRaisesRegex(ValueError, "forward"):
                BlockPlan("block", "retain", declared, resolved)
        with self.assertRaises(TypeError):
            BlockPlan("block", precision=PrecisionPolicy())

    def test_invocation_propagates_resolved_precision_and_legacy_contract_is_stable(self):
        resolved = ResolvedBlockPrecision((parameter(),))
        invocation = Invocation("block", SimpleNamespace(activation_policy="retain"), precision=resolved)
        self.assertIs(invocation.plan.precision, resolved)
        legacy = BlockPlan("block", "retain", communication())
        changed = replace(legacy, precision=resolved)
        self.assertEqual(legacy.contract("forward"), changed.contract("forward"))
        self.assertNotEqual(legacy.signature, changed.signature)

    def test_joint_registry_rejects_missing_precision_participant(self):
        mesh = ParallelMesh(2, 1, extra_groups=(GroupSpec("module", "custom", (0, 1)),))
        declared = replace(profile(), rank_roles={0: "worker"})
        plan = BlockPlan("block", "retain", communication(), ResolvedBlockPrecision((), declared))
        with self.assertRaisesRegex(ValueError, "participant 1"):
            normalize_block_plans(mesh, {0: (plan,), 1: (plan,)})

    def test_joint_registry_checks_pure_forward_replay_role_inside_backward(self):
        mesh = ParallelMesh(2, 1, extra_groups=(GroupSpec("module", "custom", (0, 1)),))
        compute = AdapterComputePrecision("app.compute.v1")
        declared = AdapterPrecisionProfile({
            "forward": AdapterPhasePrecision({"forward_only": compute}),
            "backward": AdapterPhasePrecision({"worker": compute}),
        }, {0: "worker", 1: "worker"})
        contract = BlockCommunication(backward=communication().backward)
        plan = BlockPlan("block", "retain", contract, ResolvedBlockPrecision((), declared))
        normalize_block_plans(mesh, {0: (plan,), 1: (plan,)})
        replayed = replace(plan, activation_policy="recompute")
        with self.assertRaisesRegex(ValueError, "forward.*participant 0"):
            normalize_block_plans(mesh, {0: (replayed,), 1: (replayed,)})


if __name__ == "__main__":
    unittest.main()
