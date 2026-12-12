"""Precision metadata follows actual parameter storage and adapter contracts."""
from dataclasses import replace
import unittest

from tierweave.training.state.ownership import ParameterPlacement
from tierweave.core import ParallelMesh
from tierweave.core.precision import (
    AdapterComputePrecision,
    AdapterCommunicationPrecision,
    AdapterPhasePrecision,
)
from tierweave.training.policy.contracts import AdapterPrecisionProfile, ResolvedBlockPrecision
from tierweave.training import (
    EngineConfig, InvocationDescription, OptimizerConfig, ParameterDescription,
    RankDescription, TrainingDescription, compile_training_preview,
)
from tierweave.training.policy.precision import resolve_parameter_precision
from tierweave.training.state.store import ParameterSpec

from test_block_training_preview import communicating_description


def cpu_gradient_description(*, kind="adamw", master="cpu", state="cpu", device="cuda"):
    parameter = ParameterDescription(
        ParameterPlacement("weight", 0, "dense_dp/0", 0, (2, 2), "float32"),
        optimizer=OptimizerConfig(kind=kind, orthogonal_dtype="bfloat16"),
        gradient_residency="cpu", master_weight_residency=master,
        optimizer_state_residency=state,
    )
    return TrainingDescription(ParallelMesh(1, 1), (parameter,),
        (RankDescription(0, (InvocationDescription("first", ("weight",)),
                             InvocationDescription("shared", ("weight",)))),), (), device_type=device)


def profile(*, recipe="adapter.test.v1", wire_dtype="float32", communication=False):
    compute = AdapterComputePrecision(recipe=recipe, inputs={"weight": "float32"},
                                      outputs={"activation": "float32"})
    transfers = ((AdapterCommunicationPrecision("exchange", wire_dtype),) if communication else ())
    phase = AdapterPhasePrecision(roles={"worker": compute}, communication=transfers)
    return AdapterPrecisionProfile(phases={"forward": phase, "backward": phase},
                                   rank_roles={0: "worker", 1: "worker"} if communication else {})


class BlockPrecisionPreviewTests(unittest.TestCase):
    def test_every_legacy_invocation_records_resolved_shared_parameter_precision(self):
        payload = compile_training_preview(cpu_gradient_description()).to_dict()
        calls = payload["metadata"]["invocations"][0]["calls"]
        self.assertEqual(len(calls), 2)
        first, shared = (call["precision"] for call in calls)
        self.assertEqual(first, shared)
        parameter = first["parameters"][0]
        self.assertEqual(parameter["key"], "weight")
        self.assertEqual(parameter["weight_dtype"], "float32")
        self.assertEqual(parameter["grad_storage_dtype"], "float32")
        self.assertIsNone(parameter["muon_orthogonal_dtype"])

    def test_device_accumulation_and_cpu_reduction_report_independent_math_locations(self):
        model = cpu_gradient_description(kind="muon")
        parameter = replace(model.parameters[0], gradient_residency="device", gradient_reduction_device="cpu",
                            grad_storage_dtype="bfloat16")
        payload = compile_training_preview(replace(model, parameters=(parameter,)),
                                           config=EngineConfig(max_grad_norm=1.)).to_dict()
        metadata = payload["metadata"]
        report = metadata["invocations"][0]["calls"][0]["precision"]["parameters"][0]
        gradient = report["roles"]["gradient"]
        self.assertEqual(gradient["storage"], {"device": "cuda", "dtype": "bfloat16"})
        self.assertEqual(gradient["math"]["add_dtype"], "float32")
        self.assertEqual((gradient["communication"]["device"], gradient["communication"]["wire_dtype"]),
                         ("cpu", "bfloat16"))
        self.assertEqual([phase["device"] for phase in report["optimizer_execution"]["phases"]],
                         ["cpu", "cpu", "cuda", "cuda"])
        self.assertEqual(metadata["gradient_statistics"]["communication_domain"], "cpu")

    def test_tp_managed_optimizer_uses_device_math_after_cpu_dp_reduction(self):
        from test_optimizer_task_graph import fixture

        layout, topology = fixture(reduction_device="cpu")
        groups = {g.name: g for g in topology.groups()}
        parameters = tuple(ParameterDescription(p, gradient_reduction_device="cpu") for p in layout.placements)
        ranks = tuple(RankDescription(rank, (InvocationDescription("tp",
            tuple(p.key for p in layout.placements if rank in groups[p.group].ranks)),))
            for rank in range(topology.world_size))
        result = compile_training_preview(TrainingDescription(topology, parameters, ranks, (), layout_plan=layout))
        metadata = result.to_dict()["metadata"]
        for rank in range(topology.world_size):
            local = metadata["invocations"][rank]["calls"][0]["precision"]["parameters"]
            for item in local:
                self.assertEqual(item["roles"]["gradient"]["communication"]["device"], "cpu")
                self.assertEqual({p["device"] for p in item["optimizer_execution"]["phases"]}, {"cuda"})
            task_states = sum(task.state_bytes for task in layout.optimizer_plan.tasks_by_host.get(rank, ()))
            self.assertEqual(metadata["resources"][rank]["cpu_owner_optimizer_state_bytes"], task_states)

    def test_math_location_is_derived_from_whole_update_path(self):
        for kind in ("adamw", "muon"):
            for master, state in (("cpu", "cpu"), ("device", "cpu"), ("cpu", "device")):
                with self.subTest(kind=kind, master=master, state=state):
                    payload = compile_training_preview(cpu_gradient_description(
                        kind=kind, master=master, state=state)).to_dict()
                    roles = payload["metadata"]["invocations"][0]["calls"][0]["precision"]["parameters"][0]["roles"]
                    candidate = "cpu" if master == state == "cpu" else "cuda"
                    self.assertEqual(roles["optimizer_state"]["math"]["device"], candidate)
                    self.assertEqual(roles["optimizer_state"]["storage"]["device"],
                                     "cpu" if state == "cpu" else "cuda")
                    self.assertEqual(roles["master_weight"]["math"]["device"],
                                     "cpu" if master == "cpu" else "cuda")
                    self.assertEqual(roles["update_direction"]["math"]["device"],
                                     "cuda" if kind == "muon" else candidate)
                    if kind == "muon":
                        self.assertEqual(roles["muon_orthogonalization"]["math"], {
                            "tensor_dtype": "bfloat16", "device": "cuda",
                            "accumulation_dtype": "backend_defined",
                        })
        payload = compile_training_preview(cpu_gradient_description(master="device", device="cpu")).to_dict()
        role = payload["metadata"]["invocations"][0]["calls"][0]["precision"]["parameters"][0]["roles"]
        self.assertEqual(role["master_weight"]["storage"]["device"], "cpu")

    def test_explicit_parameter_precision_must_match_actual_storage(self):
        model = cpu_gradient_description()
        wrong = resolve_parameter_precision(ParameterSpec("weight", dtype="bfloat16", gradient_residency="cpu",
                                                         optimizer=OptimizerConfig(kind="adamw")))
        rank = model.ranks[0]
        calls = (replace(rank.invocations[0], precision=ResolvedBlockPrecision((wrong,))), *rank.invocations[1:])
        with self.assertRaisesRegex(ValueError, "precision|Precision"):
            compile_training_preview(replace(model, ranks=(replace(rank, invocations=calls),)))

    def test_adapter_recipes_are_recorded_and_change_plan_identity(self):
        model = cpu_gradient_description()
        parameter = resolve_parameter_precision(ParameterSpec("weight", dtype="float32", gradient_residency="cpu",
                                                             optimizer=OptimizerConfig(kind="adamw")))
        previews = []
        for recipe in ("adapter.fp32.v1", "adapter.other.v1"):
            declared = ResolvedBlockPrecision((parameter,), adapter=profile(recipe=recipe))
            rank = model.ranks[0]
            updated = replace(rank, invocations=tuple(replace(call, precision=declared) for call in rank.invocations))
            preview = compile_training_preview(replace(model, ranks=(updated,)))
            recorded = preview.to_dict()["metadata"]["invocations"][0]["calls"][0]["precision"]
            self.assertEqual(recorded["adapter"], declared.adapter.to_dict())
            previews.append(preview.plan_id)
        self.assertNotEqual(*previews)

    def test_distributed_adapter_wire_precision_is_part_of_common_contract(self):
        model = communicating_description(stages=1, microbatches=1)
        parameter = resolve_parameter_precision(ParameterSpec("stage0.weight", dtype="float32"))
        ranks = tuple(replace(rank, invocations=(replace(rank.invocations[0],
            precision=ResolvedBlockPrecision((parameter,), adapter=profile(communication=True))),
            rank.invocations[1])) for rank in model.ranks)
        compatible = replace(model, ranks=ranks)
        self.assertEqual(compile_training_preview(compatible).to_dict()["validation"]["joint_graphs"], "passed")
        changed = replace(ranks[1], invocations=(replace(ranks[1].invocations[0], precision=ResolvedBlockPrecision(
            (parameter,), adapter=profile(communication=True, wire_dtype="bfloat16"))), ranks[1].invocations[1]))
        with self.assertRaisesRegex(ValueError, "protocol|precision"):
            compile_training_preview(replace(compatible, ranks=(ranks[0], changed)))

    def test_norm_report_is_global_fp32_and_matches_collective_manifest(self):
        model = communicating_description(stages=1, microbatches=1)
        payload = compile_training_preview(model, config=EngineConfig(max_grad_norm=1.0)).to_dict()
        report = payload["metadata"]["gradient_statistics"]
        self.assertEqual((report["scope"], report["accumulation_dtype"], report["wire_dtype"]),
                         ("world", "float32", "float32"))
        self.assertEqual(report["norm"], "l2")
        self.assertEqual(report["algorithm"], "fp32_sum_of_squares")
        self.assertEqual(report["summary_fields"], ["sum_of_squares", "nonfinite_flag"])
        self.assertEqual(report["coefficient_application"], "optimizer_fp32_math")
        self.assertEqual(report["communication_domain"], "device")
        self.assertEqual(report["clipping_epsilon"], 1e-6)
        for rank in payload["ranks"]:
            orders = {task["communication_order"] for task in rank["tasks"]
                      if task["id"] == "step0/global_statistics"}
            stats = [call for call in rank["manifest"] if call["order"] in orders]
            self.assertEqual([(call["operation"], call["shape"], call["dtype"]) for call in stats],
                             [("all_reduce_sum", [2], "float32")])

    def test_norm_report_derives_host_aggregation_from_cpu_or_mixed_gradient_placement(self):
        cpu = cpu_gradient_description()
        device_parameter = replace(cpu.parameters[0], gradient_residency="device",
                                   placement=replace(cpu.parameters[0].placement, key="device_weight"))
        mixed = replace(cpu, parameters=(*cpu.parameters, device_parameter), parameter_order=("weight", "device_weight"),
                        ranks=(replace(cpu.ranks[0], invocations=(cpu.ranks[0].invocations[0],
                            InvocationDescription("device", ("device_weight",)))),))
        for model in (cpu, mixed):
            with self.subTest(parameters=len(model.parameters)):
                payload = compile_training_preview(model, config=EngineConfig(max_grad_norm=1.0)).to_dict()
                report = payload["metadata"]["gradient_statistics"]
                self.assertEqual(report["communication_domain"], "cpu")
                self.assertEqual(report["parameter_counting"], "owner_only")
                self.assertEqual(report["local_statistics"], "on_reduced_gradient_device")
                self.assertEqual(report["summary_fields"], ["sum_of_squares", "nonfinite_flag"])

    def test_declared_pp_output_precision_must_match_boundary_wire(self):
        model = communicating_description(stages=2, microbatches=1)
        parameter = resolve_parameter_precision(ParameterSpec("stage0.weight", dtype="float32"))
        declared = AdapterPrecisionProfile(phases={"forward": AdapterPhasePrecision(roles={
            "worker": AdapterComputePrecision("different.output.v1", outputs={"activation": "bfloat16"}),
        })})
        rank = model.ranks[0]
        changed = replace(rank, invocations=(rank.invocations[0], replace(rank.invocations[1],
            precision=ResolvedBlockPrecision((parameter,), adapter=declared))))
        with self.assertRaisesRegex(ValueError, "pipeline boundary dtype"):
            compile_training_preview(replace(model, ranks=(changed, *model.ranks[1:])))


if __name__ == "__main__":
    unittest.main()
