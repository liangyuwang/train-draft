"""Metadata-only coverage for sharing transfers across complete update buckets."""
from dataclasses import replace
import unittest

from tierweave.core.communication import GroupRegistry, GroupSpec, ParallelTopology
from tierweave.core.fused import SchedulingPolicy
from tierweave.training import (
    EngineConfig, InvocationDescription, OptimizerConfig, ParameterDescription, ParameterLayoutSpec,
    RankDescription, StepBehavior, TrainingDescription, compile_training_preview,
)
from tierweave.training.planning import plan_bucket_layout


GROUP = "replicas/model"
TEMPORARY = "communication_temporary_bytes"


def description(*, owners=(1, 0), rows=(2, 2), device="cpu", capacity=96, dtype="float32",
                kind="adamw", state="device"):
    ranks = tuple(range(max(2, max(owners) + 1)))
    mesh = ParallelTopology(GroupRegistry(len(ranks), (GroupSpec(GROUP, "replica", ranks),)))
    names = ("first_moment", "second_moment") if kind == "adamw" else ("momentum",)
    specs = tuple(ParameterLayoutSpec(
        f"w{i}", (n, 3), 0, GROUP, dtype=dtype, owner_rank=owner, state_names=names,
        master_weight_residency="device", optimizer_state_residency=state,
    ) for i, (owner, n) in enumerate(zip(owners, rows, strict=True)))
    plan = plan_bucket_layout(specs, mesh.groups(), rank_stages=dict.fromkeys(ranks, 0),
                              bucket_target_bytes=24)
    params = tuple(ParameterDescription(
        p, optimizer=OptimizerConfig(kind=kind, weight_decay=0.01 * i),
        master_weight_residency="device", optimizer_state_residency=state,
    ) for i, p in enumerate(plan.placements))
    calls = tuple(InvocationDescription(s.key, (s.key,)) for s in specs)
    return TrainingDescription(mesh, params, tuple(RankDescription(r, calls) for r in ranks), (),
                               layout_plan=plan, device_type=device, microbatches=2, include_field_map=True,
                               scheduling=SchedulingPolicy({TEMPORARY: capacity}))


def predecessors(tasks, task):
    """Follow explicit completion edges, independent of incidental lane order."""
    seen, pending = set(), [task]
    while pending:
        for dep in tasks[pending.pop()]["dependencies"]:
            if dep not in seen:
                seen.add(dep)
                pending.append(dep)
    return seen


class WholeOwnerTransferTests(unittest.TestCase):
    def test_opt_in_changes_wire_order_without_changing_storage_or_optimizer_settings(self):
        model = description()
        config = EngineConfig(optimizer_window=1, max_grad_norm=0.5)
        original = compile_training_preview(model, config=config).to_dict()
        self.assertNotIn("whole_owner_transfer", original["metadata"])
        for rank in original["ranks"]:
            calls = [c for c in rank["manifest"] if c["group"] == GROUP]
            self.assertEqual([(c["operation"], c["root"]) for c in calls],
                             [("reduce", 1), ("reduce", 0), ("broadcast", 1), ("broadcast", 0)])

        report = compile_training_preview(model, config=config, _whole_owner_group=GROUP).to_dict()
        self.assertNotEqual(original["plan_id"], report["plan_id"])
        meta = report["metadata"]
        for key in ("bucket_layout", "bucket_layout_signature", "parameters"):
            self.assertEqual(meta[key], original["metadata"][key])
        self.assertEqual(meta["field_map"]["arenas"], original["metadata"]["field_map"]["arenas"])
        self.assertEqual(meta["whole_owner_transfer"]["wire_offsets"], {"w0": 6, "w1": 0})
        first, second = model.layout_plan.buckets
        self.check_transfer(report, [second.id, first.id], clone_bytes=48)
        self.assertEqual(compile_training_preview(model, config=config).plan_id, original["plan_id"])

    def test_three_ranks_multiple_keys_per_bucket_and_no_nccl_clone(self):
        model = description(owners=(2, 0, 0, 1), rows=(2, 1, 1, 2), device="cuda", capacity=72)
        config = EngineConfig(optimizer_window=1, check_finite=False)
        report = compile_training_preview(model, config=config, _whole_owner_group=GROUP).to_dict()
        first, second, third = model.layout_plan.buckets
        self.assertEqual(second.keys, ("w1", "w2"))
        self.assertEqual(report["metadata"]["whole_owner_transfer"]["wire_offsets"],
                         {"w0": 12, "w1": 0, "w2": 3, "w3": 6})
        self.check_transfer(report, [second.id, third.id, first.id], clone_bytes=0)

    def check_transfer(self, report, bucket_ids, *, clone_bytes):
        ranks = list(range(len(bucket_ids)))
        total = 6 * len(ranks)
        transfer = report["metadata"]["whole_owner_transfer"]
        orders = report["metadata"]["field_map"]["update_orders"]
        self.assertEqual((transfer["group"], transfer["rank_order"], transfer["bucket_ids"],
                          transfer["elements_per_owner"]), (GROUP, ranks, bucket_ids, 6))
        for phase in ("reduce", "publish"):
            self.assertEqual({orders[f"{phase}/{bucket}"] for bucket in bucket_ids},
                             {transfer[f"{phase}_order"]})
        rs, ag = (f"step0/{phase}/whole_owner/{GROUP}" for phase in ("reduce", "publish"))
        blocks = len(report["metadata"]["parameters"])
        # The first block returns the public pipeline boundary gradient.
        final = {"pipeline.stage0.mb1.backward", *(f"step0/mb1/b{i}" for i in range(1, blocks))}
        readers = {f"step0/mb{mb}/{phase}{i}/release"
                   for mb in range(2) for phase in ("f", "b") for i in range(blocks)}
        for rank in report["ranks"]:
            reduce, gather = [c for c in rank["manifest"] if c["group"] == GROUP]
            tasks = {task["id"]: task for task in rank["tasks"]}
            for task, call, phase, operation, source, target, reduction, scratch in (
                (rs, reduce, "reduce", "reduce_scatter", total, 6, "sum", clone_bytes),
                (ag, gather, "publish", "all_gather_into_tensor", 6, total, None, 0),
            ):
                self.assertEqual((call["operation"], call["rank_order"], call["dtype"], call["reduction"]),
                                 (operation, ranks, "float32", reduction))
                self.assertEqual((call["shape"], call["output_shape"]), ([source], [target]))
                self.assertEqual((call["domain"], call["communication_queue"]), ("device", GROUP))
                self.assertEqual(call["order"], transfer[f"{phase}_order"])
                self.assertEqual(tasks[task]["communication_order"], call["order"])
                self.assertEqual(call["temporary_bytes"], scratch)
                self.assertEqual(tasks[task]["resources"][TEMPORARY], total * 4 + scratch)
                self.assertEqual(transfer[f"{phase}_temporary_bytes"], total * 4 + scratch)

            self.assertTrue(final <= set(tasks[rs]["dependencies"]))
            owner = bucket_ids[rank["rank"]]
            apply = f"step0/optimizer/{owner}/component_apply"
            self.assertEqual([t for t in tasks if t.endswith("/component_apply")], [apply])
            self.assertIn(rs, predecessors(tasks, f"step0/optimizer/{owner}/component_compute"))
            if report["metadata"]["gradient_statistics"]["enabled"]:
                self.assertIn(rs, predecessors(tasks, "step0/gradient_statistics"))
                self.assertIn("step0/accept_gradients", predecessors(tasks, apply))
            self.assertTrue(readers | {apply} <= predecessors(tasks, ag))
            for bucket in bucket_ids:
                commit = f"step0/publish/{bucket}/commit"
                self.assertIn(ag, predecessors(tasks, commit))
                self.assertIn(commit, predecessors(tasks, "step0/commit_fence"))

    def test_incompatible_layouts_and_insufficient_budget_fail_before_execution(self):
        for options, reason in ((dict(rows=(2, 1)), "equal-size"), (dict(owners=(0, 0)), "one complete"),
                                (dict(dtype="float16"), "FP32"), (dict(kind="muon"), "AdamW"),
                                (dict(state="cpu"), "device"), (dict(capacity=95), TEMPORARY)):
            with self.subTest(options=options):
                model = description(**options)
                with self.assertRaisesRegex(ValueError, reason):
                    compile_training_preview(model, _whole_owner_group=GROUP)
        with self.assertRaisesRegex(ValueError, "world"):
            compile_training_preview(description(), _whole_owner_group="world")
        with self.assertRaisesRegex(ValueError, TEMPORARY):
            compile_training_preview(replace(description(), scheduling=SchedulingPolicy({})), _whole_owner_group=GROUP)
        frozen = replace(description(), behavior=StepBehavior(update_parameters=False))
        with self.assertRaisesRegex(ValueError, "active optimizer"):
            compile_training_preview(frozen, _whole_owner_group=GROUP)

    def test_transfer_inspection_is_independent_of_the_optional_field_report(self):
        model = replace(description(), include_field_map=False)
        report = compile_training_preview(model, _whole_owner_group=GROUP).to_dict()
        self.assertNotIn("field_map", report["metadata"])
        transfer = report["metadata"]["whole_owner_transfer"]
        self.assertEqual(transfer["wire_offsets"], {"w0": 6, "w1": 0})
        self.assertEqual(transfer["implementations"]["reduce_scatter"], "torch_all_reduce_slice")
