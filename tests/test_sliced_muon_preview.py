"""Inspect DP momentum ownership and complete Muon units without a tensor runtime."""
import builtins
from dataclasses import replace
import unittest
from unittest.mock import patch

from tierweave.core import ParameterShard
from tierweave.training import (
    EngineConfig, LogicalParameter, OptimizerChoice, OptimizerConfig, OptimizerUnitLayout,
    compile_training_preview, resolve_optimizer_policy,
)
from tierweave.training.planning import plan_bucket_layout
from tests.test_sliced_pipeline_preview import description as pipeline
from tests.test_sliced_preview import description


def muon(model, *, group_bytes=256, adamw=()):
    base = model.layout_plan
    specs = tuple(p if p.key in adamw else replace(p, state_names=("momentum",)) for p in base.parameters)
    stages = base.rank_stages or {r.rank: model.mesh.stage_of(r.rank) for r in model.ranks}
    layout = plan_bucket_layout(specs, base.groups, rank_stages=stages, optimizer_group_bytes=group_bytes)
    parameters = tuple(p if p.placement.key in adamw else replace(p, optimizer=OptimizerConfig(kind="muon"))
                       for p in model.parameters)
    return replace(model, parameters=parameters, parameter_order=layout.parameter_order, layout_plan=layout)


def preview(model, layouts=None, window=1):
    return compile_training_preview(model, optimizer_partition="sliced", sliced_unit_layouts=layouts,
                                    config=EngineConfig(optimizer_window=window)).to_dict()


def exchanges(rank):
    return [call for call in rank["manifest"] if call["operation"] == "all_to_all"]


class SlicedMuonTests(unittest.TestCase):
    def test_only_the_middle_row_head_crosses_the_owner_cut(self):
        model = muon(description((6, 4), capacity=240))
        result = preview(model, {"w0": OptimizerUnitLayout(0, 2)})
        plan = result["metadata"]["sliced_optimizer_plan"]
        units = sorted(plan["tasks"], key=lambda task: task["index"])
        self.assertEqual([(t["local"], t["shape"]) for t in units],
                         [(True, [2, 4]), (False, [2, 4]), (True, [2, 4])])
        self.assertEqual([p["owner_offset"] for p in units[1]["pieces"]], [8, 0])
        self.assertEqual(plan["send_bytes_by_rank"], {"0": 16, "1": 16})
        self.assertEqual(sorted(plan["work_by_rank"].values()), [16, 32])
        self.assertEqual(sorted(plan["transient_bytes_by_rank"].values()), [64, 112])
        for rank in result["ranks"]:
            gather, scatter = exchanges(rank)
            self.assertEqual(sum(gather["input_splits"]), 4)
            self.assertEqual(gather["input_splits"], scatter["output_splits"])
            self.assertEqual(gather["output_splits"], scatter["input_splits"])
        aligned = preview(model, {"w0": OptimizerUnitLayout(0, 3)})
        self.assertTrue(all(not exchanges(rank) for rank in aligned["ranks"]))
        self.assertNotEqual(aligned["metadata"]["sliced_optimizer_plan"]["signature"], plan["signature"])

    def test_column_head_offsets_cover_each_strided_input_exactly_once(self):
        model = muon(description((5, 6), capacity=300), group_bytes=40)
        for window in (1, 2):
            result = preview(model, {"w0": OptimizerUnitLayout(1, 2)}, window=window)
            plan = result["metadata"]["sliced_optimizer_plan"]
            self.assertEqual([g["input_bytes"] for g in plan["microgroups"]], [40] * 3)
            for task in plan["tasks"]:
                self.assertEqual(task["shape"], [5, 2])
                seen = []
                for p in task["pieces"]:
                    for row in range(p["extent"][0]):
                        for col in range(p["extent"][1]):
                            actual = p["rank"] * 15 + p["owner_offset"] + row * p["stride"] + col
                            i, j = p["offset"]
                            self.assertEqual(actual, 6 * (i + row) + 2 * task["index"] + j + col)
                            seen.append((i + row, j + col))
                self.assertCountEqual(seen, [(i, j) for i in range(5) for j in range(2)])
            for rank, r in enumerate(result["metadata"]["resources"]):
                slot = r["transfer_slots"]["device"]["sliced_optimizer_units"]
                self.assertEqual(slot["count"], window)
                self.assertEqual(slot["element_capacity_by_dtype"]["float32"] * 4,
                                 plan["transient_bytes_by_rank"][str(rank)])
                self.assertEqual(len(exchanges(result["ranks"][rank])), 6)
            first_rank = exchanges(result["ranks"][0])
            # The first gather sends six elements. Its reverse sends ten
            # from the compute host. Window two starts the next gather first.
            self.assertEqual(sum(first_rank[1]["input_splits"]), 10 if window == 1 else 5)

    def test_adamw_and_whole_muon_share_transfers_but_have_distinct_fields(self):
        model = muon(description((2, 4), (6, 4), capacity=320), adamw=("w0",))
        result = preview(model)
        meta = result["metadata"]
        plan = meta["sliced_optimizer_plan"]
        self.assertEqual([(t["key"], t["shape"]) for t in plan["tasks"]], [("w1", [6, 4])])
        self.assertEqual(sum(plan["work_by_rank"].values()), 24 * 4)
        self.assertEqual(sum(r["device_owner_optimizer_state_bytes"] for r in meta["resources"]), 4 * (16 + 24))
        fields = meta["field_map"]
        for key, expected in (("w0", {"first_moment", "second_moment"}), ("w1", {"momentum"})):
            arenas = [fields["arenas"][f["arena"]] for f in fields["parameters"][key]["fields"]]
            self.assertEqual({a["state_name"] for a in arenas if a["kind"] == "state"}, expected)
        for rank in result["ranks"]:
            ops = [c["operation"] for c in rank["manifest"]]
            self.assertEqual(ops.count("reduce_scatter"), 1)
            self.assertEqual(ops.count("all_gather_into_tensor"), 1)
            self.assertEqual(ops.count("all_to_all"), 2)

    def test_idle_owners_keep_explicit_zero_splits(self):
        result = preview(muon(description((1, 2), size=4)))
        for rank in (2, 3):
            self.assertEqual(result["metadata"]["resources"][rank]["device_owner_optimizer_state_bytes"], 0)
            gather, scatter = exchanges(result["ranks"][rank])
            for call in (gather, scatter):
                self.assertEqual(call["input_splits"], [0] * 4)
                self.assertEqual(call["output_splits"], [0] * 4)

    def test_policy_units_and_matrix_input_budget_are_checked_before_execution(self):
        model = muon(description((6, 4), capacity=240), group_bytes=32)
        heads = OptimizerUnitLayout(0, 2)
        with self.assertRaisesRegex(ValueError, "96 input bytes"):
            preview(model)
        policy = resolve_optimizer_policy([LogicalParameter("w0", (6, 4))],
                                          {"w0": OptimizerChoice(model.parameters[0].optimizer, heads)})
        model = replace(model, optimizer_policy=policy)
        preview(model, {"w0": heads})
        with self.assertRaisesRegex(ValueError, "policy"):
            preview(model, {"w0": OptimizerUnitLayout(1, 1)})
        with self.assertRaises(ValueError):
            preview(model, {"w0": OptimizerUnitLayout(0, 4)})
        with self.assertRaises(ValueError):
            preview(description((4, 4)), {"w0": heads})
        with self.assertRaises(ValueError):
            preview(muon(description((4, 4), master="cpu")))

    def test_tp_fragments_cannot_silently_become_whole_muon_units(self):
        model = muon(description((2, 4), (2, 4)))
        params = tuple(replace(p, logical_shard=ParameterShard("projection", (4, 4), 0, ((2 * i, 2 * i + 2),)))
                       for i, p in enumerate(model.parameters))
        with self.assertRaisesRegex(ValueError, "needs an optimizer task"):
            preview(replace(model, parameters=params, include_field_map=False))

    def test_virtual_pipeline_shares_one_global_plan_without_importing_torch(self):
        original = builtins.__import__

        def no_torch(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("The planner cannot use tensor operations")
            return original(name, *args, **kwargs)

        with patch("builtins.__import__", no_torch):
            result = preview(muon(pipeline()), window=2)
        self.assertEqual(result["validation"]["joint_graphs"], "passed")
        plan = result["metadata"]["sliced_optimizer_plan"]
        self.assertEqual({t["key"] for t in plan["tasks"]}, {"w0", "w1", "w2", "w3"})
        for rank in result["ranks"]:
            calls = exchanges(rank)
            self.assertEqual(len(calls), 4)
            self.assertEqual({c["group"] for c in calls}, {"odd" if rank["rank"] % 2 else "even"})
