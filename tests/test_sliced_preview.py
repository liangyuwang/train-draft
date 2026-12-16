"""Inspect flat AdamW owner intervals and padded calls without importing PyTorch."""
import builtins
from dataclasses import replace
import unittest
from unittest.mock import patch

from tierweave.core.communication import GroupRegistry, GroupSpec, ParallelTopology
from tierweave.core.fused import SchedulingPolicy
from tierweave.training import (
    EngineConfig, InvocationDescription, OptimizerConfig, ParameterDescription, ParameterLayoutSpec,
    RankDescription, TrainingDescription, compile_training_preview,
)
from tierweave.training.planning import plan_bucket_layout


GROUP = "copies"
MIB = 1 << 20


def description(*shapes, size=2, capacity=160, device="cpu"):
    ranks = tuple(range(size))
    mesh = ParallelTopology(GroupRegistry(size, (GroupSpec(GROUP, "replica", ranks),)))
    fields = dict(master_weight_residency="device", optimizer_state_residency="device")
    specs = tuple(ParameterLayoutSpec(f"w{i}", shape, 0, GROUP, dtype="float32", owner_rank=size - 1,
                                     state_names=("first_moment", "second_moment"), **fields)
                  for i, shape in enumerate(shapes))
    plan = plan_bucket_layout(specs, mesh.groups(), rank_stages=dict.fromkeys(ranks, 0), bucket_target_bytes=24)
    params = tuple(ParameterDescription(p, optimizer=OptimizerConfig(kind="adamw", lr=.01 * (i + 1)), **fields)
                   for i, p in enumerate(plan.placements))
    calls = tuple(InvocationDescription(s.key, (s.key,)) for s in specs)
    return TrainingDescription(mesh, params, tuple(RankDescription(r, calls) for r in ranks), (),
                               layout_plan=plan, device_type=device, microbatches=2, include_field_map=True,
                               scheduling=SchedulingPolicy({"communication_temporary_bytes": capacity}))


class SlicedPreviewTests(unittest.TestCase):
    def test_partition_is_explicit_and_unknown_choices_do_not_fall_back(self):
        model = description((5, 3))
        self.assertEqual(compile_training_preview(model).plan_id,
                         compile_training_preview(model, optimizer_partition="bucket").plan_id)
        for invalid in ("", None, True, "slice", "auto"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "optimizer_partition"):
                compile_training_preview(model, optimizer_partition=invalid)

    def test_slicing_respects_limits_on_new_owners(self):
        model = description((5, 3))
        limits = {0: 95, 1: 180}
        base = model.layout_plan
        layout = plan_bucket_layout(base.parameters, base.groups, rank_stages={0: 0, 1: 0},
                                    state_memory_limits=limits)
        limits[0] = 96
        with self.assertRaisesRegex(ValueError, "96 bytes on rank 0"):
            compile_training_preview(replace(model, layout_plan=layout), optimizer_partition="sliced")

    def test_embedding_keeps_full_gradients_and_counts_only_local_optimizer_fields(self):
        original_import = builtins.__import__

        def no_torch(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("The large embedding preview must be allocation-free")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", no_torch):
            model = description((65536, 4096), size=8, device="cuda", capacity=1152 * MIB)
            base = compile_training_preview(model).to_dict()["metadata"]
            meta = compile_training_preview(model, optimizer_partition="sliced").to_dict()["metadata"]
        self.assertNotIn("sliced_transfer", base)
        self.assertEqual(base["resources"][-1]["device_owner_master_bytes"], 1024 * MIB)
        transfer = meta["sliced_transfer"]
        self.assertEqual(transfer["valid_elements_per_owner"], [33554432] * 8)
        self.assertEqual(transfer["padding_elements"], 0)
        self.assertEqual(transfer["reduce_temporary_bytes"], 1152 * MIB)
        self.assertEqual(transfer["publish_temporary_bytes"], 1152 * MIB)
        for rank in meta["resources"]:
            self.assertEqual(rank["device_owner_master_bytes"], 128 * MIB)
            self.assertEqual(rank["device_owner_optimizer_state_bytes"], 256 * MIB)
            self.assertEqual(rank["compute_gradient_bytes"], 1024 * MIB)
            self.assertEqual(rank["known_persistent_compute_bytes"], (2 * 1024 + 384) * MIB)
            self.assertEqual(rank["temporary_device_transfer_slot_capacity_bytes"], 384 * MIB)
            self.assertEqual(rank["compiler_required_staging_bytes"], 0)
            self.assertEqual(rank["wire_padding_bytes"], 0)

    def test_cross_key_intervals_match_physical_arenas_and_global_pieces(self):
        model = description((2, 3), (3, 3))
        report = compile_training_preview(model, config=EngineConfig(optimizer_window=1),
                                          optimizer_partition="sliced").to_dict()
        meta = report["metadata"]
        transfer = meta["sliced_transfer"]
        self.assertEqual(transfer["wire_offsets"], {"w0": 0, "w1": 6})
        self.assertEqual(transfer["valid_elements_per_owner"], [8, 7])
        self.assertEqual((transfer["reduce_temporary_bytes"], transfer["publish_temporary_bytes"]), (160, 96))
        self.assertEqual([r["wire_padding_bytes"] for r in meta["resources"]], [0, 4])
        fields = meta["field_map"]
        parts = fields["parameters"]["w1"]["owner_slices"]
        self.assertEqual([(p["rank"], p["start"], p["stop"], p["offset"]) for p in parts],
                         [(0, 0, 2, 6), (1, 2, 9, 0)])
        self.assertEqual(parts[0]["pieces"][0]["extent"], [1, 2])
        self.assertEqual(parts[1]["pieces"][0]["global_offset"], [0, 2])
        for rank, count in enumerate((8, 7)):
            arenas = [a for a in fields["arenas"].values()
                      if a["kind"] in ("master", "state") and rank in a["ranks"]]
            self.assertEqual([a["capacity"] for a in arenas], [count] * 3)
        for bucket in model.layout_plan.buckets:
            for phase in ("reduce", "publish"):
                self.assertEqual(fields["update_orders"][f"{phase}/{bucket.id}"], transfer[f"{phase}_order"])
        with self.assertRaisesRegex(ValueError, "communication_temporary_bytes"):
            compile_training_preview(description((5, 3), capacity=159), optimizer_partition="sliced")
        with self.assertRaisesRegex(ValueError, "only one"):
            compile_training_preview(model, _whole_owner_group=GROUP, optimizer_partition="sliced")

    def test_empty_rank_keeps_full_weight_and_participates_without_optimizer_storage(self):
        model = replace(description((1, 1)), include_field_map=False)
        report = compile_training_preview(model, optimizer_partition="sliced").to_dict()
        meta = report["metadata"]
        self.assertNotIn("field_map", meta)
        self.assertEqual(meta["sliced_transfer"]["valid_elements_per_owner"], [1, 0])
        idle = meta["resources"][1]
        self.assertEqual(idle["known_persistent_compute_bytes"], 8)
        self.assertEqual(idle["optimizer_slices"], [])
        self.assertEqual(idle["wire_padding_bytes"], 4)
        self.assertEqual(idle["temporary_device_transfer_slot_capacity_bytes"], 0)
        for rank in report["ranks"]:
            calls = [c for c in rank["manifest"] if c["group"] == GROUP]
            self.assertEqual([(c["operation"], c["shape"], c["output_shape"]) for c in calls],
                             [("reduce_scatter", [2], [1]), ("all_gather_into_tensor", [1], [2])])
