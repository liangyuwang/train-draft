"""Inspect flat AdamW owner intervals and padded calls without importing PyTorch."""
import builtins
from dataclasses import replace
import unittest
from unittest.mock import patch

from tierweave.core import MemoryDomain, ResourceTopology
from tierweave.core.communication import GroupRegistry, GroupSpec, ParallelTopology
from tierweave.core.fused import SchedulingPolicy
from tierweave.training import (
    EngineConfig, InvocationDescription, OptimizerConfig, ParameterDescription, ParameterLayoutSpec,
    RankDescription, TrainingDescription, compile_training_preview,
)
from tierweave.training.planning import plan_bucket_layout


GROUP = "copies"
MIB = 1 << 20


def description(*shapes, size=2, capacity=160, device="cpu", master="device", moments="device",
                reduction=None, topology=None):
    ranks = tuple(range(size))
    mesh = ParallelTopology(GroupRegistry(size, (GroupSpec(GROUP, "replica", ranks),)))
    fields = dict(master_weight_residency=master, optimizer_state_residency=moments,
                  gradient_reduction_device=reduction)
    specs = tuple(ParameterLayoutSpec(f"w{i}", shape, 0, GROUP, dtype="float32", owner_rank=size - 1,
                                     state_names=("first_moment", "second_moment"), **fields)
                  for i, shape in enumerate(shapes))
    plan = plan_bucket_layout(specs, mesh.groups(), rank_stages=dict.fromkeys(ranks, 0),
                              bucket_target_bytes=24, topology=topology)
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

    def test_cpu_domain_charges_private_slices_to_the_new_owner(self):
        def model(limit):
            topology = ResourceTopology({0: 0, 1: 0}, (
                MemoryDomain("left", (0,), capacity_bytes=limit), MemoryDomain("right", (1,))))
            return description((5, 3), master="cpu", moments="cpu", topology=topology)

        # The new owner needs 96 bytes for AdamW in addition to the
        # 60-byte backing already admitted in the base layout.
        with self.assertRaisesRegex(ValueError, "left.*156 persistent bytes"):
            compile_training_preview(model(155), optimizer_partition="sliced")
        meta = compile_training_preview(model(156), optimizer_partition="sliced").to_dict()["metadata"]
        self.assertEqual(meta["bucket_layout"]["cpu_bytes_by_domain"], {"left": 60, "right": 240})
        self.assertEqual(meta["sliced_cpu_bytes_by_domain"], {"left": 156, "right": 144})
        self.assertEqual(meta["sliced_cpu_bytes_by_location"], {"0": 156, "1": 144})
        with self.assertRaisesRegex(ValueError, "device gradients"):
            compile_training_preview(description((5, 3), master="cpu", moments="cpu", reduction="cpu"),
                                     optimizer_partition="sliced")

    def test_only_valid_offloaded_fields_use_one_bidirectional_slot(self):
        for master, moments, host, scratch, chain in (
            ("device", "device", 0, 3, ("apply",)),
            ("cpu", "device", 1, 3, ("stage", "compute", "download", "commit", "load_master")),
            ("device", "cpu", 2, 5, ("stage", "load", "compute", "download", "commit")),
            ("cpu", "cpu", 1, 1, ("stage", "download", "commit", "load_master")),
        ):
            with self.subTest(master=master, moments=moments):
                model = description((2, 3), (3, 3), device="cuda", master=master, moments=moments)
                budget = 8 * host * 4
                if budget:
                    with self.assertRaisesRegex(ValueError, f"at least {budget} bytes"):
                        compile_training_preview(model, optimizer_partition="sliced", max_pinned_bytes=budget - 1)
                result = compile_training_preview(model, optimizer_partition="sliced",
                                                  max_pinned_bytes=max(1, budget)).to_dict()
                meta = result["metadata"]
                fields = meta["field_map"]
                self.assertTrue(all(t["device_publication"] for t in fields["transfers"]))
                precision = meta["invocations"][0]["calls"][0]["precision"]["parameters"][0]["roles"]
                self.assertEqual(precision["optimizer_state"]["math"]["device"],
                                 "cpu" if master == moments == "cpu" else "cuda")
                for rank, n in enumerate((8, 7)):
                    r = meta["resources"][rank]
                    self.assertEqual(r["cpu_owner_master_bytes"], 4 * n if master == "cpu" else 0)
                    self.assertEqual(r["cpu_owner_optimizer_state_bytes"], 8 * n if moments == "cpu" else 0)
                    self.assertEqual(r["temporary_device_transfer_slot_capacity_bytes"], 4 * scratch * n)
                    self.assertEqual(r["preallocated_device_transfer_slot_bytes"], 0)
                    for name in ("compiler_required_staging_bytes", "sliced_optimizer_h2d_bytes",
                                 "sliced_optimizer_d2h_bytes"):
                        self.assertEqual(r[name], 4 * host * n)
                    for arena, location in (("master", master), ("state/first_moment", moments),
                                            ("state/second_moment", moments)):
                        field = fields["arenas"][f"sliced/{rank}/{arena}"]
                        self.assertEqual(field["location"], location)
                        self.assertEqual(field["cpu_locations"], [rank] if location == "cpu" else [])
                    tasks = {task["id"]: task for task in result["ranks"][rank]["tasks"]}
                    prefix = f"step0/optimizer/sliced/{GROUP}/"
                    copies = [t["lane"] for key, t in tasks.items() if key.startswith(prefix)
                              and t["lane"] in ("d2h", "h2d")]
                    self.assertCountEqual(copies, ["d2h", "h2d"] if host else [])
                    previous = "step0/accept_gradients"
                    for op in chain:
                        self.assertIn(previous, tasks[prefix + op]["dependencies"])
                        previous = prefix + op
                    self.assertIn(previous, tasks[f"step0/publish/sliced/{GROUP}"]["dependencies"])
                    if master == "cpu":
                        self.assertIn(previous, tasks[prefix + "release"]["dependencies"])

    def test_empty_cpu_owner_participates_without_copies_or_staging(self):
        for master, moments in (("cpu", "device"), ("device", "cpu"), ("cpu", "cpu")):
            model = description((1, 1), master=master, moments=moments)
            result = compile_training_preview(model, optimizer_partition="sliced").to_dict()
            idle = result["metadata"]["resources"][1]
            self.assertEqual(idle["compiler_required_staging_bytes"], 0)
            self.assertEqual(idle["sliced_optimizer_h2d_bytes"], 0)
            self.assertEqual(idle["sliced_optimizer_d2h_bytes"], 0)
            self.assertNotIn("sliced_update", idle["transfer_slots"]["host"])
            self.assertIn(f"step0/optimizer/sliced/{GROUP}/apply",
                          [task["id"] for task in result["ranks"][1]["tasks"]])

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
