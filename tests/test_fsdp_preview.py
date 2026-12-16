"""Inspect per-use FP32 weight materialization and sharded updates without a runtime."""
import builtins
from dataclasses import replace
import unittest
from unittest.mock import patch

from tierweave.core import ParameterPack, PipelineLayout, TensorSpec
from tierweave.training import EngineConfig, InvocationDescription, OptimizerUnitLayout, compile_training_preview
from tests.test_sliced_muon_preview import muon
from tests.test_sliced_pipeline_preview import description as pipeline
from tests.test_sliced_preview import GROUP, description
from tests.test_whole_owner_transfer import predecessors


def preview(model, **options):
    return compile_training_preview(model, optimizer_partition="sliced", weight_partition="sharded",
                                    config=EngineConfig(**options)).to_dict()


class FSDPPreviewTests(unittest.TestCase):
    def test_only_valid_intervals_persist_and_the_master_is_the_weight(self):
        original = builtins.__import__

        def no_torch(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("Sharded preview must be allocation-free")
            return original(name, *args, **kwargs)

        with patch("builtins.__import__", no_torch):
            model = description((5, 3))
            result = preview(model)
            explicit = preview(replace(model, pipeline_layout=PipelineLayout(model.mesh)))
        self.assertEqual(result["plan_id"], explicit["plan_id"])
        meta = result["metadata"]
        self.assertEqual(meta["weight_partition"], "sharded")
        self.assertEqual(meta["sliced_cpu_bytes_by_location"], {})
        self.assertFalse(meta["fsdp"]["prefetch"])
        self.assertEqual(meta["fsdp"]["keys"]["w0"]["valid_elements_per_owner"], [8, 7])
        roles = meta["invocations"][0]["calls"][0]["precision"]["parameters"][0]["roles"]
        self.assertIsNone(roles["weight"]["backing"])
        self.assertEqual(roles["weight"]["storage"]["source"], "master_weight")
        fields = meta["field_map"]
        self.assertFalse(fields["transfers"][0]["device_publication"])
        self.assertEqual({a["kind"] for a in fields["arenas"].values()}, {"gradient", "master", "state"})
        for resource, valid in zip(meta["resources"], (8, 7), strict=True):
            self.assertEqual(resource["cpu_backing_bytes"], 0)
            self.assertEqual(resource["resident_compute_weight_bytes"], 0)
            self.assertEqual(resource["compiler_required_staging_bytes"], 0)
            self.assertEqual(resource["compute_gradient_bytes"], valid * 4)
            self.assertEqual(resource["device_owner_master_bytes"], valid * 4)
            self.assertEqual(resource["device_owner_optimizer_state_bytes"], valid * 8)
            self.assertEqual(resource["known_persistent_compute_bytes"], valid * 16)
            self.assertEqual([b["numel"] for b in resource["persistent_buffers"]], [valid] * 4)

    def test_forward_and_backward_gather_then_reduce_each_microbatch_before_one_update(self):
        for device, clone in (("cpu", 64), ("cuda", 0)):
            with self.subTest(device=device):
                model = description((5, 3), capacity=32 + clone, device=device)
                result = preview(model, max_grad_norm=.5)
                key = result["metadata"]["fsdp"]["keys"]["w0"]
                self.assertEqual(key["gather_temporary_bytes"], 32)
                self.assertEqual(key["reduce_temporary_bytes"], 32 + clone)
                for rank in result["ranks"]:
                    calls = [c for c in rank["manifest"] if c["group"] == GROUP]
                    self.assertEqual([c["operation"] for c in calls],
                                     ["all_gather_into_tensor", "all_gather_into_tensor", "reduce_scatter"] * 2)
                    tasks = {task["id"]: task for task in rank["tasks"]}
                    before_stats = predecessors(tasks, "step0/gradient_statistics")
                    self.assertFalse(any(t.startswith("step0/publish/") for t in tasks))
                    updates = [t for t in tasks if t.endswith("/apply")]
                    self.assertEqual(len(updates), 1)
                    before_update = predecessors(tasks, updates[0])
                    self.assertIn("step0/accept_gradients", before_update)
                    self.assertIn(updates[0], predecessors(tasks, "step0/optimizer/sharded/commit"))
                    self.assertIn("step0/optimizer/sharded/commit", predecessors(tasks, "step0/commit_fence"))
                    for mb in range(2):
                        prefix = f"step0/mb{mb}"
                        for role, call in zip(("f0/gather", "b0/gather", "b0/reduce"),
                                              calls[3 * mb:3 * mb + 3], strict=True):
                            name = f"{prefix}/{role}/w0"
                            task = tasks[name]
                            self.assertEqual(task["communication_order"], call["order"])
                            self.assertEqual(result["metadata"]["field_map"]["update_orders"][name], call["order"])
                            rs = role == "b0/reduce"
                            self.assertEqual((call["shape"], call["output_shape"]),
                                             ([16], [8]) if rs else ([8], [16]))
                            self.assertEqual(call["temporary_bytes"], clone if rs else 0)
                            self.assertEqual(task["resources"]["communication_temporary_bytes"],
                                             32 + (clone if rs else 0))
                        self.assertIn(f"{prefix}/f0/release", predecessors(tasks, f"{prefix}/b0/gather/w0"))
                        self.assertIn(f"{prefix}/b0/reduce/w0", before_stats)
                        self.assertIn(f"{prefix}/b0/release", before_update)
                with self.assertRaisesRegex(ValueError, "communication_temporary_bytes"):
                    preview(description((5, 3), capacity=31 + clone, device=device))

    def test_each_key_is_padded_independently_and_slots_cover_one_invocation(self):
        model = description((1, 3), (1, 3))
        self.assertEqual(model.layout_plan.buckets[0].keys, ("w0", "w1"))
        both = (InvocationDescription("both", ("w0", "w1")),)
        combined = replace(model, ranks=tuple(replace(r, invocations=both) for r in model.ranks))
        for variant, elements in ((model, 4), (combined, 8)):
            meta = preview(variant, prefetch_depth=4)["metadata"]
            fields = meta["field_map"]["parameters"]
            self.assertEqual([fields[key]["wire_offset"] for key in ("w0", "w1")], [0, 0])
            self.assertEqual([(s["rank"], s["start"], s["stop"], s["offset"])
                              for s in fields["w1"]["owner_slices"]], [(0, 0, 2, 2), (1, 2, 3, 1)])
            for resource, padding in zip(meta["resources"], (0, 8), strict=True):
                self.assertEqual(resource["wire_padding_bytes"], padding)
                slots = resource["transfer_slots"]["device"]
                for name in ("sharded_weights", "sharded_gradients"):
                    self.assertEqual(slots[name]["count"], 1)
                    self.assertEqual(slots[name]["allocation"], "lease_scoped")
                    self.assertEqual(slots[name]["element_capacity_by_dtype"], {"float32": elements})

    def test_empty_owner_still_participates_without_a_backing(self):
        result = preview(replace(description((1, 1)), include_field_map=False), check_finite=False)
        idle = result["metadata"]["resources"][1]
        self.assertEqual(idle["known_persistent_compute_bytes"], 0)
        self.assertEqual(idle["persistent_buffers"], [])
        self.assertEqual(idle["optimizer_slices"], [])
        self.assertEqual(idle["wire_padding_bytes"], 4)
        self.assertEqual(result["ranks"][0]["manifest"], result["ranks"][1]["manifest"])
        self.assertEqual(len([c for c in result["ranks"][1]["manifest"] if c["group"] == GROUP]), 6)

    def test_identical_wire_shapes_do_not_hide_a_reversed_use_order(self):
        model = description((1, 3), (1, 3))
        ranks = tuple(replace(r, invocations=(InvocationDescription("both", keys),))
                      for r, keys in zip(model.ranks, (("w0", "w1"), ("w1", "w0")), strict=True))
        with self.assertRaisesRegex(ValueError, "sharded weight uses"):
            preview(replace(model, ranks=ranks, include_field_map=False))

    def test_tied_retained_invocations_reserve_distinct_padded_leases_and_one_gradient_slot(self):
        model = description((5, 3))
        calls = tuple(InvocationDescription(f"tied{i}", ("w0",), activation_policy=policy, activation_bytes=8)
                      for i, policy in enumerate(("retain", "retain", "recompute")))
        model = replace(model, ranks=tuple(replace(r, invocations=calls) for r in model.ranks))
        result = preview(model, max_retained_bytes=152)
        self.assertEqual(result["metadata"]["fsdp"]["retained_through_backward"], ["tied0", "tied1"])
        for resource in result["metadata"]["resources"]:
            memory = resource["retained_memory"]
            self.assertEqual(memory["retained_weight_bytes"], 128)
            self.assertEqual(memory["required_retained_bytes"], 152)
            slots = resource["transfer_slots"]["device"]
            for name, n in (("sharded_weights", 16), ("sharded_retained_weights", 32), ("sharded_gradients", 16)):
                self.assertEqual(slots[name]["element_capacity_by_dtype"], {"float32": n})
                self.assertEqual(slots[name]["allocation"], "lease_scoped")
        with self.assertRaisesRegex(ValueError, "max_retained_bytes"):
            preview(model, max_retained_bytes=151)
        for rank in result["ranks"]:
            tasks = {t["id"]: t for t in rank["tasks"]}
            for i in (0, 1):
                prefix = "step0/mb0/"
                forward, backward = f"{prefix}f{i}", f"{prefix}b{i}"
                self.assertNotIn(f"{forward}/release", tasks)
                self.assertNotIn(f"{backward}/gather/w0", tasks)
                self.assertIn(f"{forward}/load", tasks[backward]["dependencies"])
                self.assertIn(f"{prefix}b{i+1}/release", tasks[backward]["dependencies"])
                self.assertIn(f"{backward}/reduce/w0", tasks[f"{backward}/release"]["dependencies"])
                self.assertIn(f"{backward}/release", predecessors(tasks, "step0/mb1/f0/gather/w0"))

    def test_muon_split_units_follow_the_final_rs_and_finish_before_shard_commit(self):
        model = muon(description((6, 4), (3,), capacity=144), adamw=("w1",))
        result = compile_training_preview(model, optimizer_partition="sliced", weight_partition="sharded",
            sliced_unit_layouts={"w0": OptimizerUnitLayout(0, 2)}, config=EngineConfig(check_finite=False)).to_dict()
        for rank in result["ranks"]:
            calls = [c["operation"] for c in rank["manifest"]]
            self.assertEqual(calls[-3:], ["all_to_all", "all_to_all", "all_reduce_sum"])
            tasks = {t["id"]: t for t in rank["tasks"]}
            gather, scatter = [t for t in tasks if t.endswith(("/gather", "/scatter"))]
            self.assertIn("step0/mb1/b0/reduce/w0", predecessors(tasks, gather))
            self.assertIn(scatter, predecessors(tasks, "step0/optimizer/sharded/commit"))

    def test_reject_pp_and_a_second_logical_stage_even_when_it_has_no_parameters(self):
        with self.assertRaisesRegex(ValueError, "single .*stage"):
            preview(pipeline(chunks=1))
        model = description((5, 3))
        tail = InvocationDescription("tail", ())
        ranks = tuple(replace(r, invocations=r.invocations + (tail,)) for r in model.ranks)
        layout = PipelineLayout(model.mesh, 2, tuple((("w0",), ("tail",)) for _ in ranks))
        boundary = (TensorSpec((2, 3), "float32"),)
        virtual = replace(model, ranks=ranks, pipeline_layout=layout, virtual_chunks=2,
                          boundaries=boundary, gradient_boundaries=boundary)
        with self.assertRaisesRegex(ValueError, "single logical stage"):
            preview(virtual)

    def test_sharding_is_opt_in_and_rejects_incompatible_policies(self):
        model = description((5, 3))
        self.assertEqual(compile_training_preview(model).plan_id,
                         compile_training_preview(model, weight_partition="replicated").plan_id)
        self.assertEqual(compile_training_preview(model, optimizer_partition="sliced").plan_id,
                         compile_training_preview(model, optimizer_partition="sliced",
                                                  weight_partition="replicated").plan_id)
        with self.assertRaisesRegex(ValueError, "optimizer_partition"):
            compile_training_preview(model, weight_partition="sharded")
        with self.assertRaisesRegex(ValueError, "weight_partition"):
            compile_training_preview(model, weight_partition="auto")
        with self.assertRaisesRegex(ValueError, "device FP32"):
            preview(description((5, 3), moments="cpu"))
        pack = ParameterPack.from_shapes("packed", (("w0", (5, 3)),), (15,))
        with self.assertRaisesRegex(ValueError, "parameter_layouts"):
            preview(replace(model, layout_plan=replace(model.layout_plan, parameter_layouts=(pack,))))
