"""Physical parameter families preserve logical optimizer and bucket units."""
from dataclasses import replace
import json
import unittest

from tierweave.core.communication import GroupSpec
from tierweave.core.parameter_layout import ParameterPack
from tierweave.training.planning.buckets import plan_bucket_layout
from tierweave.training.state.layout import ParameterLayoutSpec


def parameter(key, **kwargs):
    return ParameterLayoutSpec(key, (2, 3), 0, "replicas", **kwargs)


def pack(name, keys, *, alignment_bytes=1):
    return ParameterPack.from_shapes(name, [(key, (2, 3)) for key in keys],
                                     (len(keys), 2, 3), permutation=(1, 2, 0),
                                     alignment_bytes=alignment_bytes)


def plan(parameters, layouts=(), *, target=48):
    return plan_bucket_layout(parameters, (GroupSpec("replicas", "dp", (0, 1)),),
                              rank_stages={0: 0, 1: 0}, bucket_target_bytes=target,
                              parameter_layouts=layouts)


class ParameterLayoutPlanningTests(unittest.TestCase):
    def assert_contiguous(self, result, layout):
        for kind in ("backing", "gradient", "resident"):
            if kind == "resident" and result.bucket_for_parameter(layout.keys[0]).residency != "resident":
                continue
            first_buffer, first = result.region(layout.keys[0], kind)
            for member in layout.members:
                buffer, region = result.region(member.key, kind)
                self.assertEqual(buffer.id, first_buffer.id)
                self.assertEqual(region.offset_elements, first.offset_elements + member.offset_elements)
                self.assertEqual(region.shape, (2, 3))

    def test_twelve_experts_keep_numeric_family_order_across_bucket_splits(self):
        gate_up = tuple(f"experts.{index}.{projection}.weight"
                        for index in range(12) for projection in ("gate", "up"))
        down = tuple(f"experts.{index}.down.weight" for index in range(12))
        layouts = (pack("gate_up", gate_up), pack("down", down))
        parameters = [parameter(key) for key in reversed((*gate_up, *down))]
        result = plan(parameters, layouts, target=24)
        for layout in layouts:
            self.assert_contiguous(result, layout)
            first = result.parameter_order.index(layout.keys[0])
            self.assertEqual(result.parameter_order[first:first + len(layout.keys)], layout.keys)
        self.assertEqual(len(result.buckets), 36)
        self.assertTrue(all(bucket.regions[0].shape == (2, 3) for bucket in result.buckets))
        self.assertEqual({bucket.owner_rank for bucket in result.buckets}, {0, 1})

    def test_explicit_owner_conflicts_split_buckets_without_splitting_matrices(self):
        keys = ("z_gate", "a_up", "y_gate", "b_up")
        layout = pack("gate_up", keys)
        parameters = [parameter(key, owner_rank=index % 2) for index, key in enumerate(keys)]
        result = plan(parameters, (layout,), target=1000)
        self.assertEqual(tuple(bucket.keys for bucket in result.buckets), tuple((key,) for key in keys))
        self.assertEqual(tuple(bucket.owner_rank for bucket in result.buckets), (0, 1, 0, 1))
        self.assert_contiguous(result, layout)
        for key in keys:
            self.assertEqual(result.region(key, "master")[1].shape, (2, 3))
            self.assertEqual(result.region(key, "state", "momentum")[1].shape, (2, 3))

    def test_layout_mode_separates_readiness_boundaries(self):
        keys = ("x_gate", "a_up", "z_gate")
        layout = pack("gate_up", keys)
        parameters = [parameter("before", ready_order=0),
                      *(parameter(key, ready_order=1) for key in keys),
                      parameter("after", ready_order=2)]
        result = plan(parameters, (layout,), target=48)
        self.assert_contiguous(result, layout)
        orders = {item.key: item.ready_order for item in parameters}
        self.assertTrue(all(len({orders[key] for key in bucket.keys}) == 1 for bucket in result.buckets))
        self.assertEqual(result.parameter_order, ("before", *keys, "after"))

    def test_declared_layout_changes_signature_but_not_memory_or_logical_units(self):
        keys = ("gate1", "up1", "gate0", "up0")
        parameters = [parameter(key, owner_rank=index % 2) for index, key in enumerate(keys)]
        layout = pack("gate_up", keys)
        original = plan(parameters, target=24)
        result = plan(parameters, (layout,), target=24)
        self.assertEqual(result.state_bytes_by_rank, original.state_bytes_by_rank)
        self.assertEqual(result.device_bytes_by_rank, original.device_bytes_by_rank)
        self.assertEqual(sum(buffer.nbytes * len(buffer.ranks) for buffer in result.buffers),
                         sum(buffer.nbytes * len(buffer.ranks) for buffer in original.buffers))
        self.assertEqual({item.key: item.shape for item in result.parameters},
                         {item.key: item.shape for item in original.parameters})
        self.assertNotEqual(result.signature, original.signature)
        self.assertEqual(result.to_dict()["schema_version"], 8)
        self.assertEqual(result.to_dict()["parameter_layouts"], [layout.to_dict()])
        self.assertEqual(json.loads(json.dumps(result.to_dict())), result.to_dict())
        self.assertEqual(result.signature, plan(list(reversed(parameters)), (layout,), target=24).signature)
        self.assertEqual(original.to_dict(), plan(parameters, (), target=24).to_dict())
        self.assertNotIn("parameter_layouts", original.to_dict())
        self.assertEqual(original.to_dict()["schema_version"], 5)

    def test_rejects_mixed_placement_and_readiness_before_allocating(self):
        layout = pack("gate_up", ("gate", "up"))
        variations = ({"dtype": "float32"}, {"residency": "streamed"},
                      {"gradient_residency": "cpu"}, {"master_weight_residency": "device"},
                      {"optimizer_state_residency": "device"}, {"grad_storage_dtype": "bfloat16"},
                      {"ready_order": 1})
        for options in variations:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "placement domain|ready_order"):
                # Explicit host metadata is supplied by the direct planner call
                # so CPU-gradient topology admission does not mask this check.
                plan_bucket_layout((parameter("gate"), parameter("up", **options)),
                                   (GroupSpec("replicas", "dp", (0, 1)),),
                                   rank_stages={0: 0, 1: 0}, bucket_target_bytes=48,
                                   rank_hosts={0: 0, 1: 0}, parameter_layouts=(layout,))

    def test_rejects_unknown_wrong_shape_overlapping_and_duplicate_declarations(self):
        parameters = (parameter("gate"), parameter("up"), parameter("down"))
        cases = (
            ((pack("missing", ("unknown",)),), "unknown key"),
            ((ParameterPack.from_shapes("wrong", (("gate", (3, 2)),), (3, 2)),), "shape"),
            ((pack("one", ("gate", "up")), pack("two", ("up", "down"))), "overlap"),
            ((pack("same", ("gate",)), pack("same", ("up",))), "names must be unique"),
            ((pack("same", ("gate",)), pack("same", ("gate",))), "names must be unique"),
        )
        for layouts, message in cases:
            with self.subTest(layouts=layouts), self.assertRaisesRegex(ValueError, message):
                plan(parameters, layouts)
        with self.assertRaisesRegex(TypeError, "ParameterPack"):
            plan(parameters, (object(),))

    def test_constructed_plan_must_realize_declared_order_and_alignment(self):
        parameters = (parameter("a"), parameter("z"))
        original = plan(parameters, target=24)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            replace(original, parameter_layouts=(pack("reversed", ("z", "a")),))
        with self.assertRaisesRegex(ValueError, "misaligned"):
            replace(original, parameter_layouts=(pack("offset", ("z",), alignment_bytes=16),))
        aligned = pack("aligned", ("a", "z"), alignment_bytes=16)
        result = plan(parameters, (aligned,), target=24)
        self.assert_contiguous(result, aligned)
        self.assertEqual(result.parameter_layouts, (aligned,))

    def test_streamed_pack_has_no_extra_resident_buffer(self):
        layout = pack("gate_up", ("z_gate", "a_up"))
        result = plan([parameter(key, residency="streamed") for key in layout.keys], (layout,))
        self.assert_contiguous(result, layout)
        self.assertFalse(any(buffer.kind == "resident" for buffer in result.buffers))


if __name__ == "__main__":
    unittest.main()
