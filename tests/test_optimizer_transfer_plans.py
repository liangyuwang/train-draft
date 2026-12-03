"""CPU optimizer transfer windows follow declared tails, not algorithm names."""
from dataclasses import replace
import unittest

from tierweave.training.state.layout import BucketLayout
from tierweave.core import ParameterRegion
from tierweave.training.optimizers import OptimizerConfig, get_optimizer
from tierweave.training.state.buffers import buffer_slot_bytes, buffer_slot_layouts


def bucket(identifier, items):
    parameters, plans, regions = {}, {}, []
    offset = 0
    for key, numel, config in items:
        shape = (2, numel // 2)
        plan = get_optimizer(config).plan(shape, config)
        parameters[key] = (numel, "bfloat16", "streamed", plan.state_names)
        plans[key] = plan
        regions.append(ParameterRegion(key, offset, numel, shape))
        offset += numel
    descriptor = BucketLayout(identifier, tuple(parameters), "replicas", 0, 0,
        "bfloat16", "streamed", offset, tuple(regions), gradient_residency="cpu")
    return parameters, plans, descriptor


def layouts(parameters, plans, buckets, *, rank=0, window=2):
    return buffer_slot_layouts(parameters, buckets, rank, 1, window,
                               optimizer_plans=plans)


class OptimizerTransferPlanTests(unittest.TestCase):
    def test_mixed_bucket_only_transfers_declared_tail_parameters(self):
        parameters, plans, descriptor = bucket("mixed", (
            ("bf16", 4, OptimizerConfig(orthogonal_dtype="bfloat16")),
            ("fp32", 6, OptimizerConfig(orthogonal_dtype="float32")),
            ("adam", 8, OptimizerConfig(kind="adamw")),
        ))
        host, device = layouts(parameters, plans, (descriptor,))
        self.assertEqual(host["optimizer_transform_in"], ({"bfloat16": 4, "float32": 6}, 2))
        self.assertEqual(host["optimizer_transform_out"], ({"float32": 10}, 2))
        self.assertEqual(device["optimizer_transform_in"], host["optimizer_transform_in"])
        self.assertEqual(device["optimizer_transform_out"], host["optimizer_transform_out"])
        self.assertEqual(buffer_slot_bytes({"in": host["optimizer_transform_in"]}), 64)

    def test_reused_windows_take_bucket_maxima_independently_per_dtype(self):
        first, first_plans, one = bucket("one", (
            ("a", 4, OptimizerConfig(orthogonal_dtype="bfloat16")),
            ("b", 6, OptimizerConfig()),
        ))
        second, second_plans, two = bucket("two", (
            ("c", 10, OptimizerConfig(orthogonal_dtype="bfloat16")),
            ("d", 2, OptimizerConfig()),
        ))
        host, _ = layouts({**first, **second}, {**first_plans, **second_plans}, (one, two))
        self.assertEqual(host["optimizer_transform_in"], ({"bfloat16": 10, "float32": 6}, 2))
        self.assertEqual(host["optimizer_transform_out"], ({"float32": 12}, 2))

    def test_momentum_and_matrix_phases_do_not_imply_a_device_tail(self):
        parameters, plans, descriptor = bucket("cpu", (("weight", 6, OptimizerConfig()),))
        # All phases can execute on CPU; absence of the split is authoritative.
        plans["weight"] = replace(plans["weight"], cpu_offload_boundary=None)
        self.assertIn("momentum", plans["weight"].state_names)
        host, device = layouts(parameters, plans, (descriptor,))
        for result in (host, device):
            self.assertNotIn("optimizer_transform_in", result)
            self.assertNotIn("optimizer_transform_out", result)

    def test_owner_requires_explicit_matching_plans(self):
        parameters, plans, descriptor = bucket("cpu", (("weight", 6, OptimizerConfig()),))
        for absent in (None, {}):
            with self.subTest(absent=absent), self.assertRaisesRegex(ValueError, "explicit plan"):
                layouts(parameters, absent, (descriptor,))
        wrong_state = {"weight": (*parameters["weight"][:3], ("unrelated",))}
        with self.assertRaisesRegex(ValueError, "state schema"):
            layouts(wrong_state, plans, (descriptor,))
        with self.assertRaisesRegex(ValueError, "unknown local"):
            layouts(parameters, {**plans, "missing": plans["weight"]}, (descriptor,))
        wrong_shape = {"weight": get_optimizer(OptimizerConfig()).plan((3, 2), OptimizerConfig())}
        with self.assertRaisesRegex(ValueError, "parameter shape"):
            layouts(parameters, wrong_shape, (descriptor,))

    def test_nonowner_needs_no_optimizer_plan_or_transform_scratch(self):
        parameters, _, descriptor = bucket("cpu", (("weight", 6, OptimizerConfig()),))
        host, device = layouts(parameters, None, (descriptor,), rank=1)
        for result in (host, device):
            self.assertNotIn("optimizer_transform_in", result)
            self.assertNotIn("optimizer_transform_out", result)


if __name__ == "__main__":
    unittest.main()
