"""Aligned transfer admission matches runtime invocation and dtype ordering."""
import importlib.util
from types import SimpleNamespace
import unittest

from tierweave.core import GroupSpec
from tierweave.core.parameter_layout import ParameterPack
from tierweave.training.state.buffers import buffer_slot_bytes, buffer_slot_layouts


def pack(name="weights", keys=("a", "b")):
    return ParameterPack.from_shapes(name, tuple((key, (2, 2)) for key in keys),
                                     (2, 2, 2), alignment_bytes=16)


class ParameterLayoutBufferTests(unittest.TestCase):
    def test_transient_padding_and_per_dtype_maxima_scale_with_prefetch_window(self):
        parameters = {"z_prefix": (1, "float32", "streamed", ()),
                      "a": (4, "float32", "streamed", ()),
                      "b": (4, "float32", "streamed", ()),
                      "other": (10, "bfloat16", "streamed", ())}
        calls = (("z_prefix", "a", "b"), ("other",))
        host, device = buffer_slot_layouts(parameters, (), 0, 3, 1, calls,
                                          parameter_layouts=(pack(),))
        self.assertEqual(host["weights"], ({"float32": 12, "bfloat16": 10}, 3))
        self.assertEqual(device["weights"], host["weights"])
        self.assertEqual(buffer_slot_bytes({"weights": host["weights"]}), (12 * 4 + 10 * 2) * 3)
        repeated = buffer_slot_layouts(parameters, (), 0, 3, 1, calls * 5, parameter_layouts=(pack(),))
        self.assertEqual((host, device), repeated)

    def test_retained_key_order_and_deduplication_match_single_cache_slot(self):
        parameters = {"a": (4, "float32", "streamed", ()),
                      "b": (4, "float32", "streamed", ()),
                      "z_prefix": (1, "float32", "streamed", ())}
        padded = buffer_slot_layouts(parameters, (), 0, 4, 1,
                                     retained_keys=("z_prefix", "a", "b", "z_prefix"),
                                     parameter_layouts=(pack(),))
        aligned = buffer_slot_layouts(parameters, (), 0, 4, 1,
                                      retained_keys=("a", "b", "z_prefix"),
                                      parameter_layouts=(pack(),))
        self.assertEqual(padded[0]["retained_weights"], ({"float32": 12}, 1))
        self.assertEqual(aligned[0]["retained_weights"], ({"float32": 9}, 1))
        self.assertEqual(padded[0]["weights"], ({}, 4))
        self.assertEqual(padded[1]["retained_weights"], padded[0]["retained_weights"])

    def test_cpu_gradient_receives_align_compute_and_fp32_packs_independently(self):
        parameters = {"prefix_bf16": (1, "bfloat16", "streamed", ()),
                      "a": (4, "bfloat16", "streamed", ()),
                      "b": (4, "bfloat16", "streamed", ()),
                      "prefix_fp16": (3, "float16", "streamed", ()),
                      "c": (4, "float16", "streamed", ()),
                      "d": (4, "float16", "streamed", ()),
                      "extra_fp32": (1, "float32", "resident", ())}
        layouts = (pack(), pack("other_weights", ("c", "d")))
        host, device = buffer_slot_layouts(
            parameters, (), 0, 2, 1, (tuple(parameters),), grad_transfer_window=3,
            gradient_residencies={key: "cpu" for key in parameters}, parameter_layouts=layouts,
        )
        self.assertEqual(host["weights"], ({"bfloat16": 16, "float16": 16}, 2))
        self.assertEqual(host["gradients"], ({"bfloat16": 16, "float16": 16, "float32": 25}, 3))
        self.assertNotIn("gradients", device)
        self.assertEqual(buffer_slot_bytes({"gradients": host["gradients"]}), (16 * 2 + 16 * 2 + 25 * 4) * 3)

    def test_default_and_partial_layouts_keep_original_payload_sizes(self):
        parameters = {"z_prefix": (1, "float32", "streamed", ()),
                      "a": (4, "float32", "streamed", ()),
                      "b": (4, "float32", "streamed", ())}
        ordinary = buffer_slot_layouts(parameters, (), 0, 2, 1)
        explicit = buffer_slot_layouts(parameters, (), 0, 2, 1, parameter_layouts=())
        self.assertEqual(ordinary, explicit)
        self.assertEqual(ordinary[0]["weights"], ({"float32": 9}, 2))
        partial = buffer_slot_layouts(parameters, (), 0, 2, 1, (("z_prefix", "b"),),
                                     parameter_layouts=(pack(),))
        self.assertEqual(partial[0]["weights"], ({"float32": 5}, 2))


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch installation")
class ParameterLayoutBufferAdmissionTests(unittest.TestCase):
    def make_store(self, max_pinned_bytes):
        import torch
        from tierweave.runtime import Residency
        from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore
        from tierweave.training.planning.buckets import plan_bucket_layout
        from tierweave.training.state.layout import ParameterLayoutSpec

        values = {"a": torch.arange(4, dtype=torch.float32).reshape(2, 2),
                  "b": torch.arange(4, dtype=torch.float32).reshape(2, 2) + 4,
                  "z_prefix": torch.ones(1)}
        optimizer = OptimizerConfig(kind="adamw")
        descriptions = tuple(ParameterLayoutSpec(
            key, tuple(value.shape), 0, "world", dtype="float32", residency="streamed",
            state_names=("first_moment", "second_moment"),
        ) for key, value in values.items())
        plan = plan_bucket_layout(descriptions, (GroupSpec("world", "dp", (0,)),),
                                  rank_stages={0: 0}, bucket_target_bytes=64,
                                  parameter_layouts=(pack(),))
        specs = {key: ParameterSpec(key, dtype="float32", residency=Residency.STREAMED,
                                    optimizer=optimizer) for key in values}
        return ParameterStore.from_plan(plan, specs, values, device="cpu", max_pinned_bytes=max_pinned_bytes)

    def test_registration_order_padding_is_budgeted_before_runtime_allocation(self):
        from tierweave.runtime.parameter_layout import packed_view

        keys = ("z_prefix", "a", "b")
        store = self.make_store(1 << 16)
        required = store.required_staging_bytes(2, 1, invocation_keys=(keys,))
        try:
            host, device = store._slot_layouts(2, 1, (keys,))
            self.assertEqual(host["weights"], ({"float32": 12}, 2))
            self.assertEqual(device["weights"], host["weights"])
            store.configure_slots(2, 1, invocation_keys=(keys,))
            staging = store.stage_weights(keys, 0)
            lease = None
            try:
                self.assertEqual(staging.host.nbytes, 48)
                lease = store.load_weights(staging, SimpleNamespace(retain=lambda *values: None))
                self.assertEqual(lease.buffers.nbytes, 48)
                self.assertEqual(packed_view(lease.tensors, pack()).data_ptr() % 16, 0)
                self.assertEqual(set(lease.tensors), set(keys))
            finally:
                if lease is not None:
                    store.release_weights(lease)
                staging.release()
        finally:
            store.close()
        limited = self.make_store(required - 1)
        try:
            with self.assertRaisesRegex(ValueError, "Pinned staging budget"):
                limited.configure_slots(2, 1, invocation_keys=(keys,))
            self.assertEqual(limited.pool.reserved_bytes, 0)
        finally:
            limited.close()


if __name__ == "__main__":
    unittest.main()
