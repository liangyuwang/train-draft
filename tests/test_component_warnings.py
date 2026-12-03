"""Configuration-time BF16 warnings, including direct store construction."""
import importlib.util
import unittest
import warnings

from tierweave.core import GroupSpec
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.planning.buckets import plan_bucket_layout
from tierweave.training import ParameterSpec, ParameterStore


class GradientWarningTests(unittest.TestCase):
    def test_warning_names_parameters_and_occurs_once_per_store(self):
        store = object.__new__(ParameterStore)
        store._bf16_gradient_warning_emitted = False
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            store._warn_bf16_gradients(())
            store._warn_bf16_gradients(("block.b", "block.a", "block.a"))
            store._warn_bf16_gradients(("block.c",))
        self.assertEqual(len(emitted), 1)
        self.assertIs(emitted[0].category, RuntimeWarning)
        self.assertIn("block.a, block.b", str(emitted[0].message))
        self.assertIn("each FP32 addition rounds back to BF16", str(emitted[0].message))
        self.assertIn("not guaranteed FP32 arithmetic", str(emitted[0].message))


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch; no installation attempted")
class StoreGradientWarningTests(unittest.TestCase):
    def test_direct_registration_warns_once_and_not_at_step_boundaries(self):
        import torch

        store = ParameterStore("cpu")
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            store.register(ParameterSpec("a", grad_storage_dtype="bfloat16"), torch.ones(2, 2))
            store.register(ParameterSpec("b", grad_storage_dtype="bfloat16"), torch.ones(2, 2))
            store.begin_step(0)
            store.accumulate("a", torch.ones(2, 2))
            store.begin_step(0)
        self.assertEqual(len(emitted), 1)
        self.assertIn("for a:", str(emitted[0].message))
        store.close()

    def test_planned_construction_warns_with_all_local_bf16_keys(self):
        import torch

        parameters = tuple(ParameterLayoutSpec(key, (2, 2), 0, "replicas", grad_storage_dtype="bfloat16")
                           for key in ("a", "b"))
        plan = plan_bucket_layout(parameters, (GroupSpec("replicas", "dense_dp", (0,)),),
                                  rank_stages={0: 0}, bucket_target_bytes=16)
        specs = {key: ParameterSpec(key, grad_storage_dtype="bfloat16") for key in ("a", "b")}
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            store = ParameterStore.from_plan(plan, specs, {key: torch.ones(2, 2) for key in specs}, device="cpu")
            store.begin_step(0)
        self.assertEqual(len(emitted), 1)
        self.assertIn("for a, b:", str(emitted[0].message))
        store.close()


if __name__ == "__main__":
    unittest.main()
