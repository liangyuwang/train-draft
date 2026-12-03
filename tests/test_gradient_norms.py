"""FP32 norm statistics merge additively; invalid statistics reject the update."""
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.training.optimizers.norms import accepted_coefficient, finite_statistics, merge_statistics, squared_norm_statistics


class AcceptedCoefficientTests(unittest.TestCase):
    def test_clipping_uses_megatron_epsilon_and_caps_factor_at_one(self):
        self.assertEqual(accepted_coefficient(0.0, maximum=2.0, squared_norm=25.0), 2.0 / (5.0 + 1e-6))
        self.assertEqual(accepted_coefficient(0.0, maximum=1.0, squared_norm=0.25), 1.0)
        # The epsilon is part of the requested clipping rule, including near zero.
        self.assertEqual(accepted_coefficient(0.0, maximum=1e-8, squared_norm=0.0), 1e-2)

    def test_zero_small_and_already_bounded_gradients_remain_unscaled(self):
        for square in (0.0, 1e-30, 0.25):
            with self.subTest(square=square):
                self.assertEqual(accepted_coefficient(0.0, maximum=1.0, squared_norm=square), 1.0)
        self.assertEqual(accepted_coefficient(0.0), 1.0)

    def test_summed_nonfinite_flags_reject_before_commit(self):
        for flag in (1.0, 2.0, float("inf"), float("nan")):
            with self.subTest(flag=flag), self.assertRaisesRegex(FloatingPointError, "Nonfinite global gradients"):
                accepted_coefficient(flag, maximum=1.0, squared_norm=25.0)

    def test_norm_overflow_rejects_even_when_gradient_flags_are_finite(self):
        for square in (float("inf"), -float("inf"), float("nan"), -1.0):
            with self.subTest(square=square), self.assertRaisesRegex(FloatingPointError, "norm statistics"):
                accepted_coefficient(0.0, maximum=1.0, squared_norm=square)

    def test_invalid_clipping_bound_cannot_return_an_invalid_factor(self):
        for maximum in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(maximum=maximum), self.assertRaises(ValueError):
                accepted_coefficient(0.0, maximum=maximum, squared_norm=25.0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed; dependencies are never downloaded")
class GradientNormTensorTests(unittest.TestCase):
    def test_merge_sums_squared_norms_and_bad_flags_without_mutating_partials(self):
        import torch

        partials = [torch.tensor([9.0, 1.0]), torch.tensor([16.0, 1.0]), torch.zeros(2)]
        originals = [partial.clone() for partial in partials]
        merged = merge_statistics(iter(partials), device="cpu", clipping=True)
        self.assertEqual((merged.dtype, tuple(merged.shape)), (torch.float32, (2,)))
        torch.testing.assert_close(merged, torch.tensor([25.0, 2.0]))
        for partial, original in zip(partials, originals):
            torch.testing.assert_close(partial, original, rtol=0, atol=0)
            self.assertNotEqual(merged.data_ptr(), partial.data_ptr())
        with self.assertRaisesRegex(FloatingPointError, "Nonfinite global gradients"):
            accepted_coefficient(merged[1].item(), maximum=1.0, squared_norm=merged[0].item())

    def test_merge_finite_only_uses_max_and_keeps_inputs_independent(self):
        import torch

        partials = [torch.tensor([0.0]), torch.tensor([1.0]), torch.tensor([1.0])]
        originals = [partial.clone() for partial in partials]
        merged = merge_statistics(partials, device="cpu", clipping=False)
        self.assertEqual((merged.dtype, tuple(merged.shape)), (torch.float32, (1,)))
        torch.testing.assert_close(merged, torch.tensor([1.0]))
        merged.zero_()
        for partial, original in zip(partials, originals):
            torch.testing.assert_close(partial, original, rtol=0, atol=0)

    def test_empty_merges_return_fresh_zero_summaries(self):
        import torch

        for clipping, size in ((False, 1), (True, 2)):
            with self.subTest(clipping=clipping):
                first = merge_statistics((), device="cpu", clipping=clipping)
                second = merge_statistics(iter(()), device="cpu", clipping=clipping)
                self.assertEqual(first.dtype, torch.float32)
                torch.testing.assert_close(first, torch.zeros(size, dtype=torch.float32))
                first.add_(1)
                torch.testing.assert_close(second, torch.zeros(size, dtype=torch.float32))

    def test_merge_rejects_mismatched_layout_dtype_and_device(self):
        import torch

        for invalid in (torch.zeros(1), torch.zeros(1, 2), torch.zeros(2, dtype=torch.bfloat16),
                        torch.zeros(2, device="meta"), object()):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Partial statistics"):
                merge_statistics((invalid,), device="cpu", clipping=True)
        with self.assertRaisesRegex(TypeError, "clipping must be a bool"):
            merge_statistics((), device="cpu", clipping=1)

    def test_finite_only_never_computes_a_norm_or_squares(self):
        import torch

        for values, expected in (([1e20, -1e20], 0.0), ([1.0, float("nan")], 1.0),
                                 ([float("inf")], 1.0), ([0.0], 0.0)):
            gradient = torch.tensor(values, dtype=torch.float32)
            with patch.object(torch.linalg, "vector_norm", side_effect=AssertionError("finite-only norm")), \
                    patch.object(torch.Tensor, "square", side_effect=AssertionError("finite-only square")):
                stats = finite_statistics((gradient,), device="cpu")
            self.assertEqual(stats.dtype, torch.float32)
            self.assertEqual(stats.item(), expected)

    def test_fp32_and_bf16_use_fp32_statistics_without_mutating_storage(self):
        import torch

        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                gradient = torch.tensor([3.0, 4.0], dtype=dtype)
                original = gradient.clone()
                stats = squared_norm_statistics((gradient,), device="cpu")
                self.assertEqual(stats.dtype, torch.float32)
                torch.testing.assert_close(stats, torch.tensor([25.0, 0.0]))
                coefficient = accepted_coefficient(stats[1].item(), maximum=2.0, squared_norm=stats[0].item())
                clipped = gradient.float() * coefficient
                self.assertAlmostEqual(torch.linalg.vector_norm(clipped).item(), 2.0, places=5)
                self.assertEqual(gradient.dtype, dtype)
                torch.testing.assert_close(gradient, original)

    def test_bf16_is_promoted_inside_norm_and_only_scalar_is_squared(self):
        import torch

        gradient = torch.tensor([1.0, 0.0625], dtype=torch.bfloat16)
        # Squaring and summing in BF16 would discard the second contribution.
        original_norm = torch.linalg.vector_norm
        calls = []

        def norm(value, **kwargs):
            calls.append((value is gradient, kwargs))
            return original_norm(value, **kwargs)

        original_square = torch.Tensor.square

        def square(value):
            self.assertEqual(value.numel(), 1)
            self.assertEqual(value.dtype, torch.float32)
            return original_square(value)

        with patch.object(torch.linalg, "vector_norm", side_effect=norm), \
                patch.object(torch.Tensor, "square", square):
            stats = squared_norm_statistics((gradient,), device="cpu")
        self.assertEqual(calls, [(True, {"ord": 2, "dtype": torch.float32})])
        self.assertAlmostEqual(stats[0].item(), 1.00390625, places=6)

    def test_finite_large_gradients_can_overflow_statistics_and_are_rejected(self):
        import torch

        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                gradient = torch.tensor([1e20, -1e20], dtype=dtype)
                stats = squared_norm_statistics((gradient,), device="cpu")
                self.assertEqual(stats[1].item(), 0.0)
                self.assertFalse(torch.isfinite(stats[0]).item())
                with self.assertRaisesRegex(FloatingPointError, "norm statistics"):
                    accepted_coefficient(stats[1].item(), maximum=1.0, squared_norm=stats[0].item())

    def test_local_partitions_and_ranks_merge_using_only_statistics(self):
        import torch

        # Separate calls model CPU/device partitions and owner ranks. Empty
        # owners still contribute zeros to the same two-element SUM protocol.
        partitions = ((torch.tensor([3.0]),), (torch.tensor([4.0], dtype=torch.bfloat16),), ())
        local = [squared_norm_statistics(gradients, device="cpu") for gradients in partitions]
        global_stats = torch.stack(local).sum(dim=0)
        torch.testing.assert_close(global_stats, torch.tensor([25.0, 0.0]))
        self.assertEqual(accepted_coefficient(global_stats[1].item(), maximum=2.0,
            squared_norm=global_stats[0].item()), 2.0 / (5.0 + 1e-6))

    def test_nan_inf_empty_and_zero_gradients(self):
        import torch

        for value in (float("nan"), float("inf"), -float("inf")):
            stats = squared_norm_statistics((torch.tensor([value, 3.0]),), device="cpu")
            self.assertEqual(stats[1].item(), 1.0)
            with self.assertRaisesRegex(FloatingPointError, "Nonfinite global gradients"):
                accepted_coefficient(stats[1].item(), maximum=1.0, squared_norm=stats[0].item())
        for gradients in ((), (torch.empty(0),), (torch.zeros(3),)):
            stats = squared_norm_statistics(gradients, device="cpu")
            torch.testing.assert_close(stats, torch.zeros(2, dtype=torch.float32))
            self.assertEqual(accepted_coefficient(stats[1].item(), maximum=1.0,
                squared_norm=stats[0].item()), 1.0)


if __name__ == "__main__":
    unittest.main()
