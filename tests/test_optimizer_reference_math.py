"""Independent checks for the numerical references supplied by optimizer algorithms."""
import importlib.util
import math
import unittest

from tierweave.training.optimizers import OptimizerConfig, adamw, muon


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class OptimizerReferenceMathTests(unittest.TestCase):
    def test_adamw_bias_correction_uses_the_parameter_update_count(self):
        import torch

        config = OptimizerConfig(kind="adamw", beta1=0.75, beta2=0.875, eps=0.125)
        for dtype in (torch.float32, torch.float64):
            for step in (1, 17):
                with self.subTest(dtype=dtype, step=step):
                    gradient = torch.tensor(-0.5, dtype=dtype)
                    state = {"first_moment": torch.tensor(0.25, dtype=dtype),
                             "second_moment": torch.tensor(0.5, dtype=dtype)}
                    direction, updated = adamw._benchmark_reference(gradient, state, config, step)
                    first, second = 0.0625, 0.46875
                    expected = (first / (1 - config.beta1 ** step)
                                / (math.sqrt(second / (1 - config.beta2 ** step)) + config.eps))
                    torch.testing.assert_close(direction, torch.tensor(expected, dtype=dtype))
                    torch.testing.assert_close(updated, {"first_moment": torch.tensor(first, dtype=dtype),
                                                         "second_moment": torch.tensor(second, dtype=dtype)})
                    self.assertEqual([gradient.item(), *(x.item() for x in state.values())], [-0.5, 0.25, 0.5])

    def test_muon_matches_the_singular_value_polynomial_per_matrix(self):
        import torch

        generator = torch.Generator().manual_seed(17)
        scale = torch.tensor([[0, 1e-240], [1, 1e240]], dtype=torch.float64)[..., None, None]
        for rows, columns in ((2, 5), (5, 2), (3, 3)):
            shape = (2, 2, rows, columns)
            grad, previous = (torch.randn(shape, generator=generator, dtype=torch.float64) for _ in range(2))
            for nesterov, steps, eps in ((True, 5, 1e-8), (False, 2, 10.0)):
                with self.subTest(shape=shape, nesterov=nesterov):
                    config = OptimizerConfig(kind="muon", momentum=0.75, nesterov=nesterov,
                                             ns_steps=steps, eps=eps, orthogonal_dtype="bfloat16")
                    inputs, state = grad * scale, {"momentum": previous * scale}
                    direction, updated = muon._benchmark_reference(inputs, state, config, 4)

                    # Positive per-matrix scales cancel in normalization. Evaluate the
                    # polynomial on singular values without forming a Gram matrix.
                    weight = config.momentum ** (2 if nesterov else 1)
                    value = previous * weight + grad * (1 - weight)
                    u, singular, vh = torch.linalg.svd(value, full_matrices=False)
                    divisor = torch.maximum(singular.norm(dim=-1), eps * value.abs().amax(dim=(-2, -1)))
                    singular = singular / divisor[..., None]
                    for _ in range(steps):
                        singular = 3.4445 * singular - 4.775 * singular ** 3 + 2.0315 * singular ** 5
                    expected = (u @ torch.diag_embed(singular) @ vh) * math.sqrt(max(1, rows / columns))
                    expected[0, 0].zero_()
                    torch.testing.assert_close(direction, expected, rtol=1e-11, atol=1e-12)
                    momentum = (previous * config.momentum + grad * (1 - config.momentum)) * scale
                    torch.testing.assert_close(updated["momentum"], momentum, rtol=1e-12, atol=0)
                    self.assertTrue(torch.equal(inputs, grad * scale))
                    self.assertTrue(torch.equal(state["momentum"], previous * scale))
