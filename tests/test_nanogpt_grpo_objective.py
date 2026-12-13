"""Numerical checks for the equal-length, outcome-reward nanoGPT example."""
from dataclasses import replace
import importlib.util
import math
import unittest

from examples.nanogpt.grpo.objective import GRPOTarget, action_logprobs, group_advantages, grpo_loss_sum


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class GRPOObjectiveTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch

    def test_population_advantages_and_tied_rewards(self):
        torch = self.torch
        rewards = torch.tensor([[1., 1., 4.], [9., 9., 9.], [8., 11., 11.]], requires_grad=True)
        advantages = group_advantages(rewards)
        s = math.sqrt(2)
        torch.testing.assert_close(advantages, torch.tensor([[-1/s, -1/s, s], [0., 0., 0.], [-s, 1/s, 1/s]]))
        self.assertFalse(advantages.requires_grad)

    def test_clips_favorable_moves_for_each_sign_and_sums_per_response_means(self):
        torch = self.torch
        logits = torch.tensor([[[2., -1.], [.25, .5]], [[0., .7], [1., 2.]]], requires_grad=True)
        actions = torch.tensor([[0, 0], [1, 1]])
        selected = action_logprobs(logits, actions)
        expected = torch.stack((logits[0, :, 0], logits[1, :, 1])) - logits.logsumexp(-1)
        torch.testing.assert_close(selected, expected)
        ratios = torch.tensor([[2., .5], [.6, 1.4]])
        old = (selected.detach() - ratios.log()).requires_grad_()
        advantages = torch.tensor([1., -2.], requires_grad=True)
        target = GRPOTarget(actions, old, advantages, selected.detach())
        metrics = {}
        loss = grpo_loss_sum(logits, target, capture=metrics.update)
        self.assertAlmostEqual(loss.item(), -(1.2 + .5) / 2 + 2 * (.8 + 1.4) / 2, places=6)
        self.assertAlmostEqual(metrics["ratio_max_deviation"].item(), 1., places=6)
        self.assertEqual(metrics["clip_fraction"].item(), 1.)
        self.assertEqual(metrics["reference_kl"].item(), 0.)
        self.assertTrue(all(not value.requires_grad for value in metrics.values()))
        loss.backward()
        # Both tails retain the gradient for an unfavorable move in the second column.
        torch.testing.assert_close(logits.grad[:, 0], torch.zeros_like(logits.grad[:, 0]))
        coefficients = torch.tensor([-.5 / 2, 2 * 1.4 / 2])
        one_hot = torch.nn.functional.one_hot(actions[:, 1], num_classes=2)
        torch.testing.assert_close(logits.grad[:, 1], coefficients[:, None] * (one_hot - logits[:, 1].softmax(-1)))
        self.assertIsNone(old.grad)
        self.assertIsNone(advantages.grad)

    def test_k3_expectation_and_frozen_reference(self):
        torch = self.torch
        logits = torch.zeros(2, 1, 2, requires_grad=True)
        actions = torch.tensor([[0], [1]])
        old = torch.full((2, 1), -math.log(2.))
        ref = torch.tensor([[.25], [.75]]).log().requires_grad_()
        target = GRPOTarget(actions, old, torch.zeros(2), ref)
        metrics = {}
        loss = grpo_loss_sum(logits, target, kl_beta=.3, capture=metrics.update) / 2
        expected = .5 * math.log(.5/.25) + .5 * math.log(.5/.75)
        self.assertAlmostEqual(loss.item(), .3 * expected)
        self.assertAlmostEqual(metrics["reference_kl"].item(), expected)
        self.assertEqual(metrics["ratio_max_deviation"].item(), 0.)
        self.assertEqual(metrics["clip_fraction"].item(), 0.)
        loss.backward()
        self.assertIsNone(ref.grad)
        self.assertGreater(logits.grad.abs().sum().item(), 0.)
        self.assertEqual(grpo_loss_sum(logits, target).item(), 0.)

    def test_rejects_broadcastable_but_misaligned_records(self):
        torch = self.torch
        actions = torch.tensor([[0, 0], [1, 1]])
        old = torch.zeros(2, 2)
        target = GRPOTarget(actions, old, torch.ones(2), old)
        for field in ("old_logprobs", "reference_logprobs", "advantages"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "aligned"):
                replace(target, **{field: getattr(target, field)[:1]})
        with self.assertRaisesRegex(ValueError, "aligned"):
            action_logprobs(torch.zeros(2, 3, 2), actions)
