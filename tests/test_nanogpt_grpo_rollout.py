"""Check cached GRPO behavior probabilities against a full nanoGPT forward."""
import importlib.util
import unittest

from examples.nanogpt.grpo.rollout import copy_rewards, rollout_adapter, sample_rollout
from examples.nanogpt.model import NanoGPTConfig, build_model


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
class RolloutTests(unittest.TestCase):
    def test_circular_copy_reward(self):
        import torch

        prompts = torch.tensor([[6, 0], [1, 3]])
        responses = torch.tensor([[[0, 0], [7, 1], [4, 4]], [[3, 3], [2, 4], [7, 7]]])
        expected = torch.tensor([[1., .75, 0.], [1., .75, 0.]])
        torch.testing.assert_close(copy_rewards(prompts, responses, 8), expected)

    def test_published_sample_matches_seeded_full_vocabulary_policy(self):
        import torch
        from tierweave.orchestration.weight_handoff import PublishedWeights
        from tierweave.runtime.weights import WeightSpec, WeightStore

        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        config = NanoGPTConfig(vocab_size=8, block_size=5, n_layer=1, n_head=2, n_embd=8)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(10)
            model = build_model(config).eval()
        store = WeightStore("cpu")
        for name, parameter in model.named_parameters():
            value = store.allocate_received(WeightSpec(name, dtype="float32"), parameter.shape, version=4)
            value.copy_(parameter.detach())
        store.finish_received()
        published = PublishedWeights(store, 4)
        sample = sample_rollout(rollout_adapter(config), published, num_prompts=2, group_size=3,
                                prompt_length=3, response_length=3, seed=29)
        self.assertEqual(sample.version, 4)
        self.assertEqual(sample.rollout_tp_size, 1)
        self.assertEqual(sample.responses.shape, (2, 3, 3))
        self.assertEqual(sample.old_log_probs.shape, sample.responses.shape)
        self.assertEqual(sample.rewards.shape, (2, 3))

        rng = torch.Generator().manual_seed(29)
        prompts = torch.randint(8, (2, 3), generator=rng)
        torch.testing.assert_close(sample.prompts, prompts)
        responses = sample.responses.flatten(0, 1)
        inputs = torch.cat((prompts.repeat_interleave(3, dim=0), responses[:, :-1]), dim=1)
        with torch.no_grad():
            policy = model(inputs)[:, 2:].float().log_softmax(-1)
        expected_log_probs = policy.gather(-1, responses.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(sample.old_log_probs.flatten(0, 1), expected_log_probs)
        for step in range(3):
            selected = torch.multinomial(policy[:, step].exp(), 1, generator=rng).squeeze(1)
            torch.testing.assert_close(responses[:, step], selected)
        torch.testing.assert_close(sample.rewards, copy_rewards(prompts, sample.responses, 8))
        store.require_version(published.version)


if __name__ == "__main__":
    unittest.main()
