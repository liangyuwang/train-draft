"""Check cached GRPO behavior probabilities against a full nanoGPT forward."""
from datetime import timedelta
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from examples.grpo.rollout import copy_rewards, rollout_adapter, sample_rollout
from examples.model.nanogpt import NanoGPTConfig, build_model


def _sampling_failure(rank, url):
    import torch
    import torch.distributed as dist
    from unittest.mock import patch
    from examples.inference.parallel import replica_adapter, replica_target
    from examples.inference.sampling import sample_responses
    from examples.parallel import ParallelConfig
    from tierweave.inference import InferenceEngine

    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        config = NanoGPTConfig(vocab_size=8, block_size=4, n_layer=1, n_head=2, n_embd=8)
        torch.manual_seed(10)
        weights = dict(build_model(config).named_parameters())
        adapter = replica_adapter(config, ParallelConfig(tp=2), ranks=(0, 1), process_group=dist.group.WORLD)
        target = replica_target(adapter, config, device="cpu", target_participant=rank)
        with InferenceEngine(adapter, device="cpu", weight_values=weights, target_layout=target.layout,
                             target_participant=rank, num_pages=1, page_size=4) as engine:
            inputs = (engine, torch.tensor([[2, 1]]), 2, 1., torch.Generator().manual_seed(5))
            with patch("torch.multinomial", side_effect=RuntimeError("injected sampler failure")):
                with unittest.TestCase().assertRaisesRegex(RuntimeError, "injected sampler failure"):
                    sample_responses(*inputs)
            # Reuse the same sequence ID and sole KV page on both ranks after cleanup.
            sampled = sample_responses(*inputs)
            assert (sampled is not None) == (rank == 0)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
class RolloutTests(unittest.TestCase):
    def test_tp_sampling_failure_reaches_followers_and_releases_sequences(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp
        if not dist.is_gloo_available():
            self.skipTest("requires Gloo")
        with TemporaryDirectory() as tmp:
            mp.spawn(_sampling_failure, args=((Path(tmp) / "group").as_uri(),), nprocs=2)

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
        from unittest.mock import patch
        from tierweave.inference import InferenceEngine

        # Widths define the seeded minibatch RNG contract. Prefill counts include
        # the repeated prompt only when a group spans two separately admitted batches.
        cases = [
            ({}, 3, (6,), 6, 6),
            ({"page_size": 2, "max_batch_size": 4, "prefill_chunk_size": 2}, 3, (4, 2), 9, 10),
            ({"page_size": 5, "num_pages": 3}, 3, (3, 3), 6, 3),
            ({"page_size": 5, "num_pages": 1}, 3, (1,) * 6, 18, 1),
            ({"page_size": 2}, 1, (6,), 6, 4),
            # One shared full page plus three private partial tails fit exactly.
            ({"page_size": 2, "num_pages": 4}, 2, (3, 3), 6, 4),
            # A five-row batch fits two prefixes. Starting inside the second
            # group, another five would touch three prefixes and exceed 11 pages.
            ({"page_size": 1, "num_pages": 11}, 2, (5, 4, 3), 15, 11),
        ]
        run_step = InferenceEngine.generation_step
        for runtime, response_length, widths, prefill_tokens, pages in cases:
            with self.subTest(runtime=runtime, response_length=response_length):
                observed, decodes = [], []
                num_prompts = sum(widths) // 3

                def record(engine, ids, tokens, *, phase, rows):
                    if phase == "prefill":
                        observed.append((tokens.numel(), engine.cache.num_pages))
                    else:
                        decodes.append(len(ids))
                    return run_step(engine, ids, tokens, phase=phase, rows=rows)

                with patch.object(InferenceEngine, "generation_step", record):
                    sample = sample_rollout(rollout_adapter(config), published, num_prompts=num_prompts, group_size=3,
                                            prompt_length=3, response_length=response_length, seed=29, runtime=runtime)
                self.assertEqual(sum(n for n, _ in observed), prefill_tokens)
                self.assertEqual({capacity for _, capacity in observed}, {pages})
                self.assertEqual(decodes, [n for n in widths for _ in range(response_length - 1)])
                self.assertEqual(sample.version, 4)
                self.assertEqual(sample.rollout_tp_size, 1)
                self.assertEqual(sample.responses.shape, (num_prompts, 3, response_length))
                self.assertEqual(sample.old_log_probs.shape, sample.responses.shape)
                self.assertEqual(sample.rewards.shape, (num_prompts, 3))

                rng = torch.Generator().manual_seed(29)
                prompts = torch.randint(8, (num_prompts, 3), generator=rng)
                torch.testing.assert_close(sample.prompts, prompts)
                responses = sample.responses.flatten(0, 1)
                inputs = torch.cat((prompts.repeat_interleave(3, dim=0), responses[:, :-1]), dim=1)
                with torch.no_grad():
                    policy = model(inputs)[:, 2:].float().log_softmax(-1)
                expected = policy.gather(-1, responses.unsqueeze(-1)).squeeze(-1)
                torch.testing.assert_close(sample.old_log_probs.flatten(0, 1), expected)
                start = 0
                for width in widths:
                    batch = slice(start, start + width)
                    for step in range(response_length):
                        selected = torch.multinomial(policy[batch, step].exp(), 1, generator=rng).squeeze(1)
                        torch.testing.assert_close(responses[batch, step], selected)
                    start += width
                torch.testing.assert_close(sample.rewards, copy_rewards(prompts, sample.responses, 8))
        store.require_version(published.version)


if __name__ == "__main__":
    unittest.main()
