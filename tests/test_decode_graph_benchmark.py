"""Latency accounting for the reproducible decode acceptance script."""
from contextlib import redirect_stderr
import importlib.util
import io
from itertools import count
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.benchmark_decode_graph import arguments, run_greedy_serving, run_trace, summarize, verify_replay


class DecodeBenchmarkConfigTests(unittest.TestCase):
    def test_explicit_matrix_and_optional_acceptance_threshold(self):
        args = arguments(["--batch-sizes", "1", "8", "--histories", "127", "513",
                          "--steps", "50", "--min-speedup", "1.05"])
        self.assertEqual((args.batch_sizes, args.histories, args.steps), ([1, 8], [127, 513], 50))
        self.assertIsNone(args.threads)
        self.assertEqual(args.min_speedup, 1.05)
        self.assertEqual(arguments([]).min_speedup, 1.0)
        for values in (["--batch-sizes", "0"], ["--histories", "1", "1"], ["--warmup", "0"],
                       ["--rtol", "nan"], ["--min-speedup", "-1"], ["--hidden-size", "769"]):
            with self.subTest(values=values), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                arguments(values)

    def test_batch_changes_throughput_not_per_request_token_latency(self):
        first = summarize([0.001, 0.003, 0.002, 0.004], 1)
        batched = summarize([0.001, 0.003, 0.002, 0.004], 4)
        self.assertEqual(first["median_ms"], 2.5)
        self.assertEqual(first["p95_ms"], 4)
        self.assertEqual(first["tokens_per_second"], 400)
        self.assertEqual(batched["median_ms"], first["median_ms"])
        self.assertEqual(batched["tokens_per_second"], 1600)
        for samples in ([], [0], [-1], [float("nan")]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                summarize(samples, 1)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class DecodeBenchmarkTraceTests(unittest.TestCase):
    def test_greedy_serving_times_publication_for_each_request_in_a_burst(self):
        import torch
        from tierweave.inference import InferenceEngine, gpt_adapter
        from tierweave.modeling.gpt import GPTConfig, build_gpt

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            model = build_gpt(GPTConfig(vocab_size=16, hidden_size=8, num_heads=2,
                                       num_layers=1, max_seq_len=12)).eval()
        prompts = torch.tensor([[1, 2, 3], [4, 5, 6]])
        with InferenceEngine(gpt_adapter(model), device="cpu", num_pages=8, page_size=2,
                             max_batch_size=2) as engine:
            metrics, ids = run_greedy_serving(engine, prompts, steps=2, warmup=1,
                                              prefill_chunk_size=2, clock=count().__next__)
            self.assertEqual(engine.cache.used_pages, 0)
        # A single initial timestamp and one per publication, even when both
        # requests finish before the result futures are read on this thread.
        self.assertEqual(metrics, {"ttft_seconds": [1, 2], "inter_token_seconds": [2, 2, 2, 2]})
        tokens = prompts
        with torch.no_grad():
            for _ in range(4):
                tokens = torch.cat((tokens, model(tokens)[:, -1].argmax(dim=-1, keepdim=True)), dim=1)
        self.assertEqual(ids, [tuple(row) for row in tokens[:, prompts.shape[1]:].tolist()])

    def test_untimed_probe_rejects_fallback_and_restores_native_call(self):
        import torch

        class NativeReplay:
            def __call__(self, tokens):
                return tokens.float().unsqueeze(-1).expand(*tokens.shape, 8)

        class Engine:
            def __init__(self, replays):
                self.replays, self.ids = replays, set()
                self.limits = SimpleNamespace(vocab_size=8)

            def create(self, key):
                self.ids.add(key)

            def prefill(self, ids, tokens):
                pass

            def decode(self, ids, tokens):
                for _ in range(self.replays):
                    NativeReplay()(tokens)
                return tokens.float()

            def release(self, key):
                self.ids.remove(key)

        prompts, token = torch.tensor([[1, 2]]), torch.tensor([[3]])
        original = NativeReplay.__call__
        with patch("tierweave.runtime.backends.graphs.PreparedCUDAGraph", NativeReplay):
            engine = Engine(1)
            self.assertEqual(verify_replay(engine, prompts, token, prefill_chunk_size=1, enabled=True), 1)
            self.assertEqual(engine.ids, set())
            self.assertIs(NativeReplay.__call__, original)
            for count in (0, 2):
                with self.subTest(count=count), self.assertRaisesRegex(AssertionError, "expected 1 native calls"):
                    verify_replay(Engine(count), prompts, token, prefill_chunk_size=1, enabled=True)
            with patch.object(NativeReplay, "__call__", lambda graph, tokens: tokens.float()), \
                    self.assertRaisesRegex(AssertionError, "must produce vocabulary logits"):
                verify_replay(Engine(1), prompts, token, prefill_chunk_size=1, enabled=True)
            self.assertIs(NativeReplay.__call__, original)

    def test_fixed_inputs_and_timing_exclude_prefill_and_warmup(self):
        import torch

        class Engine:
            def __init__(self):
                self.clock = 0.0
                self.history = {}
                self.calls = []

            def create(self, key):
                self.history[key] = []

            def prefill(self, ids, tokens):
                self.clock += 10
                self.calls.append(("prefill", tokens.clone()))
                for key, row in zip(ids, tokens.tolist()):
                    self.history[key].extend(row)

            def decode(self, ids, tokens):
                self.clock += 1
                self.calls.append(("decode", tokens.clone()))
                for key, row in zip(ids, tokens.tolist()):
                    self.history[key].extend(row)
                return tokens.float()

            def cached_length(self, key):
                return len(self.history[key])

        prompts = torch.tensor([[1, 2, 3], [4, 5, 6]])
        continuation = torch.tensor([[7, 8, 9], [10, 11, 12]])
        engine = Engine()
        metrics, outputs = run_trace(engine, prompts, continuation, warmup=1,
                                     prefill_chunk_size=2, clock=lambda: engine.clock)
        self.assertEqual(metrics, {"prefill_seconds": 20, "warmup_seconds": 1,
                                  "samples_seconds": [1, 1]})
        self.assertEqual(engine.history, {"request-0": [1, 2, 3, 7, 8, 9],
                                          "request-1": [4, 5, 6, 10, 11, 12]})
        self.assertEqual([kind for kind, _ in engine.calls], ["prefill", "prefill", "decode", "decode", "decode"])
        torch.testing.assert_close(torch.cat(outputs, dim=1), continuation.float())
        self.assertEqual(prompts.device.type, "cpu")
        self.assertEqual(continuation.dtype, torch.long)


if __name__ == "__main__":
    unittest.main()
