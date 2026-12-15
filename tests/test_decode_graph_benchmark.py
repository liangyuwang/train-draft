"""Latency accounting for the reproducible decode acceptance script."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
from itertools import count
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from examples.benchmarking.workloads.inference import (
    compare_decode_logits, compare_greedy_sequences, run_decode_trace, run_greedy_serving,
)
from examples.benchmarking.experiments.decode_graph import arguments, summarize, verify_replay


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

    def test_greedy_checks_cover_different_tokens_and_missing_requests(self):
        checks = compare_greedy_sequences([(4, 5), (6,), (7,)], [[4, 5], [5]])
        self.assertEqual([c.passed for c in checks], [True, False, False])
        self.assertEqual(checks[2].metrics, {"reference_tokens": 1, "actual_tokens": 0})
        self.assertFalse(compare_greedy_sequences([], [])[0].passed)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class DecodeBenchmarkTraceTests(unittest.TestCase):
    def test_failed_logit_steps_preserve_latency_and_cli_failure_report(self):
        import torch
        from examples.benchmarking.experiments import decode_graph as cli

        logits = [torch.tensor([[[1., 2.]]])] * 2
        identical = compare_decode_logits(logits, logits, atol=0, rtol=0)
        changed = compare_decode_logits(logits, [logits[0].flip(-1), logits[1] * float("nan")], atol=0, rtol=0)
        greedy = compare_greedy_sequences([(1, 2)], [(1, 2)])
        trial = {"samples_seconds": [0.1], "generation": {"ttft_seconds": [0.3], "inter_token_seconds": [0.1]}}
        trials = {"eager": [trial, trial], "graph": [trial, trial]}
        case = cli.summarize_case(trials, [(identical, greedy), (changed, greedy)],
                                  batch=1, history=3, warmup=1, min_speedup=1)
        self.assertFalse(case["accepted"])
        self.assertFalse(case["accuracy_passed"])
        self.assertEqual(case["latency"]["graph"]["samples_ms"], [100, 100])
        self.assertEqual(case["serving_latency"]["graph"]["ttft"]["median_ms"], 300)
        self.assertEqual([row["repeat"] for row in case["accuracy_failures"]], [1, 1])
        self.assertEqual([row["name"] for row in case["accuracy_failures"]], ["decode.step.0", "decode.step.1"])
        first, second = case["accuracy_failures"]
        self.assertIn("abs(error)", first["criterion"])
        self.assertEqual(first["metrics"]["max_abs_error"], 1)
        self.assertEqual(second["metrics"]["nonfinite"], 2)
        self.assertIsNone(case["max_abs_logit_error"])
        self.assertIsNone(case["argmax_differences"])

        report = {"status": "completed", "cases": [case], "accepted": case["accepted"]}
        json.dumps(report, allow_nan=False)
        stream = io.StringIO()
        with patch.object(cli, "arguments"), patch.object(cli, "benchmark", return_value=report), \
                patch.object(sys, "path", list(sys.path)), redirect_stdout(stream), self.assertRaises(SystemExit) as stop:
            cli.main()
        self.assertEqual(stop.exception.code, 1)
        self.assertEqual(json.loads(stream.getvalue()), report)

    def test_completed_decode_matches_dense_forward_at_each_continuation_position(self):
        import torch
        from tierweave.inference import InferenceEngine, gpt_adapter
        from tierweave.modeling.gpt import GPTConfig, build_gpt

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9)
            model = build_gpt(GPTConfig(vocab_size=16, hidden_size=8, num_heads=2,
                                       num_layers=1, max_seq_len=8)).eval()
        prompts = torch.tensor([[1, 2, 3], [6, 5, 4]])
        continuation = torch.tensor([[4, 5, 6], [3, 2, 1]])
        with torch.no_grad():
            output = model(torch.cat((prompts, continuation), dim=1))
        reference = output[:, prompts.shape[1]:].split(1, dim=1)
        with InferenceEngine(gpt_adapter(model), device="cpu", num_pages=6, page_size=2,
                             max_batch_size=2) as engine:
            ids = ("a", "b")
            for identifier in ids:
                engine.create(identifier)
            timings, logits = run_decode_trace(engine, ids, prompts, continuation, warmup=1, prefill_chunk_size=2)
        checks = compare_decode_logits(reference, logits, rtol=1e-5, atol=1e-6)
        self.assertEqual([check.passed for check in checks], [True, True, True])
        self.assertEqual(len(timings["samples_seconds"]), 2)

    def test_logit_checks_cover_every_step_and_reject_invalid_outputs(self):
        import torch

        reference = torch.tensor([[[0.9, 1.0]]], dtype=torch.float64)
        actual = reference.flip(-1)
        nonfinite = reference.clone()
        nonfinite[..., 0] = float("inf")
        checks = compare_decode_logits([reference] * 6,
                                       [actual, 2 * actual, actual[..., :1], actual[:, 0], nonfinite],
                                       rtol=0, atol=0.11)
        self.assertEqual([c.passed for c in checks], [True, False, False, False, False, False])
        self.assertAlmostEqual(checks[0].metrics["max_abs_error"], 0.1)
        self.assertEqual(checks[0].metrics["argmax_differences"], 1)
        self.assertFalse(compare_decode_logits([], [], rtol=0, atol=0)[0].passed)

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
        ids = ("request-0", "request-1")
        for identifier in ids:
            engine.create(identifier)
        metrics, outputs = run_decode_trace(engine, ids, prompts, continuation, warmup=1,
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
