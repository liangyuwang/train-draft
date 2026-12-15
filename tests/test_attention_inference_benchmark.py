"""A complete uncached reference checks both visible outputs and the paged history."""
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.benchmarking import get_benchmark, run_benchmark
from tierweave.modeling import gpt


class AttentionInferenceDeclarationTests(unittest.TestCase):
    def test_inference_has_its_own_candidates_and_checks_geometry_without_loading_kernels(self):
        benchmark = get_benchmark(gpt, "attention.causal.inference")
        self.assertEqual(benchmark.logical.workload, "attention.causal.training")
        self.assertEqual(benchmark.reference, "eager")
        self.assertEqual(set(benchmark.candidates), {"sdpa", "flash_attn", "flash_attn4", "flashinfer"})
        self.assertNotIn("flashinfer", benchmark.logical.candidates)
        for options in (dict(mode="training"), dict(mode="decode", sequence_length=1),
                        dict(mode="decode", cache=True), dict(history_length=1), dict(history_length=-1),
                        dict(batch_size=0), dict(sequence_length=0), dict(page_size=0), dict(cache=1),
                        dict(dtype="int64"), dict(num_heads=3)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                benchmark.case(**options)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class AttentionInferenceBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.benchmark = get_benchmark(gpt, "attention.causal.inference")
        self.options = dict(batch_size=2, hidden_size=16, num_heads=2, page_size=3, seed=11)

    def test_reference_replays_the_full_history_without_cache_resources(self):
        import torch

        full = self.benchmark.reference_outputs(**self.options, sequence_length=7, dtype="bfloat16")
        for mode, length in (("prefill", 3), ("decode", 1)):
            expected = self.benchmark.reference_outputs(**self.options, mode=mode, cache=True,
                                                        history_length=7 - length, sequence_length=length,
                                                        dtype="bfloat16")
            torch.testing.assert_close(expected["output"], full["output"][:, -length:])
            self.assertEqual(tuple(expected["key"].shape), (2, 7, 2, 8))
            self.assertEqual(expected["value"].dtype, torch.float32)

    def test_multiple_samples_use_the_same_prefix_across_page_boundaries(self):
        import torch
        from tierweave.inference import prepare_attention_cache

        initial = torch.get_rng_state()
        for mode, cache, history, length, bias in (
                ("prefill", False, 0, 5, True), ("prefill", True, 0, 5, False),
                ("prefill", True, 2, 5, True), ("decode", True, 6, 1, False),
                ("decode", True, 5, 1, True)):
            with self.subTest(mode=mode, cache=cache, history=history), torch.inference_mode():
                case = self.benchmark.case(**self.options, mode=mode, cache=cache, history_length=history,
                                           sequence_length=length, bias=bias, resources=prepare_attention_cache)
                report = run_benchmark(case, ["eager", "sdpa"], warmup=1, repeats=2, verify_timed=True)
                self.assertEqual([s.status for s in report.results], ["reference", "passed", "passed"])
                self.assertFalse(report.results[0].seconds)
                for result in report.results[1:]:
                    self.assertEqual(len(result.seconds), 2)
                    fields = {"output", "key", "value"} if cache else {"output"}
                    self.assertEqual({c.name for c in result.checks}, fields)
                    if cache:
                        pages = 2 * ((history + length + 2) // 3)
                        self.assertEqual(result.metadata["cache_bytes"], 2 * pages * 3 * 16 * 4)
        torch.testing.assert_close(initial, torch.get_rng_state())

    def test_incompatible_calls_do_not_silently_use_another_implementation(self):
        case = self.benchmark.case(**self.options, cache=True)
        report = run_benchmark(case, ["sdpa", "flashinfer"], warmup=0, repeats=1)
        self.assertEqual([s.status for s in report.results], ["reference", "not_applicable", "not_applicable"])
        self.assertIn("cache factory", report.results[1].reason)
        self.assertIn("cpu", report.results[2].reason)

    def test_a_skipped_append_cannot_reuse_the_warmup_payload(self):
        from tierweave.inference import prepare_attention_cache
        from tierweave.inference.backends.torch import PagedAttentionState

        append = PagedAttentionState.append
        writes = 0

        def drop_second_write(view, key, value):
            nonlocal writes
            if key.isfinite().all():
                writes += 1
                if writes == 2:
                    return
            append(view, key, value)

        case = self.benchmark.case(**self.options, cache=True, resources=prepare_attention_cache)
        with patch.object(PagedAttentionState, "append", drop_second_write):
            report = run_benchmark(case, ["sdpa"], warmup=1, repeats=1, verify_timed=True)
        self.assertEqual(report.results[1].status, "mismatch")
        self.assertIn("Nonfinite", report.results[1].reason)

    def test_failed_prefix_retires_the_reservation_and_closes_the_cache(self):
        from tierweave.inference import PagedKVCache, prepare_attention_cache
        from tierweave.inference.backends.torch import PagedAttentionState

        closed = []
        close = PagedKVCache.close

        def finish(cache):
            close(cache)
            closed.append(cache.closed)

        case = self.benchmark.case(**self.options, cache=True, history_length=4, resources=prepare_attention_cache)
        with patch.object(PagedKVCache, "close", finish), patch.object(PagedAttentionState, "read",
                side_effect=RuntimeError("failed prefix")), self.assertRaisesRegex(RuntimeError, "failed prefix"):
            run_benchmark(case, ["sdpa"], warmup=0, repeats=1)
        self.assertEqual(closed, [True])
