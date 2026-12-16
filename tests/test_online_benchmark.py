"""Public scoring and serving comparisons use fresh engines and complete logical outputs."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from examples.benchmarking.workloads import online
from tierweave.benchmarking import BenchmarkRegistry, run_benchmark, run_manifest


MANIFEST = Path(online.__file__).parents[1] / "online.json"


def _registry():
    registry = BenchmarkRegistry()
    online.register_online(registry)
    return registry


class OnlineDeclarationTests(unittest.TestCase):
    def test_optional_manifest_is_validated_without_loading_torch(self):
        with patch.dict("sys.modules", {"torch": None}):
            registry = _registry()
            self.assertEqual([point.label for point in registry.resolve(MANIFEST)],
                             ["scoring_logits", "scoring_token_log_probs", "scoring_top_k", "serving_mixed"])
            for name, change in (("scoring_logits", {"mode": "other"}), ("scoring_top_k", {"top_k": 129}),
                                 ("scoring_token_log_probs", {"sequence_length": True}),
                                 ("serving_mixed", {"steps": 1}), ("serving_mixed", {"batch_size": 1}),
                                 ("serving_mixed", {"chunk_size": 0})):
                with self.subTest(name=name, change=change), self.assertRaises(ValueError):
                    registry.resolve(MANIFEST, name=name, overrides={"parameters": change})


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class OnlineBenchmarkTests(unittest.TestCase):
    def test_selected_positions_probabilities_and_ids_match_without_kv(self):
        import torch

        rng = torch.get_rng_state()
        allocate = "tierweave.inference.state.cache.allocate_kv_storage"
        with patch(allocate, side_effect=AssertionError("KV allocation")), torch.autocast("cpu"):
            suite = run_manifest(MANIFEST, registry=_registry(), workloads=("inference.scoring",),
                                 warmup=0, repeats=1, verify_timed=True)
        self.assertTrue(suite.passed)
        torch.testing.assert_close(torch.get_rng_state(), rng)
        self.assertEqual(len(suite.reports), 3)
        for report in suite.reports:
            baseline, candidate = report.results
            self.assertEqual(candidate.metadata["kv_pool_bytes"], 0)
            self.assertLess(candidate.metadata["returned_positions"], baseline.metadata["returned_positions"])
            fields = {c.name for c in candidate.checks}
            self.assertIn("eager." + report.conditions["mode"], fields)
            self.assertEqual("token_ids" in fields, report.conditions["mode"] == "top_k")

    def test_top_k_checks_ordered_ids_independently_of_values(self):
        score = online.InferenceEngine.score_full

        def reverse_ids(engine, *args, **kwargs):
            result = score(engine, *args, **kwargs)
            if result.token_ids is not None:
                return result._replace(token_ids=result.token_ids.flip(-1))
            return result

        with patch.object(online.InferenceEngine, "score_full", reverse_ids):
            case = online.scoring_case(batch_size=2, sequence_length=3, mode="top_k", top_k=3)
            report = run_benchmark(case, ["selected"], warmup=0, repeats=1, verify_timed=True)
        candidate = report.results[-1]
        self.assertEqual(candidate.status, "mismatch")
        self.assertEqual({c.name for c in candidate.checks if not c.passed}, {"token_ids", "eager.token_ids"})

    def test_accuracy_validates_publications_without_reading_the_clock(self):
        case = online.serving_case(batch_size=2, prompt_length=4, steps=2, page_size=2, chunk_size=2)
        with patch.object(online, "perf_counter", side_effect=AssertionError):
            report = run_benchmark(case, ["batched"], mode="accuracy")
        self.assertTrue(report.passed)
        for row in report.results:
            self.assertTrue(row.checks)
            self.assertNotIn("ttft_seconds", row.metadata)
            self.assertNotIn("tokens_per_second", row.metadata)

    def test_mixed_burst_is_repeatable_and_reports_only_measured_publications(self):
        burst = online._greedy_burst
        requests = []

        def record(serving, rows, clock):
            requests.append(rows)
            return burst(serving, rows, clock)

        with patch.object(online, "_greedy_burst", record):
            suite = run_manifest(MANIFEST, registry=_registry(), name="serving_mixed",
                                 warmup=1, repeats=2, verify_timed=True)
        self.assertTrue(suite.passed)
        self.assertTrue(all(rows == requests[0] for rows in requests))
        self.assertGreater(len({len(row) for row, _ in requests[0]}), 1)
        self.assertGreater(len({params.max_new_tokens for _, params in requests[0]}), 1)
        for limit, row in enumerate(suite.reports[0].results, 1):
            metrics = row.metadata
            self.assertEqual(metrics["admission_limit"], limit)
            self.assertEqual(len(metrics["ttft_seconds"]), 2 * metrics["requests"])
            intervals = metrics["generated_tokens"] - metrics["requests"]
            self.assertEqual(len(metrics["inter_token_seconds"]), 2 * intervals)
            self.assertEqual(len(metrics["tokens_per_second"]), 2)
            self.assertGreater(min(metrics["tokens_per_second"]), 0)
        json.dumps(suite.to_dict(), allow_nan=False)

    def test_corrupted_result_or_stream_invalidates_the_timed_sample(self):
        burst = online._greedy_burst
        case = online.serving_case(batch_size=2, prompt_length=4, steps=2, page_size=2, chunk_size=2)

        def corrupt(serving, rows, clock):
            started, results, queues = burst(serving, rows, clock)
            if serving.max_batch_size > 1:
                if stream:
                    queues[0].published.clear()
                else:
                    results[0] = replace(results[0], finish_reason="stop")
            return started, results, queues

        for stream in (True, False):
            with self.subTest(stream=stream), patch.object(online, "_greedy_burst", corrupt):
                report = run_benchmark(case, ["batched"], repeats=1, warmup=0, verify_timed=True)
                self.assertEqual(report.results[1].status, "mismatch")
                self.assertIn("Incomplete", report.results[1].reason)
