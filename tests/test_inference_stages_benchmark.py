"""Fixed local inference traces use real engine state and a separate uncached forward."""
import importlib.util
import json
import unittest
from unittest.mock import patch

from examples.benchmarking.workloads import inference_stages as stages
from tierweave.benchmarking import run_benchmark


class InferenceStageDeclarationTests(unittest.TestCase):
    def test_reject_invalid_or_duplicate_comparisons_before_loading_torch(self):
        defaults = dict(batch_size=2, prompt_length=5, page_size=4, steps=2)
        for values in ({"batch_size": True}, {"prompt_length": 0}, {"steps": 0}, {"page_size": -1},
                       {"seed": 2**63}, {"device": "meta"}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                stages.decode_case(**{**defaults, **values})
        for chunk in (False, 0, 5, 6):
            with self.subTest(chunk=chunk), self.assertRaises(ValueError):
                stages.prefill_case(batch_size=2, prompt_length=5, page_size=4, chunk_size=chunk)
        with self.assertRaisesRegex(ValueError, "differ"):
            stages.kv_cache_case(batch_size=2, prompt_length=5, steps=2, reference_page_size=4, candidate_page_size=4)

    def test_discover_registered_attention_and_report_missing_dependency(self):
        with patch.dict("sys.modules", {"torch": None}):
            self.assertTrue({"eager", "sdpa"}.issubset(stages.decode_candidates()))
            self.assertTrue({"flash_attn", "flash_attn4"}.isdisjoint(stages.decode_candidates()))
            case = stages.decode_case(batch_size=2, prompt_length=5, page_size=4, steps=2)
            report = run_benchmark(case, ["sdpa"], repeats=1, verify_timed=True)
        self.assertEqual([r.status for r in report.results], ["unavailable", "not_run"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class InferenceStageTests(unittest.TestCase):
    def test_decode_skips_registered_attention_without_an_explicit_cache_interface(self):
        from tierweave.modeling.gpt.components import registry, sdpa_attention

        info = registry.get_component_info("attention", "sdpa")
        with patch.dict(registry._REGISTRY["attention"]):
            @registry.register_component("attention", "test_no_cache", operation=info.operation,
                                         modes=info.modes, devices=info.devices, contracts=info.contracts,
                                         parameter_schema=info.parameter_schema,
                                         parameter_layout_kind=info.parameter_layout_kind,
                                         parameter_layout_recipe=info.parameter_layout_recipe)
            def without_cache(config):
                module = sdpa_attention(config)
                module.cache_spec_static = False
                module.cache_spec = None
                return module

            self.assertIn("test_no_cache", stages.decode_candidates())
            case = stages.decode_case(batch_size=1, prompt_length=4, steps=2, page_size=2)
            report = run_benchmark(case, ["test_no_cache", "sdpa"], warmup=0, repeats=1, verify_timed=True)
        self.assertEqual([r.status for r in report.results], ["reference", "not_applicable", "passed"])
        self.assertIn("KV cache interface", report.results[1].reason)
        self.assertEqual(report.results[1].seconds, ())

    def test_full_and_partial_chunks_score_every_prompt_position_without_changing_rng(self):
        import torch
        from tierweave.inference import InferenceEngine

        case = stages.prefill_case(batch_size=2, prompt_length=7, chunk_size=3, page_size=4, seed=19)
        rng = torch.get_rng_state()
        calls = []
        prefill = InferenceEngine.prefill

        def record(engine, ids, tokens):
            calls.append((engine.cached_length(ids[0]), tokens.clone()))
            return prefill(engine, ids, tokens)

        with patch.object(InferenceEngine, "prefill", record), torch.autocast("cpu"):
            report = run_benchmark(case, ["chunked"], warmup=1, repeats=2, verify_timed=True)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual([r.status for r in report.results], ["reference", "passed"])
        full = calls[0][1]
        self.assertEqual([offset for offset, _ in calls[-3:]], [0, 3, 6])
        self.assertTrue(torch.equal(full, torch.cat([tokens for _, tokens in calls[-3:]], dim=1)))
        for result in report.results:
            self.assertEqual(result.metadata["kv_pages"], 4)
            checks = {c.name: c.metrics for c in result.checks}
            self.assertEqual(checks["eager.logits"]["reference_shape"], [2, 7, case.conditions["model"]["vocab_size"]])

    def test_decode_prefills_only_during_reset_and_repeats_identical_inputs(self):
        import torch
        from tierweave.inference import InferenceEngine

        case = stages.decode_case(batch_size=2, prompt_length=3, steps=3, page_size=4, seed=7)
        calls = []
        prefill, decode = InferenceEngine.prefill, InferenceEngine.decode

        def record_prefill(engine, ids, tokens):
            calls.append(("prefill", tokens.clone()))
            return prefill(engine, ids, tokens)

        def record_decode(engine, ids, tokens):
            calls.append(("decode", tokens.clone()))
            return decode(engine, ids, tokens)

        with (patch.object(InferenceEngine, "prefill", record_prefill),
              patch.object(InferenceEngine, "decode", record_decode)):
            for backend in ("eager", "sdpa"):
                with case.prepare(backend) as prepared:
                    for _ in range(2):
                        prepared.before_each()
                        self.assertEqual([phase for phase, _ in calls[-1:]], ["prefill"])
                        self.assertEqual(prepared.metadata["initial_kv_pages"], 2)
                        outputs = prepared.run()
                        self.assertEqual([phase for phase, _ in calls[-3:]], ["decode"] * 3)
                        prepared.validate_sample(outputs)
                        self.assertEqual(prepared.metadata["cached_length"], 6)
                        self.assertEqual(prepared.metadata["kv_pages"], 4)
                        self.assertEqual(prepared.snapshot(outputs)[0].shape[:2], (2, 3))
        self.assertEqual(len(calls), 16)
        for i, (_, tokens) in enumerate(calls):
            self.assertTrue(torch.equal(tokens, calls[i % 4][1]))

    def test_page_size_changes_physical_budget_without_changing_the_logical_work(self):
        case = stages.kv_cache_case(batch_size=2, prompt_length=5, steps=2,
                                    reference_page_size=3, candidate_page_size=4)
        report = run_benchmark(case, ["candidate"], warmup=1, repeats=2, verify_timed=True)
        self.assertEqual([r.status for r in report.results], ["reference", "passed"])
        for result, page, pages in zip(report.results, (3, 4), (6, 4), strict=True):
            self.assertEqual(result.metadata["page_size"], page)
            self.assertEqual(result.metadata["initial_length"], 0)
            self.assertEqual(result.metadata["cached_length"], 7)
            self.assertEqual(result.metadata["kv_pages"], pages)
            self.assertEqual(result.metadata["num_pages"], pages)
            config = report.conditions["model"]
            bytes_per_token = 2 * config["n_layer"] * config["n_embd"] * 4
            self.assertEqual(result.metadata["kv_pool_bytes"], bytes_per_token * page * pages)
        json.dumps(report.to_dict(), allow_nan=False)

    def test_insufficient_page_capacity_is_rejected_and_closed_before_execution(self):
        case = stages.decode_case(batch_size=2, prompt_length=3, steps=2, page_size=4)
        make_engine = stages.make_engine
        created = []

        def small_pool(model, *, num_pages, **kwargs):
            engine = make_engine(model, num_pages=num_pages - 1, **kwargs)
            created.append(engine)
            return engine

        with patch.object(stages, "make_engine", small_pool), self.assertRaisesRegex(ValueError, "capacity"):
            run_benchmark(case, ["sdpa"], warmup=0, repeats=1)
        self.assertTrue(created[0].cache.closed)

    def test_a_single_nonfinite_chunk_disqualifies_the_candidate_and_keeps_timings(self):
        from tierweave.inference import InferenceEngine

        case = stages.prefill_case(batch_size=2, prompt_length=5, chunk_size=2, page_size=4)
        prefill = InferenceEngine.prefill
        first = True

        def corrupt(engine, ids, tokens):
            nonlocal first
            output = prefill(engine, ids, tokens)
            if first and tokens.shape[1] == 2:
                first = False
                return output * float("nan")
            return output

        with patch.object(InferenceEngine, "prefill", corrupt):
            report = run_benchmark(case, ["chunked"], warmup=0, repeats=2, verify_timed=True)
        candidate = report.results[1]
        self.assertEqual(candidate.status, "mismatch")
        self.assertEqual(len(candidate.seconds), 2)
        self.assertIn("Timed sample 1", candidate.reason)
        self.assertIsNone(report.to_dict()["results"][1]["median_speedup"])

    def test_independent_reference_catches_shared_corruption_before_last_decode_token(self):
        from tierweave.inference import InferenceEngine

        case = stages.decode_case(batch_size=1, prompt_length=3, steps=2, page_size=2)
        decode = InferenceEngine.decode

        def corrupt(engine, ids, tokens):
            output = decode(engine, ids, tokens)
            return output + 1 if engine.cached_length(ids[0]) == 4 else output

        with patch.object(InferenceEngine, "decode", corrupt):
            report = run_benchmark(case, ["sdpa"], warmup=0, repeats=2, verify_timed=True)
        reference, candidate = report.results
        self.assertEqual((reference.status, candidate.status), ("mismatch", "not_run"))
        self.assertEqual(len(reference.seconds), 2)
        checks = {c.name: c.passed for c in reference.checks}
        self.assertTrue(checks["logits"])
        self.assertFalse(checks["eager.logits"])
        self.assertIsNone(report.to_dict()["results"][1]["median_speedup"])

    def test_wrong_committed_length_invalidates_timing_even_without_numerical_verification(self):
        from tierweave.inference import InferenceEngine

        case = stages.prefill_case(batch_size=1, prompt_length=5, chunk_size=2, page_size=4)
        cached_length = InferenceEngine.cached_length

        def short(engine, identifier):
            length = cached_length(engine, identifier)
            return length - 1 if length else length

        with patch.object(InferenceEngine, "cached_length", short):
            report = run_benchmark(case, ["chunked"], warmup=0, repeats=2)
        self.assertEqual([r.status for r in report.results], ["mismatch", "not_run"])
        self.assertIn("committed 4 tokens", report.results[0].reason)

    def test_failure_releases_all_sequences_and_keeps_execution_error_on_cleanup_failure(self):
        from tierweave.inference import InferenceEngine

        case = stages.decode_case(batch_size=2, prompt_length=3, steps=1, page_size=2)
        release = InferenceEngine.release
        released = []

        def fail_once(engine, identifier):
            release(engine, identifier)
            released.append(engine)
            if len(released) == 1:
                raise RuntimeError("release error")

        with (patch.object(InferenceEngine, "decode", side_effect=RuntimeError("decode error")),
              patch.object(InferenceEngine, "release", fail_once),
              self.assertRaisesRegex(RuntimeError, "decode error") as caught):
            run_benchmark(case, ["sdpa"], warmup=0, repeats=1)
        self.assertEqual(str(caught.exception.__cause__), "release error")
        self.assertEqual(len(released), 2)
        self.assertTrue(released[0].cache.closed)
        released[0].weights.require_drained()


if __name__ == "__main__":
    unittest.main()
