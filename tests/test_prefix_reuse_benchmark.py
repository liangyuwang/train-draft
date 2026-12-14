"""Compare independent prefill and explicit forks on a real CPU GPT engine."""
import importlib.util
import json
import math
import unittest
from unittest.mock import patch

from tierweave.benchmarking import run_benchmark
from tierweave.inference.benchmark import prefix_reuse_case


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class PrefixReuseBenchmarkTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.modeling.gpt import GPTConfig, build_gpt

        self.torch = torch
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(19)
            self.model = build_gpt(GPTConfig(vocab_size=19, hidden_size=8, num_heads=2,
                                            num_layers=1, max_seq_len=12)).eval()

    def engine(self):
        from tierweave.inference import InferenceEngine, gpt_adapter

        engine = InferenceEngine(gpt_adapter(self.model), device="cpu", page_size=2,
                                 num_pages=24, max_batch_size=3, max_batch_tokens=24)
        self.addCleanup(engine.close)
        return engine

    def inputs(self, prompt_length=5, continuation_length=2):
        prompt = self.torch.arange(1, prompt_length + 1).unsqueeze(0)
        continuation = self.torch.tensor([[6, 7], [8, 9], [10, 11]])[:, :continuation_length]
        return prompt, continuation

    def assert_drained(self, engine):
        self.assertEqual(engine.cache.used_pages, 0)
        self.assertFalse(engine.cache._sequences)
        engine.weights.require_drained()
        self.assertFalse(engine.cache.closed)

    def test_aligned_and_partial_prefixes_reset_every_trial_and_report_actual_pages(self):
        engine = self.engine()
        for length in (4, 5):
            for steps in (0, 2):
                with self.subTest(prompt_length=length, continuation_length=steps):
                    prompt, continuation = self.inputs(length, steps)
                    original = (prompt.clone(), continuation.clone())
                    case = prefix_reuse_case(engine, prompt, continuation, rtol=1e-5, atol=1e-5)
                    report = run_benchmark(case, ["fork"], warmup=2, repeats=2)
                    reference, candidate = report.results
                    self.assertEqual(report.reference, "independent")
                    self.assertEqual((reference.status, candidate.status), ("reference", "passed"))
                    self.assertTrue(candidate.checks)
                    self.assertTrue(all(check.passed for check in candidate.checks))
                    for result, prefill_tokens in ((reference, 3 * length), (candidate, length)):
                        self.assertEqual(len(result.seconds), 2)
                        self.assertEqual(result.metadata["prefill_tokens"], prefill_tokens)
                        self.assertEqual(result.metadata["fork_pages"], result.metadata["prefill_pages"])
                    self.assertEqual(reference.metadata["kv_pages"], 3 * math.ceil((length + steps) / 2))
                    shared_pages = (math.ceil(length / 2) if steps == 0 else
                                    length // 2 + 3 * math.ceil((length % 2 + steps) / 2))
                    self.assertEqual(candidate.metadata["kv_pages"], shared_pages)
                    self.assertLess(shared_pages, reference.metadata["kv_pages"])
                    json.dumps(report.to_dict(), allow_nan=False)
                    self.torch.testing.assert_close(prompt, original[0], rtol=0, atol=0)
                    self.torch.testing.assert_close(continuation, original[1], rtol=0, atol=0)
                    self.assert_drained(engine)

    def test_independent_recomputation_instead_of_fork_cannot_pass_correct_logits(self):
        engine = self.engine()
        # After decode, all three partial tails are private even for a genuine
        # fork. Final occupancy alone cannot distinguish these implementations.
        prompt, continuation = self.inputs(prompt_length=1)

        def recompute(parent, children):
            for child in children:
                engine.create(child)
                engine.prefill((child,), prompt)

        case = prefix_reuse_case(engine, prompt, continuation)
        with patch.object(engine, "fork", side_effect=recompute):
            reference, candidate = run_benchmark(case, ["fork"], warmup=0, repeats=1).results
        self.assertEqual(candidate.status, "mismatch")
        self.assertEqual(len(candidate.seconds), 1)
        self.assertEqual(candidate.metadata["kv_pages"], reference.metadata["kv_pages"])
        checks = {check.name: check for check in candidate.checks}
        self.assertFalse(checks["fork.fork_pages"].passed)
        self.assertEqual(checks["fork.fork_pages"].metrics, {"expected": 1, "observed": 3})
        self.assertTrue(checks["fork.kv_pages"].passed)
        self.assertTrue(all(checks[name].passed for name in ("prefill.last", "decode.step.0", "decode.step.1")))
        self.assert_drained(engine)

    def test_shared_reference_is_not_accepted_as_independent_prefill(self):
        from tierweave.inference import GenerationRows

        engine = self.engine()
        prompt, continuation = self.inputs()
        original = engine.generation_step

        def shared_reference(identifiers, tokens, *, phase, rows):
            if phase != "prefill" or len(identifiers) == 1:
                return original(identifiers, tokens, phase=phase, rows=rows)
            for child in identifiers[1:]:
                engine.release(child)
            _, first = original(identifiers[:1], tokens[:1], phase=phase, rows=GenerationRows(sample=(0,)))
            engine.fork(identifiers[0], identifiers[1:])
            return None, first.expand(len(identifiers), -1)

        case = prefix_reuse_case(engine, prompt, continuation)
        with patch.object(engine, "generation_step", side_effect=shared_reference):
            result = run_benchmark(case, ["fork"], warmup=0, repeats=1).results[-1]
        self.assertEqual(result.status, "mismatch")
        self.assertEqual(len(result.seconds), 1)
        checks = {check.name: check for check in result.checks}
        self.assertFalse(checks["independent.prefill_pages"].passed)
        self.assertTrue(checks["prefill.last"].passed)
        self.assert_drained(engine)

    def test_prompt_and_each_continuation_logit_error_remains_a_measured_mismatch(self):
        engine = self.engine()
        prompt, continuation = self.inputs()
        original = engine.generation_step
        for corrupted_step in (-1, 0, 1):
            with self.subTest(corrupted_step=corrupted_step):
                forked, offset = False, -1

                def changed(identifiers, tokens, *, phase, rows):
                    nonlocal forked, offset
                    result = original(identifiers, tokens, phase=phase, rows=rows)
                    if phase == "prefill":
                        forked, offset = len(identifiers) == 1, -1
                    else:
                        offset += 1
                    if forked and offset == corrupted_step:
                        greedy, logits = result
                        return greedy, logits + 1
                    return result

                case = prefix_reuse_case(engine, prompt, continuation, rtol=1e-5, atol=1e-5)
                with patch.object(engine, "generation_step", side_effect=changed):
                    result = run_benchmark(case, ["fork"], warmup=0, repeats=1).results[-1]
                self.assertEqual(result.status, "mismatch")
                self.assertEqual(len(result.seconds), 1)
                self.assertTrue(any(not check.passed for check in result.checks))
                self.assert_drained(engine)

    def test_exception_after_committed_fork_append_releases_every_branch(self):
        engine = self.engine()
        prompt, continuation = self.inputs()
        original = engine.generation_step
        forked = False

        def interrupted(identifiers, tokens, *, phase, rows):
            nonlocal forked
            result = original(identifiers, tokens, phase=phase, rows=rows)
            if phase == "prefill":
                forked = len(identifiers) == 1
            elif forked:
                raise RuntimeError("injected failure after committed append")
            return result

        case = prefix_reuse_case(engine, prompt, continuation)
        with patch.object(engine, "generation_step", side_effect=interrupted), \
                self.assertRaisesRegex(RuntimeError, "after committed append"):
            run_benchmark(case, ["fork"], warmup=0, repeats=1)
        self.assert_drained(engine)
        self.assertEqual(run_benchmark(case, ["fork"], warmup=0, repeats=1).results[-1].status, "passed")
        self.assert_drained(engine)

    def test_invalid_inputs_and_occupied_pages_are_rejected_without_mutation(self):
        engine = self.engine()
        prompt, continuation = self.inputs()
        invalid = (
            (prompt[0], continuation), (prompt[:, :0], continuation),
            (prompt.expand(2, -1), continuation), (prompt.float(), continuation),
            (prompt, continuation[0]), (prompt, continuation[:1]),
            (prompt, continuation.float()),
        )
        for left, right in invalid:
            with self.subTest(prompt_shape=left.shape, continuation_shape=right.shape), \
                    self.assertRaises((TypeError, ValueError)):
                prefix_reuse_case(engine, left, right)
            self.assert_drained(engine)
        for options in ({"rtol": -1}, {"atol": float("nan")}):
            with self.subTest(options=options), self.assertRaises((TypeError, ValueError)):
                prefix_reuse_case(engine, prompt, continuation, **options)
            self.assert_drained(engine)
        case = prefix_reuse_case(engine, prompt, continuation)
        engine.create("caller-owned")
        engine.prefill(("caller-owned",), prompt)
        with self.assertRaisesRegex(ValueError, "empty KV cache"):
            run_benchmark(case, ["fork"], warmup=0, repeats=1)
        self.assertEqual(engine.cached_length("caller-owned"), prompt.shape[1])
        self.assertEqual(engine.cache.used_pages, 3)
        engine.release("caller-owned")
        self.assert_drained(engine)

    def test_failed_cleanup_still_releases_other_owned_sequences(self):
        engine = self.engine()
        prompt, continuation = self.inputs()
        case = prefix_reuse_case(engine, prompt, continuation)
        original = engine.release

        def fail_one(identifier):
            if identifier == "prefix-reuse-1":
                raise RuntimeError("injected retirement failure")
            return original(identifier)

        with patch.object(engine, "release", side_effect=fail_one), \
                self.assertRaisesRegex(RuntimeError, "retirement failure"):
            with case.prepare("fork") as prepared:
                prepared.run()
        self.assertEqual(tuple(engine.cache._sequences), ("prefix-reuse-1",))
        self.assertEqual(engine.cached_length("prefix-reuse-1"), 7)
        original("prefix-reuse-1")
        self.assert_drained(engine)

    def test_existing_empty_sequence_is_never_owned_or_released(self):
        engine = self.engine()
        prompt, continuation = self.inputs()
        case = prefix_reuse_case(engine, prompt, continuation)
        for strategy in ("independent", "fork"):
            with self.subTest(strategy=strategy):
                engine.create("prefix-reuse-1")
                with self.assertRaisesRegex(ValueError, "already exists"):
                    with case.prepare(strategy) as prepared:
                        prepared.run()
                self.assertEqual(tuple(engine.cache._sequences), ("prefix-reuse-1",))
                self.assertEqual(engine.cached_length("prefix-reuse-1"), 0)
                engine.release("prefix-reuse-1")
                self.assert_drained(engine)

    def test_independent_capacity_is_required_before_either_strategy_runs(self):
        from tierweave.inference import InferenceEngine, gpt_adapter

        engine = InferenceEngine(gpt_adapter(self.model), device="cpu", page_size=2,
                                 num_pages=8, max_batch_size=3, max_batch_tokens=24)
        self.addCleanup(engine.close)
        prompt, continuation = self.inputs()
        with self.assertRaisesRegex(ValueError, "independent workload"):
            prefix_reuse_case(engine, prompt, continuation)
        self.assert_drained(engine)


if __name__ == "__main__":
    unittest.main()
