"""Cached execution equivalence and shared-runtime lifetime boundaries."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch


class InferenceImportTests(unittest.TestCase):
    def test_public_import_does_not_load_training_torch_or_optional_kernels(self):
        script = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'flashinfer', 'flash_attn') or fullname.startswith('tierweave.training'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from tierweave.inference import InferenceEngine, InferenceServing, SamplingParams
assert SamplingParams().temperature == 0
"""
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True,
                                text=True, cwd=Path(__file__).resolve().parents[1], timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class InferenceEngineTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.modeling.gpt import GPTConfig, build_gpt
        self.torch = torch
        torch.manual_seed(72)
        self.config = GPTConfig(vocab_size=19, max_seq_len=24, hidden_size=8, num_heads=2, num_layers=2)
        self.model = build_gpt(self.config).eval()

    def engine(self, **kwargs):
        from tierweave.inference import InferenceEngine
        from tierweave.inference.adapters.gpt import gpt_adapter
        options = dict(num_pages=24, page_size=2, max_batch_size=3)
        options.update(kwargs)
        names = options.pop("parameter_names", None)
        dtype = options.pop("dtype", None)
        engine = InferenceEngine(gpt_adapter(self.model, dtype=dtype, parameter_names=names), **options)
        self.addCleanup(engine.close)
        return engine

    def full(self, tokens):
        with self.torch.no_grad():
            return self.model(tokens)

    def test_chunk_prefill_and_decode_match_full_forward_across_pages(self):
        tokens = self.torch.tensor([[1, 2, 5, 3, 7, 4, 9, 8]])
        expected = self.full(tokens)
        engine = self.engine()
        engine.create("first")
        parts = [engine.prefill(("first",), tokens[:, :3]), engine.prefill(("first",), tokens[:, 3:6])]
        for index in range(6, 8):
            parts.append(engine.decode(("first",), tokens[:, index:index + 1]))
        actual = self.torch.cat(parts, dim=1)
        self.torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertEqual(engine.cached_length("first"), 8)
        self.assertEqual(engine.cache.used_pages, 4)
        self.assertFalse(actual.requires_grad)
        self.assertTrue(all(entry.active_leases == 0 for entry in engine.weights.entries.values()))
        engine.release("first")
        self.assertEqual(engine.cache.used_pages, 0)

    def test_generation_transfers_only_selected_rows_and_commits_every_append(self):
        from dataclasses import replace
        from tierweave.inference import GenerationRows

        engine = self.engine()
        ids = ("a", "b", "c")
        for key in ids:
            engine.create(key)
        tokens = self.torch.tensor([[1, 2, 3], [3, 4, 6], [2, 5, 7]])
        expected = self.full(tokens)[:, -1]
        operations = engine._operations
        copies = []

        def copy_to_host(value, context):
            copies.append((tuple(value.shape), value.dtype))
            return operations.copy_to_host(value, context)

        with patch.object(engine, "_operations", replace(operations, copy_to_host=copy_to_host)):
            self.assertEqual(engine.generation_step(ids, tokens[:, :2], phase="prefill",
                                                   rows=GenerationRows()), (None, None))
            self.assertFalse(copies)
            greedy, scores = engine.generation_step(ids, tokens[:, 2:], phase="decode",
                                                    rows=GenerationRows((0, 2), (1,)))
        self.assertEqual(copies, [((2,), self.torch.int64), ((1, self.config.vocab_size), expected.dtype)])
        self.torch.testing.assert_close(greedy, expected[[0, 2]].argmax(-1))
        self.torch.testing.assert_close(scores, expected[1:2], rtol=1e-5, atol=1e-6)
        self.assertEqual(tuple(engine.cached_length(key) for key in ids), (3, 3, 3))

    def test_generation_rejects_invalid_rows_before_reserving(self):
        from tierweave.inference import GenerationRows

        engine = self.engine()
        engine.create("a")
        for rows in (None, GenerationRows((0,), (0,)), GenerationRows((0, 0)),
                     GenerationRows(sample=(1,)), GenerationRows((False,))):
            with self.subTest(rows=rows), self.assertRaises((TypeError, ValueError)):
                engine.generation_step(("a",), self.torch.tensor([[1]]), phase="decode", rows=rows)
        self.assertEqual(engine.cache.used_pages, 0)
        self.assertEqual(engine.cached_length("a"), 0)

    def test_score_selects_query_positions_before_download(self):
        from dataclasses import replace
        from tierweave.inference import ScoreSelection, TokenScores

        torch = self.torch
        engine = self.engine()
        names = ("a", "b")
        prefixes = ([4, 5], [7])
        tokens = torch.tensor([[1, 9, 6], [8, 2, 4]])
        positions = ((1, 2), (0, 0), (1, 2), (0, 1))
        expected = torch.stack([
            self.full(torch.tensor([prefixes[row] + tokens[row].tolist()]))[0, len(prefixes[row]) + offset]
            for row, offset in positions
        ])
        temperature = 1.7
        log_probs = (expected.float() / temperature).log_softmax(-1)
        ids = (3, 5, 8, 1)
        top_values, top_ids = log_probs.topk(3)
        for selection, values, indices in (
            (ScoreSelection(positions), expected, None),
            (ScoreSelection(positions, token_ids=ids, temperature=temperature),
             log_probs[torch.arange(len(positions)), list(ids)], None),
            (ScoreSelection(positions, top_k=3, temperature=temperature), top_values, top_ids),
        ):
            with self.subTest(selection=selection):
                for name, prefix in zip(names, prefixes):
                    engine.create(name)
                    engine.prefill((name,), torch.tensor([prefix]))
                copied = []
                operations = engine._operations

                def copy_to_host(value, context):
                    copied.append((tuple(value.shape), value.dtype))
                    return operations.copy_to_host(value, context)

                with patch.object(engine, "_operations", replace(operations, copy_to_host=copy_to_host)):
                    result = engine.score(names, tokens, selection=selection)
                self.assertIsInstance(result, TokenScores)
                torch.testing.assert_close(result.values, values, atol=1e-6, rtol=1e-5)
                parts = [values]
                if indices is None:
                    self.assertIsNone(result.token_ids)
                else:
                    torch.testing.assert_close(result.token_ids, indices)
                    parts.append(indices)
                self.assertCountEqual(copied, [(tuple(t.shape), t.dtype) for t in parts])
                for name, prefix in zip(names, prefixes):
                    self.assertEqual(engine.cached_length(name), len(prefix) + tokens.size(1))
                    engine.release(name)

    def test_invalid_score_keeps_cache_reusable_and_empty_score_advances_it(self):
        from tierweave.inference import ScoreSelection

        engine = self.engine()
        engine.create("a")
        tokens = self.torch.tensor([[6, 5]])
        for fields in (
            {"positions": ((0, 2),)}, {"positions": ((1, 1),)}, {"positions": ((0, -1),)},
            {"positions": ((True, 1),)}, {"token_ids": (2, 3)}, {"token_ids": (-1,)},
            {"positions": ((0, 0),) * (engine.max_batch_tokens + 1)},
            {"top_k": self.config.vocab_size + 1}, {"top_k": 2, "token_ids": (3,)},
            {"top_k": 1, "temperature": 0}, {"top_k": 1, "temperature": float("nan")},
            {"top_k": 2, "temperature": 1e-40},
            {"temperature": 2.},
        ):
            with self.subTest(fields=fields), self.assertRaises((TypeError, ValueError)):
                selection = ScoreSelection(**{"positions": ((0, 0),), **fields})
                engine.score(("a",), tokens, selection=selection)
            self.assertEqual(engine.cached_length("a"), 0)
            self.assertEqual(engine.cache.used_pages, 0)
            self.assertTrue(all(entry.active_leases == 0 for entry in engine.weights.entries.values()))
        empty = engine.score(("a",), tokens, selection=ScoreSelection(positions=(), top_k=2))
        self.assertEqual(tuple(empty.values.shape), (0, 2))
        self.assertEqual(tuple(empty.token_ids.shape), (0, 2))
        self.assertEqual(engine.cached_length("a"), 2)
        result = engine.score(("a",), self.torch.tensor([[7]]), phase="decode",
                              selection=ScoreSelection(positions=((0, 0),)))
        self.torch.testing.assert_close(result.values, self.full(self.torch.tensor([[6, 5, 7]]))[:, -1],
                                       atol=1e-6, rtol=1e-5)

    def test_score_full_runs_all_selections_without_allocating_kv(self):
        from tierweave.inference import InferenceServing, ScoreSelection

        torch = self.torch
        with patch("tierweave.inference.state.cache.allocate_kv_storage", side_effect=AssertionError("KV allocation")):
            engine = self.engine(num_pages=0, max_batch_size=2, max_batch_tokens=8)
            self.assertIsNone(engine.cache)
            self.assertEqual(dict(engine.plan.persistent_bytes)["kv_cache"], 0)
            with self.assertRaisesRegex(ValueError, "KV pages"):
                InferenceServing(engine)
            tokens = torch.tensor([[2, 4, 6], [7, 5, 3]])
            positions = ((1, 2), (0, 1), (1, 2))
            logits = self.full(tokens)
            expected = torch.stack([logits[r, c] for r, c in positions])
            normalized = (expected / .7).log_softmax(-1)
            ids = (2, 9, 5)
            top_values, top_ids = normalized.topk(3)
            for selection, values, indices in (
                (ScoreSelection(positions), expected, None),
                (ScoreSelection(positions, token_ids=ids, temperature=.7), normalized[range(3), list(ids)], None),
                (ScoreSelection(positions, top_k=3, temperature=.7), top_values, top_ids),
                (ScoreSelection((), token_ids=()), torch.empty(0), None),
            ):
                result = engine.score_full(tokens, selection=selection)
                torch.testing.assert_close(result.values, values, rtol=1e-5, atol=1e-6)
                self.assertFalse(result.values.requires_grad)
                if indices is None:
                    self.assertIsNone(result.token_ids)
                else:
                    torch.testing.assert_close(result.token_ids, indices)
            with self.assertRaises(ValueError):
                engine.score_full(tokens, selection=ScoreSelection(((1, 3),)))
            self.assertTrue(all(entry.active_leases == 0 for entry in engine.weights.entries.values()))

    def test_score_full_is_independent_of_live_prefix_and_page_capacity(self):
        from tierweave.inference import ScoreSelection

        torch = self.torch
        engine = self.engine(num_pages=1, page_size=3)
        engine.create("active")
        engine.prefill(("active",), torch.tensor([[4, 2]]))
        self.assertEqual(engine.cache.num_free_pages, 0)
        tokens = torch.tensor([[1, 3, 5, 7, 9]])
        with patch.object(engine.cache, "reserve", side_effect=AssertionError("stateless score reserved pages")):
            scores = engine.score_full(tokens, selection=ScoreSelection(((0, 4),)))
        torch.testing.assert_close(scores.values, self.full(tokens)[:, -1], rtol=1e-5, atol=1e-6)
        self.assertEqual(engine.cached_length("active"), 2)
        actual = engine.decode(("active",), torch.tensor([[8]]))
        torch.testing.assert_close(actual, self.full(torch.tensor([[4, 2, 8]]))[:, -1:], rtol=1e-5, atol=1e-6)

    def test_fork_branches_diverge_and_parent_can_be_released(self):
        torch = self.torch
        engine = self.engine(num_pages=4, page_size=2)
        engine.create("parent")
        prefix = [1, 6, 3]
        engine.prefill(("parent",), torch.tensor([prefix]))
        engine.fork("parent", ("a", "b", "c"))
        self.assertEqual(engine.cache.used_pages, 2)
        engine.release("parent")
        continuations = [7, 2, 9]
        actual = engine.decode(("a", "b", "c"), torch.tensor(continuations)[:, None])
        expected = self.full(torch.tensor([prefix + [token] for token in continuations]))[:, -1:]
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertEqual(engine.cache.used_pages, 4)
        # A second decode reads the private tail written by each branch.
        engine.release("b")
        actual = engine.decode(("c",), torch.tensor([[8]]))
        torch.testing.assert_close(actual, self.full(torch.tensor([prefix + [9, 8]]))[:, -1:], rtol=1e-5, atol=1e-6)
        for name in ("a", "c"):
            engine.release(name)
        self.assertEqual(engine.cache.used_pages, 0)

    def test_full_vocab_top_k_checks_output_budget_before_kv_reservation(self):
        from tierweave.inference import ScoreSelection, gpt_adapter, plan_inference

        capacity = dict(num_pages=4, page_size=2, max_batch_size=1, max_batch_tokens=2)
        ordinary = plan_inference(gpt_adapter(self.model), **capacity)
        engine = self.engine(**capacity, memory_budget_bytes=ordinary.accounted_bytes)
        engine.create("a")
        tokens = self.torch.tensor([[2, 4]])
        with self.assertRaises(MemoryError):
            engine.score(("a",), tokens, selection=ScoreSelection(((0, 0), (0, 1)), top_k=self.config.vocab_size))
        self.assertEqual(engine.cached_length("a"), 0)
        self.assertEqual(engine.cache.used_pages, 0)
        self.torch.testing.assert_close(engine.prefill(("a",), tokens), self.full(tokens), rtol=1e-5, atol=1e-6)

    def test_small_temperature_keeps_large_positive_tied_logits_normalized(self):
        from tierweave.inference import ScoreSelection
        from tierweave.inference.backends.generation import selected_output

        logits = self.torch.tensor([[[1000., 999., 1000.]]])
        selection = ScoreSelection(((0, 0),), top_k=2, temperature=1e-37)
        values, ids = selected_output(logits, selection, tuple(logits.shape))
        expected = (logits[:, 0].double() / selection.temperature).log_softmax(-1)
        self.assertEqual(set(ids.flatten().tolist()), {0, 2})
        self.torch.testing.assert_close(values, expected.gather(1, ids).float())

    def test_integer_score_temperature_beyond_int64_scales_as_float(self):
        from tierweave.inference import ScoreSelection
        from tierweave.inference.backends.generation import selected_output

        logits = self.torch.tensor([[[1e24, 2e24]]])
        selection = ScoreSelection(((0, 0),), token_ids=(1,), temperature=10**24)
        selection.validate(1, 1, 2, 1)
        values, _ = selected_output(logits, selection, tuple(logits.shape))
        self.torch.testing.assert_close(values, (logits[:, 0] / 1e24).log_softmax(-1)[:, 1])

    def test_device_greedy_uses_cpu_sampler_precision_ties_and_finite_checks(self):
        from tierweave.inference.backends.generation import generation_output
        from tierweave.inference import GenerationRows

        values = self.torch.tensor([[1., 1. + 1e-10], [0., -float("inf")], [float("nan"), 1.],
                                    [2., 1e100], [3., 4.]], dtype=self.torch.float64)[:, None, :]
        ids, scores = generation_output(values, GenerationRows((0, 1, 2, 3), (4,)), (5, 1, 2))
        self.assertEqual(ids.tolist(), [0, -1, -1, -1])
        self.torch.testing.assert_close(scores, values[4:, -1])
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            generation_output(values, GenerationRows(), (5, 1, 3))

    def test_ragged_prefix_batch_and_recycled_pages_are_isolated(self):
        engine = self.engine()
        for identity in ("short", "long"):
            engine.create(identity)
        engine.prefill(("short",), self.torch.tensor([[2]]))
        engine.prefill(("long",), self.torch.tensor([[4, 5, 6, 7]]))
        result = engine.prefill(("short", "long"), self.torch.tensor([[8, 9], [10, 11]]))
        expected_short = self.full(self.torch.tensor([[2, 8, 9]]))[:, -2:]
        expected_long = self.full(self.torch.tensor([[4, 5, 6, 7, 10, 11]]))[:, -2:]
        self.torch.testing.assert_close(result, self.torch.cat((expected_short, expected_long)), rtol=1e-5, atol=1e-6)
        engine.release("short")
        engine.create("new")
        result = engine.prefill(("new",), self.torch.tensor([[12, 13, 14]]))
        self.torch.testing.assert_close(result, self.full(self.torch.tensor([[12, 13, 14]])), rtol=1e-5, atol=1e-6)
        result = engine.decode(("long",), self.torch.tensor([[3]]))
        self.torch.testing.assert_close(result, self.full(self.torch.tensor([[4, 5, 6, 7, 10, 11, 3]]))[:, -1:], rtol=1e-5, atol=1e-6)

    def test_preserves_model_parameters_gradients_and_subsequent_training(self):
        tokens = self.torch.tensor([[1, 3, 2]])
        self.model.train()
        self.model(tokens).sum().backward()
        before = {name: (value, value.detach().clone(), value.grad.clone()) for name, value in self.model.named_parameters()}
        self.model.eval()
        engine = self.engine()
        engine.create("one")
        engine.prefill(("one",), tokens)
        engine.close()
        for name, value in self.model.named_parameters():
            original, data, gradient = before[name]
            self.assertIs(value, original)
            self.torch.testing.assert_close(value, data, rtol=0, atol=0)
            self.torch.testing.assert_close(value.grad, gradient, rtol=0, atol=0)
        self.model.zero_grad(set_to_none=True)
        self.model.train()
        self.model(tokens).sum().backward()
        for name, value in self.model.named_parameters():
            self.torch.testing.assert_close(value.grad, before[name][2], rtol=0, atol=0)

    def test_borrowed_weight_store_names_versions_and_tied_parameters(self):
        from tierweave.runtime.weights import WeightSpec, WeightStore
        # Default GPT exposes token and head modules; tie their actual matrices.
        self.model.head.projection.weight = self.model.embedding.token.weight
        named = dict(self.model.named_parameters())
        store = WeightStore(device="cpu")
        names = {name: "published/" + name for name in named}
        for name, value in named.items():
            store.register(WeightSpec(names[name], dtype="float32"), value.detach())
        engine = self.engine(weights=store, parameter_names=names)
        tokens = self.torch.tensor([[1, 2, 3]])
        engine.create("first")
        self.torch.testing.assert_close(engine.prefill(("first",), tokens), self.full(tokens), rtol=1e-5, atol=1e-6)
        store.restore_many({key: (entry.backing, 1) for key, entry in store.entries.items()})
        with self.assertRaisesRegex(RuntimeError, "version changed"):
            engine.decode(("first",), self.torch.tensor([[4]]))
        self.assertEqual(engine.cached_length("first"), 3)
        self.assertEqual(engine.cache.used_pages, 2)
        engine.close()
        self.assertEqual(len(store.entries), len(named))

    def test_failed_call_drains_before_rollback_and_reader_release(self):
        engine = self.engine()
        engine.create("bad")
        original_forward = self.model.head.forward
        # Install before rebuilding the engine, since implementation guards are deliberate.
        engine.close()
        def fail(hidden):
            original_forward(hidden)
            raise RuntimeError("injected model failure after KV writes")
        self.model.head.forward = fail
        engine = self.engine()
        engine.create("bad")
        close = engine.backend.close
        observations = []
        def drain():
            observations.append((engine.cache.used_pages, sum(entry.active_leases for entry in engine.weights.entries.values())))
            close()
        with patch.object(engine.backend, "close", side_effect=drain):
            with self.assertRaisesRegex(RuntimeError, "injected model failure"):
                engine.prefill(("bad",), self.torch.tensor([[1, 2, 3]]))
        self.assertGreater(observations[0][0], 0)
        self.assertGreater(observations[0][1], 0)
        self.assertEqual(engine.cache.length("bad"), 0)
        self.assertEqual(engine.cache.used_pages, 0)
        self.assertTrue(all(entry.active_leases == 0 for entry in engine.weights.entries.values()))
        with self.assertRaisesRegex(RuntimeError, "failed"):
            engine.prefill(("bad",), self.torch.tensor([[1]]))
        engine.release("bad")

    def test_input_rejection_does_not_consume_cache_or_poison_engine(self):
        engine = self.engine(num_pages=1)
        engine.create("a")
        for ids, tokens in ((("a",), self.torch.tensor([[19]])),
                            (("a", "a"), self.torch.tensor([[1], [2]])),
                            (("a",), self.torch.tensor([[1, 2, 3]]))):
            with self.assertRaises((ValueError, MemoryError)):
                engine.prefill(ids, tokens)
            self.assertEqual(engine.cache.used_pages, 0)
        engine.prefill(("a",), self.torch.tensor([[1]]))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            engine.decode(("a",), self.torch.tensor([[2, 3]]))
        engine.decode(("a",), self.torch.tensor([[2]]))
        self.assertEqual(engine.cached_length("a"), 2)

    def test_rejected_close_vote_leaves_the_engine_usable(self):
        engine = self.engine()
        with patch.object(engine, "_agree", side_effect=RuntimeError("different operations")):
            with self.assertRaisesRegex(RuntimeError, "different operations"):
                engine.close()
        engine.create("live")
        engine.prefill(("live",), self.torch.tensor([[2]]))
        self.assertEqual(engine.cached_length("live"), 1)
        engine.close()
        self.assertTrue(engine.cache.closed)

    def test_close_retries_only_unfinished_resources_after_agreement(self):
        engine = self.engine()
        engine.create("live")
        tokens = self.torch.tensor([[1]])
        engine.prefill(("live",), tokens)
        cache_backend, control, pipeline = Mock(), Mock(), Mock()
        failures = [RuntimeError(stage) for stage in ("KV", "control", "pipeline")]
        for resource, failure in zip((cache_backend, control, pipeline), failures):
            resource.close.side_effect = [failure, None]
        with patch.object(engine, "_distributed", control), patch.object(engine, "_pipeline", pipeline), \
                patch.object(engine.cache, "_backend_instances", (cache_backend,)), \
                patch.object(engine.backend, "close", wraps=engine.backend.close) as drain, \
                patch.object(engine.adapter, "close", wraps=engine.adapter.close) as retire:
            for index, failure in enumerate(failures):
                with self.assertRaises(RuntimeError) as caught:
                    engine.close()
                self.assertIs(caught.exception, failure)
                self.assertEqual(engine.cache.closed, index > 0)
                self.assertTrue(engine.weights.entries)
                with self.assertRaisesRegex(RuntimeError, "closed or failed"):
                    engine.create("new")
                with self.assertRaisesRegex(RuntimeError, "closed or failed"):
                    engine.decode(("live",), tokens)
                with self.assertRaisesRegex(RuntimeError, "closing"):
                    engine.release("live")
            engine.close()
            engine.close()
            control.agree.assert_called_once_with("close", (engine.model_version,), tokens=None, error=None)
            drain.assert_called_once_with()
            retire.assert_called_once_with()
            for resource in (cache_backend, control, pipeline):
                self.assertEqual(resource.close.call_count, 2)
        self.assertFalse(engine.weights.entries)

    def test_unconfirmed_drain_keeps_pages_and_weight_readers(self):
        engine = self.engine()
        engine.create("held")
        close = engine.backend.close
        with patch.object(engine.executor, "run", side_effect=RuntimeError("submission failed")), \
                patch.object(engine.backend, "close", side_effect=RuntimeError("drain interrupted")):
            with self.assertRaisesRegex(RuntimeError, "submission failed"):
                engine.prefill(("held",), self.torch.tensor([[1]]))
        self.assertEqual(engine.cache.used_pages, 1)
        self.assertTrue(all(entry.active_leases == 1 for entry in engine.weights.entries.values()))
        with self.assertRaisesRegex(RuntimeError, "remain retained"):
            engine.release("held")
        with self.assertRaisesRegex(RuntimeError, "remain retained"):
            engine.close()
        # End the injected failure only after independently completing the real
        # backend close. Production deliberately has no unsafe force-free API.
        close()
        reservation, lease = engine._quarantined
        reservation.rollback()
        engine.weights.release_weights(lease)
        engine._quarantined = engine._drain_error = None
        engine.close()

    def test_warm_calls_reuse_graph_and_do_not_rediscover_modules(self):
        engine = self.engine()
        engine.create("warm")
        engine.prefill(("warm",), self.torch.tensor([[1, 2]]))
        plan = engine._graph.execution_plan()
        with patch.object(self.model, "modules", side_effect=AssertionError("module discovery")):
            engine.decode(("warm",), self.torch.tensor([[3]]))
        self.assertIs(engine._graph.execution_plan(), plan)
        self.model.train()
        with self.assertRaisesRegex(RuntimeError, "mode"):
            engine.decode(("warm",), self.torch.tensor([[4]]))
        self.model.eval()
        self.model.head.projection.weight = self.torch.nn.Parameter(self.model.head.projection.weight.detach().clone())
        with self.assertRaisesRegex(RuntimeError, "structure"):
            engine.decode(("warm",), self.torch.tensor([[4]]))


if __name__ == "__main__":
    unittest.main()
