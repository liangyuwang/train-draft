"""Cached execution equivalence and shared-runtime lifetime boundaries."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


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
