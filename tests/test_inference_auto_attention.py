"""Preparation-time selection, bounded graphs and explicit override semantics."""
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class AutoAttentionInferenceTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.runtime.backends.device import prepare_device_operations
        self.torch = torch
        self.operations = prepare_device_operations("cpu")

    def adapter(self, attention="auto", **options):
        from tierweave.inference import gpt_adapter
        from tierweave.modeling.gpt import GPTConfig, GPTComponents, build_gpt
        model = build_gpt(GPTConfig(vocab_size=19, max_seq_len=16, hidden_size=64,
            num_heads=1, num_layers=2, intermediate_size=64), GPTComponents(attention=attention))
        return gpt_adapter(model.eval(), dtype=self.torch.bfloat16, **options)

    def resolve(self, adapter, **capacity):
        return adapter.resolve_execution(self.operations,
            **dict(num_pages=8, page_size=2, max_batch_size=6, **capacity))

    def test_preview_does_not_probe_and_resolution_is_bounded_and_cached(self):
        adapter = self.adapter()
        with patch("tierweave.inference.backends.flashinfer.supports_auto", side_effect=AssertionError("probe")):
            self.assertIsNone(adapter.memory_requirements(num_pages=8, page_size=2)["cache.auto"])
        with patch("tierweave.inference.backends.flashinfer.supports_auto", return_value=True) as probe:
            description = self.resolve(adapter)
            self.assertEqual(description[1], (1, 2, 4, 6))
            self.assertEqual(self.resolve(adapter), description)
            probe.assert_called_once()  # compatible layers share selection
        requirements = adapter.memory_requirements(num_pages=8, page_size=2)
        self.assertNotIn("cache.auto", requirements)
        self.assertEqual(requirements["decode_graph.payload"], 13 * (16 + 19 * 2))
        with self.assertRaisesRegex(ValueError, "rebuild"):
            adapter.resolve_execution(self.operations, num_pages=9, page_size=2, max_batch_size=6)

    def test_cpu_default_falls_back_and_explicit_sdpa_does_not_probe(self):
        adapter = self.adapter()
        self.assertEqual(self.resolve(adapter), ((), ()))
        self.assertEqual(adapter.memory_requirements(num_pages=8, page_size=2), {"frozen_buffers": 0})
        fixed = self.adapter("sdpa")
        with patch("tierweave.inference.backends.flashinfer.supports_auto", side_effect=AssertionError("probe")):
            self.assertEqual(self.resolve(fixed), ())
        with self.assertRaisesRegex(ValueError, "selected"):
            self.adapter("sdpa", backend_options={"flashinfer": {"workspace_bytes": 256}})

    def test_graph_opt_out_and_exact_shapes_preserve_attention_selection(self):
        for batches in ((), (1, 3)):
            with self.subTest(batches=batches):
                adapter = self.adapter(decode_graph_batch_sizes=batches)
                with patch("tierweave.inference.backends.flashinfer.supports_auto", return_value=True):
                    description = self.resolve(adapter)
                self.assertTrue(description[0])
                self.assertEqual(description[1], batches)
        adapter = self.adapter(decode_graph_batch_sizes=(1,))
        with self.assertRaisesRegex(ValueError, "eligible FlashInfer"):
            self.resolve(adapter)

    def test_unsupported_precision_and_compiled_models_do_not_probe(self):
        # A distinct KV precision cannot be silently converted for FlashInfer.
        adapter = self.adapter(cache_dtype=self.torch.float32)
        with patch("tierweave.inference.backends.flashinfer.supports_auto", side_effect=AssertionError("probe")):
            self.assertEqual(self.resolve(adapter), ((), ()))
        with patch("tierweave.runtime.backends.module.ParameterInjection.has_compiled_call", return_value=True):
            adapter = self.adapter()
        with patch("tierweave.inference.backends.flashinfer.supports_auto", side_effect=AssertionError("probe")):
            self.assertEqual(self.resolve(adapter), ((), ()))

    def test_model_parallel_automatic_selection_stays_explicit(self):
        adapter = self.adapter()
        adapter.parallel = object()  # selection policy only; no native group used
        with patch.object(adapter, "check"), patch("tierweave.inference.backends.flashinfer.supports_auto",
                side_effect=AssertionError("probe")):
            self.assertEqual(self.resolve(adapter), ())
        self.assertFalse(adapter._prepare_backends(self.operations))

    def test_compilation_change_between_adaptation_and_selection_is_rejected(self):
        adapter = self.adapter()
        adapter.module._compiled_call_impl = lambda *args, **kwargs: None
        with patch("tierweave.inference.backends.flashinfer.supports_auto", side_effect=AssertionError("probe")):
            with self.assertRaises((RuntimeError, ValueError)):
                self.resolve(adapter)

    def test_retained_weights_preserve_native_attention_and_decline_model_capture(self):
        adapter = self.adapter()
        adapter.bind_weight_residency(all_resident=False)
        with patch("tierweave.inference.backends.flashinfer.supports_auto", return_value=True):
            selected, batches = self.resolve(adapter)
            self.assertTrue(selected)
            self.assertEqual(batches, ())
            self.assertEqual(self.resolve(adapter), (selected, batches))
        with self.assertRaisesRegex(ValueError, "residency changed"):
            adapter.bind_weight_residency(all_resident=True)
        explicit = self.adapter(decode_graph_batch_sizes=(1,))
        explicit.bind_weight_residency(all_resident=False)
        with self.assertRaisesRegex(ValueError, "resident weight storage"):
            self.resolve(explicit)

    def test_invalid_options_and_setup_failure_are_not_silently_ignored(self):
        with self.assertRaisesRegex(TypeError, "model adapter option"):
            self.adapter(backend_options={"flashinfer": {"decode_graph_batch_sizes": (1,)}})
        for key in ("max_batch_size", "max_seq_len"):
            with self.subTest(key=key), self.assertRaisesRegex(TypeError, "engine and model"):
                self.adapter(backend_options={"flashinfer": {key: 1}})
        adapter = self.adapter(decode_graph_batch_sizes=(7,))
        with patch("tierweave.inference.backends.flashinfer.supports_auto", return_value=True), \
                self.assertRaisesRegex(ValueError, "batch capacity"):
            self.resolve(adapter)
        for options in ({"workspace_bytes": 0}, {"misspelled_option": 1}):
            with self.subTest(options=options):
                adapter = self.adapter(backend_options={"flashinfer": options})
                with self.assertRaises((ValueError, TypeError)):
                    self.resolve(adapter)
        adapter = self.adapter()
        with patch("tierweave.inference.backends.flashinfer.supports_auto", side_effect=RuntimeError("broken probe")):
            with self.assertRaisesRegex(RuntimeError, "broken probe"):
                self.resolve(adapter)
        self.assertIsNone(adapter._resolved_execution)

    def test_engine_resolves_before_budget_and_native_allocation(self):
        from tierweave.inference import InferenceEngine
        adapter = self.adapter()
        with patch("tierweave.inference.backends.flashinfer.supports_auto", return_value=True), \
                patch("tierweave.inference.backends.flashinfer.FlashInferBackend", side_effect=AssertionError("allocation")):
            with self.assertRaisesRegex(MemoryError, "budget"):
                InferenceEngine(adapter, num_pages=8, page_size=2, memory_budget_bytes=1)
        self.assertIn("decode_graph.payload", adapter.memory_requirements(num_pages=8, page_size=2))

    def test_selected_backend_runs_through_real_cache_transactions(self):
        from tierweave.inference import InferenceEngine
        torch, calls = self.torch, []
        class Backend:
            nbytes = 0
            def __init__(self, spec, dtype, operations, **options):
                calls.append(("prepare", options))
            def prepare_cache(self, *args):
                pass
            def close(self):
                pass
            def plan_metadata(self, batch):
                pass
            def run(self, state, q, k, v):
                calls.append(("run", state.batch.phase))
                state.append(k, v)
                keys, values, valid = state.read()
                mask = valid[:, None, None, :] & (torch.arange(keys.shape[1])[None, None, None, :]
                                                       <= state.positions[:, None, :, None])
                return torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2), attn_mask=mask).transpose(1, 2)
        auto, baseline = self.adapter(decode_graph_batch_sizes=()), self.adapter("sdpa")
        baseline.module.load_state_dict(auto.module.state_dict())
        with patch("tierweave.inference.backends.flashinfer.supports_auto", return_value=True), \
                patch("tierweave.inference.backends.flashinfer.FlashInferBackend", Backend):
            first = InferenceEngine(auto, num_pages=8, page_size=2, max_batch_size=3)
        second = InferenceEngine(baseline, num_pages=8, page_size=2, max_batch_size=3)
        self.addCleanup(first.close)
        self.addCleanup(second.close)
        self.assertEqual(calls, [("prepare", {"decode_graph_batch_sizes": ()})])
        for engine in (first, second):
            engine.create("one")
        for operation, tokens in (("prefill", torch.tensor([[1, 2]])), ("decode", torch.tensor([[3]])),
                                  ("decode", torch.tensor([[4]]))):
            torch.testing.assert_close(getattr(first, operation)(("one",), tokens),
                                       getattr(second, operation)(("one",), tokens), rtol=0, atol=0)
        self.assertEqual(calls[1:], [("run", "prefill")] * 2 + [("run", "decode")] * 4)
        with patch("tierweave.inference.backends.flashinfer.supports_auto", side_effect=AssertionError("warm probe")):
            first.decode(("one",), torch.tensor([[5]]))
