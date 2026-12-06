"""Physical weight slots, output precision and KV/buffer storage are independent."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class MixedInferencePrecisionTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.core.model_state import KVCacheSpec
        from tierweave.inference.contracts import ModelLimits

        self.torch = torch
        self.spec = KVCacheSpec("history", 1, 2)
        self.limits = ModelLimits(3, 16)
        observed = self.observed = []

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.table = torch.nn.Parameter(torch.arange(6).reshape(3, 2).to(torch.bfloat16))
                # Physical FP4-sized bytes differ from the logical [2, 2] matrix.
                self.packed = torch.nn.Parameter(torch.tensor([[0x21], [0x43]], dtype=torch.uint8),
                                                 requires_grad=False)
                self.packed_alias = self.packed
                self.fp8 = torch.nn.Parameter(torch.ones(2, 2).to(torch.float8_e4m3fn), requires_grad=False)
                self.weight_scale = torch.nn.Parameter(torch.tensor(0.125), requires_grad=False)
                self.register_buffer("offset", torch.tensor(0.25))
                self.register_buffer("offset_alias", self.offset)
                self.register_buffer("indices", torch.tensor([0, 1]))

            def forward(self, tokens, *, positions, cache):
                observed.append((self.table.dtype, self.packed.dtype, self.fp8.dtype,
                                 self.weight_scale.dtype, self.offset.dtype, self.indices.dtype,
                                 self.packed is self.packed_alias, self.offset is self.offset_alias))
                rows = self.packed[:, 0]
                matrix = torch.stack((rows & 15, rows >> 4), dim=-1).float() + self.fp8.float()
                hidden = self.table[tokens].float() @ matrix * self.weight_scale + self.offset.float()
                state = cache["history"]
                state.append(hidden.unsqueeze(2).to(state.dtype), hidden.unsqueeze(2).to(state.dtype))
                return torch.cat((hidden, hidden.sum(dim=-1, keepdim=True)), dim=-1)

        self.model = Model().eval()

    def adapter(self, model=None, **options):
        from tierweave.inference.adapters.functional import TorchModelAdapter

        defaults = dict(output_dtype=self.torch.float32, cache_dtype=self.torch.float16)
        defaults.update(options)
        return TorchModelAdapter(self.model if model is None else model, limits=self.limits,
                                 cache_specs=(self.spec,), **defaults)

    def values(self):
        return {name: value.detach().clone() for name, value in self.model.named_parameters()}

    def test_actual_parameter_slots_load_without_casting_raw_payloads_or_scales(self):
        from tierweave.inference.weights import load_weights

        torch = self.torch
        source = self.values()
        adapter = self.adapter(parameter_names={name: "stored/" + name for name in source})
        store = load_weights(adapter, source, device="cpu")
        self.addCleanup(store.entries.clear)
        self.assertNotIn("packed_alias", adapter.parameters)
        self.assertEqual(store.entries["stored/packed"].backing.shape, (2, 1))
        for name, value in source.items():
            entry = store.entries["stored/" + name]
            self.assertEqual(entry.backing.dtype, value.dtype)
            self.assertEqual(entry.gpu_weight.dtype, value.dtype)
            torch.testing.assert_close(entry.backing.float(), value.float(), rtol=0, atol=0)
            self.assertNotEqual(entry.backing.data_ptr(), value.data_ptr())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pt"
            torch.save(source, path)
            loaded = load_weights(adapter, path, device="cpu")
            self.addCleanup(loaded.entries.clear)
            self.assertEqual(loaded.entries["stored/fp8"].backing.dtype, torch.float8_e4m3fn)

    def test_dense_defaults_and_explicit_parameter_overrides_do_not_cast_buffers(self):
        from tierweave.runtime.backends.device import prepare_device_operations

        torch = self.torch
        adapter = self.adapter(dtype=torch.float16, parameter_dtypes={"weight_scale": torch.float32})
        self.assertEqual(adapter.parameter_dtypes, {
            "table": torch.float16, "packed": torch.uint8,
            "fp8": torch.float8_e4m3fn, "weight_scale": torch.float32})
        adapter.prepare(prepare_device_operations("cpu"))
        self.addCleanup(adapter.close)
        self.assertEqual(adapter._buffers["offset"].dtype, torch.float32)
        self.assertEqual(adapter._buffers["indices"].dtype, torch.int64)
        self.assertIs(adapter._buffers["offset"], adapter._buffers["offset_alias"])
        self.assertFalse(hasattr(adapter, "dtype"))
        with self.assertRaises(TypeError):
            adapter.parameter_dtypes["packed"] = torch.float32

        changed = self.adapter(buffer_dtypes={"offset": torch.float64})
        changed.prepare(prepare_device_operations("cpu"))
        self.addCleanup(changed.close)
        self.assertEqual(changed._buffers["offset"].dtype, torch.float64)
        self.assertIs(changed._buffers["offset"], changed._buffers["offset_alias"])
        self.assertEqual(self.model.offset.dtype, torch.float32)

    def test_mixed_and_raw_only_models_need_explicit_output_and_cache_precision(self):
        from tierweave.inference.adapters.functional import TorchModelAdapter

        torch = self.torch
        raw = torch.nn.Module().eval()
        raw.register_parameter("packed", torch.nn.Parameter(torch.ones(2, dtype=torch.uint8), requires_grad=False))
        for model in (self.model, raw):
            for settings in ({}, {"output_dtype": torch.float32}, {"cache_dtype": torch.float16}):
                with self.subTest(model=type(model), settings=settings):
                    with self.assertRaisesRegex(ValueError, "explicit"):
                        TorchModelAdapter(model, limits=self.limits, cache_specs=(self.spec,), **settings)
            self.adapter(model)
        plain = torch.nn.Linear(2, 3).eval()
        inferred = TorchModelAdapter(plain, limits=self.limits, cache_specs=(self.spec,))
        self.assertEqual(inferred.output_dtype, torch.float32)
        self.assertEqual(inferred.cache_dtype, torch.float32)

    def test_override_keys_use_canonical_names_and_reject_invalid_dtypes(self):
        torch = self.torch
        for settings in (
            {"parameter_dtypes": {"packed_alias": torch.uint8}},
            {"parameter_dtypes": {"unknown": torch.float16}},
            {"parameter_dtypes": {"table": "float16"}},
            {"parameter_dtypes": {"packed": torch.int64}},
            {"buffer_dtypes": {"offset_alias": torch.float64}},
            {"buffer_dtypes": {"offset": "float32"}},
            {"output_dtype": torch.uint8}, {"cache_dtype": torch.float8_e4m3fn},
        ):
            with self.subTest(settings=settings), self.assertRaises((ValueError, TypeError)):
                self.adapter(**settings)

    def test_raw_source_dtype_and_late_shape_errors_fail_before_store_allocation(self):
        from tierweave.inference.weights import load_weights

        torch = self.torch
        adapter, source = self.adapter(), self.values()
        malformed = (
            {**source, "packed": source["packed"].float()},
            {**source, "fp8": source["fp8"].to(torch.float8_e5m2)},
            {**source, "weight_scale": source["weight_scale"].to(torch.uint8)},
            {**source, "weight_scale": torch.ones(2)},
        )
        with patch("tierweave.inference.weights.WeightStore", side_effect=AssertionError("allocated")):
            for values in malformed:
                with self.subTest(dtypes={name: value.dtype for name, value in values.items()}):
                    with self.assertRaises(ValueError):
                        load_weights(adapter, values, device="cpu")

    def test_execution_uses_independent_logits_kv_and_parameter_precisions_on_warm_calls(self):
        from tierweave.inference.engine.execution import InferenceEngine

        torch = self.torch
        originals = dict(self.model.named_parameters(remove_duplicate=False))
        engine = InferenceEngine(self.adapter(), device="cpu", num_pages=4, page_size=2)
        self.addCleanup(engine.close)
        self.assertFalse(hasattr(engine, "dtype"))
        self.assertEqual(engine.cache.dtype, torch.float16)
        self.assertTrue(all(tensor.dtype == torch.float16 for tensor in engine.cache._storage.tensors.values()))
        engine.create("sequence")
        first = engine.prefill(("sequence",), torch.tensor([[0, 1]]))
        with patch.object(self.model, "named_parameters", side_effect=AssertionError("parameter discovery")), \
                patch.object(self.model, "named_modules", side_effect=AssertionError("module discovery")), \
                patch.object(torch.func, "functional_call", side_effect=AssertionError("generic injection")):
            second = engine.decode(("sequence",), torch.tensor([[2]]))
        table = originals["table"].float()
        matrix = torch.tensor([[2., 3.], [4., 5.]])
        expected_hidden = table @ matrix * originals["weight_scale"] + self.model.offset
        expected = torch.cat((expected_hidden, expected_hidden.sum(-1, keepdim=True)), -1).unsqueeze(0)
        result = torch.cat((first, second), dim=1)
        self.assertEqual(result.dtype, torch.float32)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        self.assertEqual(self.observed, [(torch.bfloat16, torch.uint8, torch.float8_e4m3fn,
                                        torch.float32, torch.float32, torch.int64, True, True)] * 2)
        self.assertEqual(engine.cached_length("sequence"), 3)
        self.assertTrue(all(entry.active_leases == 0 for entry in engine.weights.entries.values()))
        for name, value in self.model.named_parameters(remove_duplicate=False):
            self.assertIs(value, originals[name])
        self.model.register_buffer("new_buffer", torch.ones(1))
        with self.assertRaisesRegex(RuntimeError, "structure"):
            engine.decode(("sequence",), torch.tensor([[1]]))
        self.assertEqual(engine.cached_length("sequence"), 3)

    def test_borrowed_store_is_validated_against_each_physical_parameter_dtype(self):
        from tierweave.inference.engine.execution import InferenceEngine
        from tierweave.inference.weights import load_weights

        torch = self.torch
        store = load_weights(self.adapter(), self.values(), device="cpu")
        self.addCleanup(store.entries.clear)
        store.entries["weight_scale"].backing = store.entries["weight_scale"].backing.to(torch.float16)
        with self.assertRaisesRegex(ValueError, "Incompatible compute weight"):
            InferenceEngine(self.adapter(), device="cpu", weights=store, num_pages=4, page_size=2)
        self.assertTrue(store.entries)

    def test_output_dtype_mismatch_is_rejected_before_cache_publication(self):
        from tierweave.inference.engine.execution import InferenceEngine

        engine = InferenceEngine(self.adapter(output_dtype=self.torch.bfloat16), device="cpu", num_pages=4, page_size=2)
        self.addCleanup(engine.close)
        engine.create("sequence")
        with self.assertRaisesRegex(ValueError, "logits"):
            engine.prefill(("sequence",), self.torch.tensor([[1]]))
        self.assertEqual(engine.cache.length("sequence"), 0)

    def test_gpt_chunked_prefill_and_decode_accept_independent_floating_kv_storage(self):
        from tierweave.inference.adapters import gpt_adapter
        from tierweave.inference.engine.execution import InferenceEngine
        from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt

        torch = self.torch
        config = GPTConfig(vocab_size=19, hidden_size=8, num_heads=2, num_layers=1, max_seq_len=16)
        tokens = torch.tensor([[1, 4, 2, 5]])
        for attention in ("sdpa", "eager"):
            for activation_dtype, cache_dtype in ((torch.bfloat16, torch.float16),
                                                   (torch.float16, torch.bfloat16)):
                with self.subTest(attention=attention, activation=activation_dtype, cache=cache_dtype):
                    torch.manual_seed(7)
                    model = build_gpt(config, GPTComponents(attention=attention)).to(activation_dtype).eval()
                    with torch.inference_mode():
                        expected = model(tokens)
                    adapter = gpt_adapter(model, cache_dtype=cache_dtype)
                    with InferenceEngine(adapter, device="cpu", num_pages=4, page_size=2) as engine:
                        engine.create("sequence")
                        parts = (engine.prefill(("sequence",), tokens[:, :2]),
                                 engine.prefill(("sequence",), tokens[:, 2:3]),
                                 engine.decode(("sequence",), tokens[:, 3:]))
                        self.assertEqual(engine.cache.dtype, cache_dtype)
                        self.assertEqual(adapter.output_dtype, activation_dtype)
                        self.assertEqual(engine.cached_length("sequence"), 4)
                        result = torch.cat(parts, dim=1)
                        self.assertEqual(result.dtype, activation_dtype)
                        torch.testing.assert_close(result, expected, rtol=0.025, atol=0.025)

    def test_gpt_custom_head_output_is_independent_from_weights_and_cache(self):
        from tierweave.inference.adapters import gpt_adapter
        from tierweave.inference.engine.execution import InferenceEngine
        from tierweave.modeling.gpt import GPTConfig, build_gpt

        torch = self.torch

        class FloatHead(torch.nn.Linear):
            component_input_dtype = "bfloat16"
            component_output_dtype = "float32"

            def forward(self, hidden):
                return super().forward(hidden).float()

        config = GPTConfig(vocab_size=19, hidden_size=8, num_heads=2, num_layers=1, max_seq_len=16)
        model = build_gpt(config).to(torch.bfloat16).eval()
        model.head.projection = FloatHead(8, 19, bias=False, dtype=torch.bfloat16).eval()
        adapter = gpt_adapter(model, cache_dtype=torch.float16)
        self.assertEqual(adapter.output_dtype, torch.float32)
        self.assertEqual(set(adapter.parameter_dtypes.values()), {torch.bfloat16})
        with InferenceEngine(adapter, device="cpu", num_pages=4, page_size=2) as engine:
            engine.create("sequence")
            result = engine.prefill(("sequence",), torch.tensor([[1, 2]]))
            self.assertEqual(result.dtype, torch.float32)
            self.assertEqual(engine.cache.dtype, torch.float16)

    def test_gpt_rejects_unsupported_kv_or_known_head_output_before_preparation(self):
        from tierweave.inference.adapters import gpt_adapter
        from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt

        torch = self.torch
        config = GPTConfig(vocab_size=19, hidden_size=8, num_heads=2, num_layers=1, max_seq_len=16)
        model = build_gpt(config).to(torch.bfloat16).eval()
        with self.assertRaisesRegex(ValueError, "cache_dtype"):
            gpt_adapter(model, cache_dtype=torch.float8_e4m3fn)
        with self.assertRaisesRegex(ValueError, "head contract"):
            gpt_adapter(model, output_dtype=torch.float32)
        flashinfer = build_gpt(config, GPTComponents(attention="flashinfer")).to(torch.bfloat16).eval()
        with self.assertRaisesRegex(ValueError, "matching query and KV"):
            gpt_adapter(flashinfer, cache_dtype=torch.float16)


if __name__ == "__main__":
    unittest.main()
