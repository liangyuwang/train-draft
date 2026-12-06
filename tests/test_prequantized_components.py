"""Prequantized tensor slots and explicit encoded activation call boundaries."""
from contextlib import contextmanager
from functools import partial
from importlib import util
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import weakref


BACKEND = "tierweave.modeling.backends.flashinfer_linear"


class QuantizedMetadataTests(unittest.TestCase):
    def test_registration_is_lazy_and_ports_are_independent(self):
        script = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch','flashinfer','triton'):
            raise AssertionError(fullname)
sys.meta_path.insert(0,Guard())
from tierweave.modeling.gpt.components import get_component_info
for kind in ('attention','head','mlp'):
    for precision in ('fp8','nvfp4'):
        suffixes = ('_gelu','_swiglu') if kind=='mlp' else ('',)
        for suffix in suffixes:
            info=get_component_info(kind, f'flashinfer_{precision}_quantized{suffix}')
            assert info.parameter_schema and info.parameter_layout_kind=='direct'
            for contract in info.contracts:
                assert contract.modes==('prefill','decode') and contract.backward is None
                ports=contract.forward.inputs
                assert ports['weight']==('float8_e4m3fn' if precision=='fp8' else 'uint8')
                assert ports['weight_scale']==('float32' if precision=='fp8' else 'float8_e4m3fn')
                assert contract.forward.outputs['activation'] in ('float16','bfloat16')
                if precision=='nvfp4': assert ports['weight_global_scale']=='float32'
                if kind=='attention': assert ports['activation'] in ('float16','bfloat16')
"""
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parents[1], timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(util.find_spec("torch"), "PyTorch is unavailable")
class PrequantizedComponentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        old = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)

    def setUp(self):
        from tierweave.modeling.gpt import GPTConfig

        self.config = GPTConfig(vocab_size=137, hidden_size=128, num_heads=4, num_layers=1,
                                intermediate_size=256, max_seq_len=16, bias=False)
        self.operations = SimpleNamespace(device=self.torch.device("cpu"))

    def bmm(self, a, b, a_scale, b_scale, dtype, **kwargs):
        self.assertEqual(kwargs, {"backend": "cutlass"})
        return ((a.float() * a_scale).bmm(b.float() * b_scale)).to(dtype)

    @contextmanager
    def fp8_library(self):
        with mock.patch(BACKEND + "._check_device"), \
                mock.patch(BACKEND + "._load_kernels", return_value=(self.bmm, None, None)):
            yield

    def backend(self, outputs=137, *, input_dtype=None, output_dtype=None):
        from tierweave.modeling.backends.flashinfer_linear import FlashInferLinearBackend

        with self.fp8_library():
            backend = FlashInferLinearBackend("flashinfer_fp8", 128, outputs,
                                             output_dtype or self.torch.bfloat16, self.operations.device,
                                             quantized=True, input_dtype=input_dtype)
        self.addCleanup(backend.close)
        return backend

    def test_physical_parameters_have_explicit_storage_schema(self):
        from tierweave.modeling.gpt.components import flashinfer_fp8_quantized_head, flashinfer_nvfp4_quantized_head

        torch = self.torch
        for factory, storage in ((flashinfer_fp8_quantized_head, torch.float8_e4m3fn),
                                 (flashinfer_nvfp4_quantized_head, torch.uint8)):
            module = factory(self.config, output_dtype="float16")
            self.assertIsInstance(module, torch.nn.Linear)
            self.assertEqual((module.in_features, module.out_features), (128, 137))
            self.assertEqual(module.weight.shape, (256, 128 if storage == torch.float8_e4m3fn else 64))
            self.assertEqual(module.weight.dtype, storage)
            self.assertEqual(dict(module.parameter_storage_dtypes),
                             {key: str(value.dtype).removeprefix("torch.") for key, value in module.named_parameters()})
            self.assertFalse(any(value.requires_grad for value in module.parameters()))
            self.assertEqual(module.component_input_dtype, "float16")
            self.assertEqual(module.component_output_dtype, "float16")
            self.assertEqual(module.component_weight_dtype, str(storage).removeprefix("torch."))
            self.assertEqual(dict(module.named_buffers()), {})

    def test_fp8_encoded_input_and_weight_bypass_quantization_and_preserve_hooks(self):
        from tierweave.modeling.gpt.components import flashinfer_fp8_quantized_head
        from tierweave.modeling.gpt.components.utils import bind_component_kernels

        torch = self.torch
        for output_dtype in (torch.float16, torch.bfloat16):
            backend = self.backend(input_dtype=torch.float8_e4m3fn, output_dtype=output_dtype)
            module = flashinfer_fp8_quantized_head(self.config, output_dtype=str(output_dtype).removeprefix("torch."),
                                                  input_dtype="float8_e4m3fn").eval()
            logical = torch.randn(137, 128, dtype=output_dtype) * 0.04
            prepared = backend.prepare_weight(logical)
            with torch.no_grad():
                for name, value in prepared.items():
                    getattr(module, name).copy_(value)
            a_scale = torch.tensor([0.02])
            encoded = torch.randn(2, 3, 128).to(torch.float8_e4m3fn)
            hooks = []
            module.register_forward_pre_hook(lambda *args: hooks.append("pre"))
            module.register_forward_hook(lambda *args: hooks.append("post"))
            with torch.no_grad(), bind_component_kernels({id(module): backend.run}), \
                    mock.patch.object(backend, "_encode", side_effect=AssertionError("quantized again")):
                output = module(encoded, input_scale=a_scale)
                again = module(encoded, input_scale=a_scale * 2)
            expected = ((encoded.float() * a_scale) @ (module.weight.float() * module.weight_scale).t())[..., :137]
            torch.testing.assert_close(output, expected.to(output_dtype), rtol=0, atol=0)
            torch.testing.assert_close(again, (expected * 2).to(output_dtype), rtol=0, atol=0)
            self.assertEqual(hooks, ["pre", "post", "pre", "post"])
            self.assertEqual(backend.nbytes, 0)  # Borrowed weight slots already belong to WeightStore.

    def test_only_float_activations_are_quantized_and_sources_not_retained(self):
        torch = self.torch
        backend = self.backend()
        slots = backend.prepare_weight(torch.randn(137, 128, dtype=torch.bfloat16) * 0.03)
        hidden = torch.randn(3, 128, dtype=torch.bfloat16)
        references = [weakref.ref(value) for value in (*slots.values(), hidden)]
        original = backend._encode
        shapes = []

        def encode(value):
            shapes.append(tuple(value.shape))
            return original(value)

        with torch.no_grad(), mock.patch.object(backend, "_encode", encode):
            backend.run(hidden, **slots)
            backend.run(hidden, **slots)
        self.assertEqual(shapes, [(3, 128), (3, 128)])
        del slots, hidden
        self.assertTrue(all(value() is None for value in references))

    def test_payload_and_each_scale_invalidation(self):
        torch = self.torch
        for name in ("weight", "weight_scale"):
            for replace in (False, True):
                backend = self.backend()
                slots = backend.prepare_weight(torch.randn(137, 128, dtype=torch.bfloat16))
                hidden = torch.randn(1, 128, dtype=torch.bfloat16)
                with torch.no_grad():
                    backend.run(hidden, **slots)
                    if replace:
                        slots[name] = slots[name].clone()
                    else:
                        slots[name].copy_(torch.zeros_like(slots[name]))
                    with self.assertRaisesRegex(RuntimeError, "weight changed"):
                        backend.run(hidden, **slots)

    def test_nvfp4_encoded_slots_use_native_layout_and_dequant_scale_direction(self):
        from tierweave.modeling.backends.flashinfer_linear import FlashInferLinearBackend

        torch = self.torch
        interleaves = []

        def interleave(value):
            interleaves.append(tuple(value.shape))
            return value.clone().reshape(-1)

        def gemm(a, b, a_sf, b_sf, *, alpha, out_dtype, **kwargs):
            self.assertEqual(a.shape, (3, 64))
            self.assertEqual(b.shape, (64, 256))
            self.assertEqual((a_sf.ndim, b_sf.ndim), (1, 1))
            self.assertEqual(a_sf.numel(), 3 * 8)
            self.assertEqual(b_sf.numel(), 256 * 8)
            self.assertEqual(alpha.item(), 0.125 * 0.25)
            self.assertEqual(kwargs["backend"], "cutlass")
            return torch.ones(3, 256, dtype=out_dtype)

        with mock.patch(BACKEND + "._check_device"), \
                mock.patch(BACKEND + "._load_kernels", return_value=(gemm, None, None)), \
                mock.patch(BACKEND + "._load_quantized_helpers", return_value=(interleave, None)):
            backend = FlashInferLinearBackend("flashinfer_nvfp4", 128, 137, torch.bfloat16, self.operations.device,
                                             quantized=True, input_dtype=torch.uint8)
        self.addCleanup(backend.close)
        slots = {"weight": torch.zeros(256, 64, dtype=torch.uint8),
                 "weight_scale": torch.ones(256, 8, dtype=torch.float8_e4m3fn),
                 "weight_global_scale": torch.tensor([0.25])}
        source_refs = [weakref.ref(value) for value in slots.values()]
        hidden = torch.zeros(3, 64, dtype=torch.uint8)
        scales = torch.ones(3, 8, dtype=torch.float8_e4m3fn)
        with torch.no_grad(), mock.patch.object(backend, "_encode", side_effect=AssertionError("quantized again")):
            for _ in range(2):
                output = backend.run(hidden, **slots, input_scale=scales, input_global_scale=torch.tensor([0.125]))
                self.assertEqual(output.shape, (3, 137))
        self.assertEqual(interleaves, [(256, 8), (3, 8), (3, 8)])
        self.assertEqual(backend.nbytes, 256 * 8)
        derived = weakref.ref(backend._scale)
        del slots
        self.assertTrue(all(value() is None for value in source_refs))
        backend.close()
        self.assertIsNone(derived())
        self.assertEqual(backend.nbytes, 0)

    def test_ffn_explicit_input_scales_reach_gate_up_and_float_intermediate(self):
        from tierweave.modeling.gpt.components import flashinfer_fp8_quantized_gelu_mlp, flashinfer_fp8_quantized_swiglu_mlp
        from tierweave.modeling.gpt.components.utils import bind_component_kernels
        from tierweave.modeling.backends.flashinfer_linear import FlashInferLinearBackend

        torch = self.torch
        for factory in (flashinfer_fp8_quantized_gelu_mlp, flashinfer_fp8_quantized_swiglu_mlp):
            module = factory(self.config, input_dtype="float8_e4m3fn").eval()
            kernels, seen = {}, []
            for path, projection in module.named_modules():
                if not getattr(projection, "projection_quantized", False):
                    continue
                with self.fp8_library():
                    backend = FlashInferLinearBackend("flashinfer_fp8", projection.in_features, projection.out_features,
                                                     torch.bfloat16, self.operations.device, quantized=True,
                                                     input_dtype=projection.projection_input_dtype)
                self.addCleanup(backend.close)
                slots = backend.prepare_weight(torch.randn(projection.out_features, projection.in_features,
                                                           dtype=torch.bfloat16) * 0.02)
                with torch.no_grad():
                    for name, value in slots.items():
                        getattr(projection, name).copy_(value)

                def call(hidden, weight, bias, *, run=backend.run, name=path, **kwargs):
                    seen.append((name, hidden.dtype, kwargs["input_scale"] is not None))
                    return run(hidden, weight, bias, **kwargs)

                kernels[id(projection)] = call
            with torch.no_grad(), bind_component_kernels(kernels):
                result = module(torch.randn(2, 128).to(torch.float8_e4m3fn), input_scale=torch.tensor([0.1]))
            self.assertEqual(result.shape, (2, 128))
            self.assertEqual(result.dtype, torch.bfloat16)
            self.assertTrue(all(dtype == (torch.bfloat16 if name == "down" else torch.float8_e4m3fn)
                                and has_scale == (name != "down") for name, dtype, has_scale in seen))

    def test_use_components_selects_real_slots_and_attention_rejects_encoded_boundary(self):
        from tierweave.modeling.gpt import build_gpt, build_sequential_gpt
        from tierweave.modeling.gpt.components import (
            use_components, flashinfer_fp8_quantized_attention, flashinfer_fp8_quantized_head,
        )

        construct = use_components(attention="flashinfer_fp8_quantized", mlp="flashinfer_nvfp4_quantized_swiglu",
                                   head=partial(flashinfer_fp8_quantized_head, output_dtype="float16"))(build_sequential_gpt)
        model = build_gpt(self.config, model_factory=construct)
        attention, mlp, head = model.blocks[0].attention, model.blocks[0].mlp, model.head.projection
        self.assertEqual(attention.component_weight_dtype, "float8_e4m3fn")
        self.assertEqual(mlp.component_weight_dtype, "uint8")
        self.assertEqual(head.component_output_dtype, "float16")
        with self.assertRaisesRegex(ValueError, "floating"):
            flashinfer_fp8_quantized_attention(self.config, input_dtype="float8_e4m3fn")

    def test_shape_dtype_scale_and_grad_guards(self):
        torch = self.torch
        backend = self.backend(input_dtype=torch.float8_e4m3fn)
        slots = backend.prepare_weight(torch.randn(137, 128, dtype=torch.bfloat16))
        hidden = torch.ones(1, 128, dtype=torch.float8_e4m3fn)
        with self.assertRaisesRegex(RuntimeError, "gradients"):
            backend.run(hidden, **slots, input_scale=torch.ones(1))
        with torch.no_grad():
            for extra in ({}, {"input_scale": torch.ones(2)},
                          {"input_scale": torch.ones(1), "input_global_scale": torch.ones(1)}):
                with self.assertRaises(ValueError):
                    backend.run(hidden, **slots, **extra)
            wrong = {**slots, "weight_scale": slots["weight_scale"].bfloat16()}
            with self.assertRaisesRegex(ValueError, "scale slots"):
                backend.run(hidden, **wrong, input_scale=torch.ones(1))

    def engine_with_loaded_quantized_model(self, *, encoded_edges=False, cache_dtype=None):
        from types import MethodType
        from tierweave.inference.adapters.gpt import gpt_adapter
        from tierweave.modeling.backends.flashinfer_linear import FlashInferLinearBackend
        from tierweave.inference.engine.execution import InferenceEngine
        from tierweave.modeling.gpt import (GPTComponents, build_gpt, build_sequential_gpt,
                                           build_transformer_block)
        from tierweave.modeling.gpt.components import (flashinfer_fp8_quantized_gelu_mlp,
                                                      flashinfer_fp8_quantized_head)

        torch = self.torch
        reference = build_gpt(self.config).to(dtype=torch.bfloat16).eval()
        choices = GPTComponents(
            attention="flashinfer_fp8_quantized",
            mlp=partial(flashinfer_fp8_quantized_gelu_mlp,
                        input_dtype="float8_e4m3fn" if encoded_edges else "bfloat16"),
            head=partial(flashinfer_fp8_quantized_head,
                         input_dtype="float8_e4m3fn" if encoded_edges else "bfloat16"))

        def encode(value):
            scale = value.float().abs().amax().clamp_min(1e-12).reshape(1) / 448
            return (value.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale

        def block(builder, index):
            result = build_transformer_block(builder, index)
            if encoded_edges:
                def forward(self, hidden, *, positions=None, cache=None):
                    normalized = self.attention_norm(hidden)
                    attended = (self.attention(normalized) if cache is None else
                                self.attention(normalized, positions=positions, cache=cache[self.cache_key]))
                    hidden = hidden + self.residual_dropout(attended)
                    encoded, scale = encode(self.mlp_norm(hidden))
                    return hidden + self.residual_dropout(self.mlp(encoded, input_scale=scale))

                result.forward = MethodType(forward, result)
            return result

        def model_factory(builder):
            result = build_sequential_gpt(builder)
            if encoded_edges:
                class EncodedHead(torch.nn.Module):
                    def __init__(self, head):
                        super().__init__()
                        self.norm, self.projection = head.norm, head.projection

                    def forward(self, hidden):
                        encoded, scale = encode(self.norm(hidden))
                        return self.projection(encoded, input_scale=scale)

                result.head = EncodedHead(result.head)
            return result

        model = build_gpt(self.config, choices, block_factory=block, model_factory=model_factory).eval()
        reference_values = dict(reference.named_parameters())
        values = {}
        for path, module in model.named_modules():
            if getattr(module, "projection_quantized", False):
                with self.fp8_library():
                    preparer = FlashInferLinearBackend("flashinfer_fp8", module.in_features, module.out_features,
                                                       torch.bfloat16, self.operations.device, quantized=True)
                try:
                    slots = preparer.prepare_weight(reference_values[path + ".weight"])
                finally:
                    preparer.close()
                values.update({path + "." + name: tensor for name, tensor in slots.items()})
        for name, parameter in model.named_parameters():
            if name not in values:
                values[name] = reference_values[name].detach().clone()
            with torch.no_grad():
                parameter.zero_()
        adapter = gpt_adapter(model, dtype=torch.bfloat16, cache_dtype=cache_dtype)
        with self.fp8_library():
            engine = InferenceEngine(adapter, weight_values=values, num_pages=12, page_size=2, max_batch_size=1)
        self.addCleanup(engine.close)
        return engine, model, reference, values

    def test_engine_loads_actual_quantized_slots_and_matches_chunked_bf16_reference(self):
        torch = self.torch
        engine, model, reference, values = self.engine_with_loaded_quantized_model(cache_dtype=torch.float32)
        records = []
        for backend in engine.adapter._compute._backends.values():
            original = backend._encode

            def encode(value, *, original=original):
                self.assertEqual(value.dtype, torch.bfloat16)
                records.append(tuple(value.shape))
                return original(value)

            backend._encode = encode
        engine.create("sequence")
        first = engine.prefill(("sequence",), torch.tensor([[1, 2]]))
        with mock.patch.object(model, "named_modules", side_effect=AssertionError("warm rediscovery")), \
                mock.patch.object(model, "named_parameters", side_effect=AssertionError("warm rediscovery")):
            second = engine.prefill(("sequence",), torch.tensor([[3]]))
            third = engine.decode(("sequence",), torch.tensor([[4]]))
        with torch.no_grad():
            expected = reference(torch.tensor([[1, 2, 3, 4]])).float()
        actual = torch.cat((first, second, third), dim=1).float()
        self.assertGreater(actual.count_nonzero().item(), 0)
        self.assertLess(((actual - expected).norm() / expected.norm()).item(), 0.12)
        self.assertEqual(len(records), len(engine.adapter._compute._backends) * 3)
        self.assertTrue(all(rows in (1, 2) for rows, _ in records))
        self.assertTrue(all(parameter.float().count_nonzero().item() == 0 for parameter in model.parameters()))
        self.assertTrue(all(entry.active_leases == 0 for entry in engine.weights.entries.values()))
        self.assertEqual(engine.adapter.cache_dtype, torch.float32)
        for name, value in values.items():
            key = engine.adapter.parameter_names[name]
            self.assertEqual(engine.weights.entries[key].backing.dtype, value.dtype)

    def test_engine_custom_block_and_head_forward_explicit_fp8_activations(self):
        torch = self.torch
        engine, _, reference, _ = self.engine_with_loaded_quantized_model(encoded_edges=True)
        encoded_backends = [backend for backend in engine.adapter._compute._backends.values()
                            if backend.input_dtype == torch.float8_e4m3fn]
        self.assertEqual(len(encoded_backends), 2)  # FFN up and vocabulary head.
        for backend in encoded_backends:
            backend._encode = lambda *args: self.fail("Encoded activation or weight was quantized again")
        engine.create("sequence")
        first = engine.prefill(("sequence",), torch.tensor([[1, 2]]))
        second = engine.decode(("sequence",), torch.tensor([[3]]))
        with torch.no_grad():
            expected = reference(torch.tensor([[1, 2, 3]])).float()
        actual = torch.cat((first, second), dim=1).float()
        self.assertLess(((actual - expected).norm() / expected.norm()).item(), 0.12)

    def test_real_nvidia_gpu_prequantized_fp8_and_nvfp4(self):
        torch = self.torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
            self.skipTest("Requires a supported NVIDIA GPU")
        try:
            installed = version("flashinfer-python")
        except PackageNotFoundError:
            self.skipTest("FlashInfer is unavailable")
        if installed.split("+")[0].split(".")[:3] != ["0", "7", "6"]:
            self.skipTest("Requires FlashInfer 0.7.6.x")
        from flashinfer.quantization import fp4_quantize
        from tierweave.modeling.backends.flashinfer_linear import FlashInferLinearBackend

        operations = SimpleNamespace(device=torch.device("cuda", torch.cuda.current_device()))
        for implementation, dtype, tolerance in (("flashinfer_fp8", torch.float8_e4m3fn, 0.1),
                                                 ("flashinfer_nvfp4", torch.uint8, 0.4)):
            for output_dtype in (torch.float16, torch.bfloat16):
                backend = FlashInferLinearBackend(implementation, 128, 137, output_dtype, operations.device,
                                                 quantized=True, input_dtype=dtype)
                try:
                    weight = torch.randn(137, 128, device=operations.device, dtype=output_dtype) * 0.03
                    slots = backend.prepare_weight(weight)
                    for rows in (1, 48):
                        hidden = torch.randn(rows, 128, device=operations.device, dtype=output_dtype)
                        amax = hidden.float().abs().amax().clamp_min(1e-12).reshape(1)
                        if implementation == "flashinfer_fp8":
                            scale = amax / 448
                            encoded = (hidden.float() / scale).clamp(-448, 448).to(dtype)
                            options = {"input_scale": scale}
                        else:
                            multiplier = (448 * 6) / amax
                            encoded, scale = fp4_quantize(hidden, multiplier, is_sf_swizzled_layout=False,
                                                          nvfp4_4over6=None)
                            options = {"input_scale": scale.view(torch.float8_e4m3fn).reshape(rows, 8),
                                       "input_global_scale": multiplier.reciprocal()}
                        with torch.no_grad(), mock.patch.object(backend, "_encode", side_effect=AssertionError("requantized")):
                            actual = backend.run(encoded, **slots, **options)
                        expected = hidden.float() @ weight.float().t()
                        self.assertEqual(actual.dtype, output_dtype)
                        self.assertLess(((actual.float() - expected).norm() / expected.norm()).item(), tolerance)
                finally:
                    torch.cuda.synchronize()
                    backend.close()


if __name__ == "__main__":
    unittest.main()
