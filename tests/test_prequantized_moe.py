"""Prequantized MoE slots and native API adaptation, using independent CPU math.

The fake kernels exercise routing, formats and storage lifetimes. They do not
certify FlashInfer's CUDA FP8/NVFP4 arithmetic or performance.
"""
from contextlib import contextmanager
from functools import partial
import gc
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import weakref


CHOICES = ("flashinfer_fp8_quantized_moe", "flashinfer_nvfp4_quantized_moe")


def _quantize_activation(hidden):
    import torch

    rows, width = hidden.shape
    blocks = hidden.float().reshape(rows, width // 128, 128)
    scales = (blocks.abs().amax(-1) / 448).clamp_min(1e-12)
    data = (blocks / scales[..., None]).to(torch.float8_e4m3fn).reshape(rows, width)
    return data, scales.t().contiguous()


def _decode_fp8(weight, scales):
    return weight.float() * scales.repeat_interleave(128, -2).repeat_interleave(128, -1)


def _fp8_math(hidden, w13, w2, indices, gates):
    import torch
    from torch.nn import functional as F

    first = torch.einsum("mh,eih->mei", hidden.float(), w13.float())
    up, gate = first.chunk(2, -1)
    all_experts = torch.einsum("mei,ehi->meh", F.silu(gate) * up, w2.float())
    selected = all_experts.gather(1, indices.long()[..., None].expand(-1, -1, w2.shape[1]))
    return (selected * gates[..., None]).sum(1).to(torch.bfloat16)


class PrequantizedMoEMetadataTests(unittest.TestCase):
    def test_catalogue_has_independent_weight_and_scale_ports_without_torch_import(self):
        script = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'flashinfer', 'triton'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from tierweave.modeling.gpt import get_component_info
for name in ('flashinfer_fp8_quantized_moe', 'flashinfer_nvfp4_quantized_moe'):
    info = get_component_info('mlp', name)
    fp8 = name == 'flashinfer_fp8_quantized_moe'
    contract, = info.contracts
    assert contract.modes == ('prefill', 'decode')
    assert contract.forward.inputs['activation'] == 'bfloat16'
    assert contract.forward.inputs['router_weight'] == 'bfloat16'
    assert contract.forward.inputs['weight'] == ('float8_e4m3fn' if fp8 else 'uint8')
    assert contract.forward.inputs['weight_scale'] == ('float32' if fp8 else 'float8_e4m3fn')
    assert contract.forward.outputs['activation'] == 'bfloat16'
    assert contract.backward is None and not contract.communication
    assert info.parameter_schema != 'moe.router_global_swiglu_experts.v1'
"""
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parents[1], timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class PrequantizedMoETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def config(self, **options):
        from tierweave.modeling.gpt import GPTConfig

        fields = dict(vocab_size=31, hidden_size=128, intermediate_size=256, num_heads=2,
                      num_layers=1, max_seq_len=16, bias=False)
        fields.update(options)
        return GPTConfig(**fields)

    def component(self, name=CHOICES[0], **options):
        from tierweave.modeling.gpt.components.ffn import moe

        return getattr(moe, name)(self.config(), num_experts=2, top_k=2, **options).eval()

    def fields(self, module):
        return tuple(getattr(module, name) for name in module.moe_weight_names)

    def fill_fp8(self, module):
        torch = self.torch
        with torch.no_grad():
            for weight, scale in ((module.w13_weight, module.w13_scale), (module.w2_weight, module.w2_scale)):
                scale.copy_(torch.rand(scale.shape) * 0.0002 + 0.0002)
                data = torch.randn(weight.shape) * 0.035
                weight.copy_((data / scale.repeat_interleave(128, -2).repeat_interleave(128, -1))
                             .clamp(-448, 448).to(torch.float8_e4m3fn))

    def fake_api(self):
        torch = self.torch
        observed = SimpleNamespace(preparations=0, calls=0, weights=())

        class Prepare:
            @staticmethod
            def prepare_weights(*args, **kwargs):
                raise AssertionError("Prequantized weights must not be quantized again")

            @staticmethod
            def prepare_activations(hidden, **kwargs):
                observed.preparations += 1
                return _quantize_activation(hidden)

        def kernel(**kwargs):
            observed.calls += 1
            names = ("gemm1_weights", "gemm2_weights", "gemm1_weights_scale", "gemm2_weights_scale")
            observed.weights = tuple(weakref.ref(kwargs[name]) for name in names)
            indices, gates = kwargs["topk_ids"]
            hidden = kwargs["hidden_states"].float() * kwargs["hidden_states_scale"].t().repeat_interleave(128, -1)
            return _fp8_math(hidden, _decode_fp8(kwargs[names[0]], kwargs[names[2]]),
                             _decode_fp8(kwargs[names[1]], kwargs[names[3]]), indices, gates)

        return (Prepare, object(), kernel, None), observed

    @contextmanager
    def backend(self, module, *, api=None, layout=None):
        from tierweave.modeling.backends.flashinfer_moe import FlashInferMoEBackend

        if api is None:
            api, _ = self.fake_api()
        with mock.patch("tierweave.modeling.backends.flashinfer_moe._check_device"), \
                mock.patch("tierweave.modeling.backends.flashinfer_moe._load_moe_api", return_value=api), \
                mock.patch("tierweave.modeling.backends.flashinfer_moe._load_nvfp4_layout", return_value=layout):
            value = FlashInferMoEBackend(module.moe_backend, 128, 256, 2, 2, self.torch.bfloat16,
                                        self.torch.device("cpu"), quantized=True)
        try:
            yield value
        finally:
            value.close()

    def routing(self, count=3):
        torch = self.torch
        return (torch.tensor([[0, 1]] * count), torch.tensor([[0.25, 0.75]] * count))

    def test_factories_declare_actual_group_slots_and_bf16_router(self):
        from tierweave.core.parameter_layout import validate_parameter_layout_contract
        from tierweave.modeling.gpt.components.ffn import moe

        torch = self.torch
        for name in CHOICES:
            with self.subTest(component=name):
                module = self.component(name)
                self.assertFalse(hasattr(module, "experts"))
                parameters = dict(module.named_parameters())
                self.assertEqual(set(parameters), {*module.moe_weight_names, "router.weight"})
                self.assertTrue(all(not value.requires_grad for value in parameters.values()))
                self.assertEqual(module.router.weight.dtype, torch.bfloat16)
                self.assertEqual(module.parameter_storage_dtypes,
                                 tuple((key, str(parameters[key].dtype).removeprefix("torch."))
                                       for key in module.moe_weight_names))
                layout = validate_parameter_layout_contract(module)
                self.assertEqual({entry.key for entry in layout.direct}, set(parameters))
                self.assertFalse(layout.packs)
                with self.assertRaisesRegex(ValueError, "bias=False"):
                    getattr(moe, name)(self.config(bias=True))
                with self.assertRaisesRegex(ValueError, "multiples of 128"):
                    getattr(moe, name)(self.config(hidden_size=80, intermediate_size=160))

    def test_fp8_borrows_current_native_weights_without_requantization_or_retention(self):
        torch = self.torch
        module = self.component()
        self.fill_fp8(module)
        weights = tuple(value.detach().clone() for value in self.fields(module))
        references = tuple(weakref.ref(value) for value in weights)
        api, observed = self.fake_api()
        hidden = torch.randn(3, 128, dtype=torch.bfloat16)
        indices, gates = self.routing()
        with self.backend(module, api=api) as backend, torch.no_grad():
            first = backend.run(hidden, indices, gates, weights)
            second = backend.run(-hidden, indices.flip(1), gates, weights)
            data, scale = _quantize_activation(hidden)
            expected = _fp8_math(data.float() * scale.t().repeat_interleave(128, -1),
                                 _decode_fp8(weights[0], weights[2]), _decode_fp8(weights[1], weights[3]),
                                 indices, gates)
            torch.testing.assert_close(first, expected)
            self.assertFalse(torch.equal(first, second))
            self.assertEqual((observed.calls, observed.preparations), (2, 2))
            self.assertTrue(all(ref() is value for ref, value in zip(observed.weights, weights)))
            self.assertEqual(backend.nbytes, 0)
            self.assertIsNone(backend._prepared)
            del weights
            gc.collect()
            self.assertTrue(all(reference() is None for reference in references))

    def test_fp8_sources_scales_and_schema_are_guarded(self):
        torch = self.torch
        hidden = torch.randn(3, 128, dtype=torch.bfloat16)
        indices, gates = self.routing()
        for kind in ("scale mutation", "source replacement"):
            module = self.component()
            self.fill_fp8(module)
            weights = self.fields(module)
            with self.subTest(kind=kind), self.backend(module) as backend, torch.no_grad():
                backend.run(hidden, indices, gates, weights)
                if kind == "scale mutation":
                    weights[2].mul_(2)
                else:
                    weights = (weights[0].clone(), *weights[1:])
                with self.assertRaisesRegex(RuntimeError, "weight changed"):
                    backend.run(hidden, indices, gates, weights)
        module = self.component()
        with self.backend(module) as backend, torch.no_grad():
            with self.assertRaisesRegex(ValueError, "dtype/device"):
                backend.run(hidden, indices, gates, (module.w13_weight.float(), *self.fields(module)[1:]))
            module.w13_scale.fill_(float("nan"))
            with self.assertRaisesRegex(ValueError, "finite"):
                backend.run(hidden, indices, gates, self.fields(module))
            self.assertIsNone(backend._sources)
            self.assertEqual(backend.nbytes, 0)
        module = self.component(CHOICES[1])
        with self.backend(module) as backend, torch.no_grad():
            module.w13_global_scale.zero_()
            with self.assertRaisesRegex(ValueError, "global dequant scales must be positive"):
                backend.run(hidden, indices, gates, self.fields(module))
            self.assertIsNone(backend._sources)

    def test_nvfp4_reuses_public_layout_helpers_and_preserves_global_scale_direction(self):
        torch = self.torch
        module = self.component(CHOICES[1])
        with torch.no_grad():
            for name in ("w13_weight", "w2_weight"):
                value = getattr(module, name)
                value.copy_((torch.arange(value.numel()) % 251).to(torch.uint8).reshape(value.shape))
            for name in ("w13_scale", "w2_scale"):
                value = getattr(module, name)
                value.copy_((torch.arange(value.numel()).reshape(value.shape) % 5 + 1).to(value.dtype))
            module.w13_global_scale.copy_(torch.tensor([[0.125, 0.25], [0.5, 0.75]]))
            module.w2_global_scale.copy_(torch.tensor([0.375, 0.625]))
        weights = tuple(value.detach().clone() for value in self.fields(module))
        references = tuple(weakref.ref(value) for value in weights)
        counts = {"reorder": 0, "weight": 0, "scale": 0}

        def reorder(value):
            counts["reorder"] += 1
            # Independent public helper double: interleave up/gate rows.
            return value.reshape(2, value.shape[0] // 2, -1).transpose(0, 1).reshape(value.shape).contiguous()

        def shuffle(value, tile):
            self.assertEqual(tile, 128)
            counts["weight"] += 1
            return value.flip(0)

        def shuffle_scale(value, tile):
            self.assertEqual(tile, 128)
            self.assertEqual(value.dtype, torch.uint8)
            counts["scale"] += 1
            return value.flip(0).roll(1, -1).flatten()

        seen = []
        api, observed = self.fake_api()

        def native(**kwargs):
            seen.append({key: value.clone() for key, value in kwargs.items()
                         if isinstance(value, torch.Tensor) and key.startswith(("gemm", "output"))})
            return [torch.zeros(kwargs["hidden_states"].shape[0], 128, dtype=torch.bfloat16)]

        api = (api[0], api[1], native, None)
        hidden = torch.ones(3, 128, dtype=torch.bfloat16)
        indices, gates = self.routing()
        with self.backend(module, api=api, layout=(reorder, shuffle, shuffle_scale)) as backend, torch.no_grad():
            for _ in range(2):
                backend.run(hidden, indices, gates, weights)
            self.assertEqual(counts, {"reorder": 4, "weight": 4, "scale": 4})
            self.assertEqual(observed.preparations, 2)
            actual = seen[0]
            expected_first = weights[0].reshape(2, 2, 256, 64).transpose(1, 2).reshape(2, 512, 64).flip(1)
            self.assertTrue(torch.equal(actual["gemm1_weights"], expected_first))
            self.assertTrue(torch.equal(actual["gemm2_weights"], weights[1].flip(1)))
            expected_scale = weights[2].view(torch.uint8).reshape(2, 2, 256, 8).transpose(1, 2)
            expected_scale = expected_scale.reshape(2, 512, 8).flip(1).roll(1, -1)
            self.assertTrue(torch.equal(actual["gemm1_weights_scale"].view(torch.uint8), expected_scale))
            torch.testing.assert_close(actual["output1_scale_scalar"], weights[4][:, 0])
            torch.testing.assert_close(actual["output1_scale_gate_scalar"], weights[4][:, 1])
            torch.testing.assert_close(actual["output2_scale_scalar"], weights[5])
            torch.testing.assert_close(actual["gemm1_alpha"], torch.ones(2))
            expected_bytes = sum(value.numel() * value.element_size() for value in weights[:4]) + 4 * 2 * 4
            self.assertEqual(backend.nbytes, expected_bytes)
            pointers = {value.untyped_storage().data_ptr() for value in weights}
            self.assertTrue(all(value.untyped_storage().data_ptr() not in pointers
                                for value in backend._prepared.values()))
            weights[-1].mul_(2)
            with self.assertRaisesRegex(RuntimeError, "weight changed"):
                backend.run(hidden, indices, gates, weights)
            del weights
            gc.collect()
            self.assertTrue(all(reference() is None for reference in references))
        self.assertEqual(backend.nbytes, 0)
        self.assertIsNone(backend._prepared)

    def test_engine_loads_physical_fp8_slots_and_reuses_history(self):
        from tierweave.inference import InferenceEngine, gpt_adapter
        from tierweave.modeling.gpt import GPTComponents, build_gpt
        from tierweave.modeling.gpt.components.ffn.moe import flashinfer_fp8_quantized_moe

        torch = self.torch
        config = self.config()

        class ReferenceMoE(torch.nn.Module):
            def __init__(self, config):
                super().__init__()
                self.router = torch.nn.Linear(128, 2, bias=False)
                self.w13_weight = torch.nn.Parameter(torch.zeros(2, 512, 128, dtype=torch.float32))
                self.w2_weight = torch.nn.Parameter(torch.zeros(2, 128, 256, dtype=torch.float32))

            def forward(self, hidden):
                flat = hidden.reshape(-1, 128)
                logits = self.router(flat).float()
                ids = logits.argsort(descending=True, dim=-1)
                gates = logits.gather(1, ids).softmax(-1)
                encoded, scale = _quantize_activation(flat)
                decoded = encoded.float() * scale.t().repeat_interleave(128, -1)
                return _fp8_math(decoded, self.w13_weight, self.w2_weight, ids, gates).reshape(hidden.shape)

        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            with torch.random.fork_rng():
                torch.manual_seed(918)
                model = build_gpt(config, GPTComponents(mlp=partial(
                    flashinfer_fp8_quantized_moe, num_experts=2, top_k=2))).eval()
                reference = build_gpt(config, GPTComponents(mlp=ReferenceMoE)).eval()
        finally:
            torch.set_default_dtype(previous)
        self.fill_fp8(model.blocks[0].mlp)
        values = {name: value.detach().clone() for name, value in model.named_parameters()}
        with torch.no_grad():
            for name, value in reference.named_parameters():
                if name.endswith(".w13_weight"):
                    value.copy_(_decode_fp8(values[name], values[name.replace("w13_weight", "w13_scale")]))
                elif name.endswith(".w2_weight"):
                    value.copy_(_decode_fp8(values[name], values[name.replace("w2_weight", "w2_scale")]))
                else:
                    value.copy_(values[name])
            for value in model.parameters():
                value.zero_()
            tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
            expected = reference(tokens)
        api, observed = self.fake_api()
        adapter = gpt_adapter(model, dtype=torch.bfloat16)
        with mock.patch("tierweave.modeling.backends.flashinfer_moe._check_device"), \
                mock.patch("tierweave.modeling.backends.flashinfer_moe._load_moe_api", return_value=api), \
                InferenceEngine(adapter, weight_values=values, num_pages=8, page_size=2) as engine:
            engine.create("agent")
            outputs = [engine.prefill(("agent",), tokens[:, :3]),
                       engine.prefill(("agent",), tokens[:, 3:5]), engine.decode(("agent",), tokens[:, 5:])]
            torch.testing.assert_close(torch.cat(outputs, 1), expected, rtol=2e-2, atol=2e-2)
            self.assertEqual(engine.cached_length("agent"), 6)
            self.assertEqual(observed.calls, 3)
            self.assertEqual(adapter._compute.nbytes, 0)
            self.assertEqual(engine.weights.entries["blocks.0.mlp.w13_weight"].backing.dtype, torch.float8_e4m3fn)
            self.assertEqual(engine.weights.entries["blocks.0.mlp.w13_scale"].backing.dtype, torch.float32)
            self.assertTrue(all(entry.active_leases == 0 for entry in engine.weights.entries.values()))


if __name__ == "__main__":
    unittest.main()
