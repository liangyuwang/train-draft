"""Combined low-precision components keep model, weight and cache boundaries.

CPU checks use real Torch FP8 conversion followed by a floating-point reference
GEMM. The paged-attention substitute exercises real cache views, not CUDA
FlashInfer kernels. Optional NVIDIA GPU tests are numerical smoke tests only.
"""
from contextlib import contextmanager
from functools import partial
import importlib.util
from importlib.metadata import PackageNotFoundError, version
import unittest
from unittest import mock


BACKEND = "tierweave.modeling.backends.flashinfer_linear"


def _components_model(config, precision="fp8", *, attention_backend="sdpa"):
    from tierweave.modeling.gpt import build_gpt, use_components
    from tierweave.modeling.gpt.components.attention.softmax import (
        flashinfer_fp8_attention, flashinfer_nvfp4_attention,
    )

    attention = f"flashinfer_{precision}"
    if attention_backend != "sdpa":
        factory = flashinfer_fp8_attention if precision == "fp8" else flashinfer_nvfp4_attention
        attention = partial(factory, attention_backend=attention_backend)

    @use_components(attention=attention, mlp=f"flashinfer_{precision}_gelu",
                    head=f"flashinfer_{precision}")
    def model(builder):
        from tierweave.modeling.gpt import build_sequential_gpt

        return build_sequential_gpt(builder)

    return build_gpt(config, model_factory=model)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class LowPrecisionCompositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def setUp(self):
        self.gemms = []

    def config(self, *, bias=True):
        from tierweave.modeling.gpt import GPTConfig

        return GPTConfig(vocab_size=137, hidden_size=80, num_heads=5,
                         intermediate_size=160, max_seq_len=12, num_layers=1, bias=bias)

    def bmm(self, activation, weight, activation_scale, weight_scale, dtype, *, backend):
        torch = self.torch
        self.assertEqual(backend, "cutlass")
        self.assertEqual(activation.dtype, torch.float8_e4m3fn)
        self.assertEqual(weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(weight.stride(-2), 1)
        self.gemms.append((tuple(activation.shape), tuple(weight.shape)))
        return ((activation.float() * activation_scale).bmm(weight.float() * weight_scale)).to(dtype)

    @contextmanager
    def fp8_library(self):
        with mock.patch(BACKEND + "._check_device"), \
                mock.patch(BACKEND + "._load_kernels", return_value=(self.bmm, None, None)):
            yield

    def sources(self, *, bias=True, tied=False, attention_backend="sdpa"):
        from tierweave.modeling.gpt import build_gpt

        torch = self.torch
        with torch.random.fork_rng():
            torch.manual_seed(719)
            config = self.config(bias=bias)
            reference = build_gpt(config).to(dtype=torch.bfloat16).eval()
            selected = _components_model(config, attention_backend=attention_backend).to(dtype=torch.bfloat16).eval()
        if tied:
            reference.head.projection.weight = reference.embedding.token.weight
            selected.head.projection.weight = selected.embedding.token.weight
        selected.load_state_dict(reference.state_dict())
        values = {name: parameter.detach().clone() for name, parameter in selected.named_parameters()}
        # The prepared backend must use the loaded store, not model templates.
        with torch.no_grad():
            for parameter in selected.parameters():
                parameter.zero_()
        return reference, selected, values

    def trace_encodings(self, adapter):
        counts = {}
        for identity, backend in adapter._compute._backends.items():
            counts[identity] = {"weight": 0, "activation": 0}
            encode = backend._encode

            def traced(value, *, backend=backend, encode=encode, count=counts[identity]):
                count["weight" if backend._source is None else "activation"] += 1
                return encode(value)

            backend._encode = traced
        return counts

    def assert_relative_error(self, actual, expected, tolerance=0.12):
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        self.assertLess(error.item(), tolerance)

    def test_all_components_load_real_weights_and_reuse_padded_projections(self):
        from tierweave.inference import InferenceEngine, gpt_adapter

        torch = self.torch
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
        for bias in (True, False):
            with self.subTest(bias=bias):
                reference, selected, values = self.sources(bias=bias)
                names = {name: "published/" + name for name in values}
                adapter = gpt_adapter(selected, parameter_names=names)
                with torch.no_grad():
                    expected = reference(tokens)
                with self.fp8_library(), InferenceEngine(
                        adapter, weight_values=values, num_pages=8, page_size=2) as engine:
                    self.assertEqual(len(adapter._compute._backends), 5)
                    counts = self.trace_encodings(adapter)
                    engine.create("story")
                    outputs = [engine.prefill(("story",), tokens[:, :3])]
                    resources = tuple(adapter._compute._backends.values())
                    cached = tuple(backend._weight for backend in resources)
                    allocated = adapter.nbytes
                    with mock.patch.object(selected, "named_modules", side_effect=AssertionError("rediscovered")), \
                            mock.patch.object(selected, "named_parameters", side_effect=AssertionError("rediscovered")):
                        outputs.append(engine.prefill(("story",), tokens[:, 3:5]))
                        outputs.append(engine.decode(("story",), tokens[:, 5:]))
                    actual = torch.cat(outputs, dim=1)
                    self.assertEqual(actual.shape, (1, 6, 137))
                    self.assertEqual(actual.dtype, torch.bfloat16)
                    self.assert_relative_error(actual, expected)
                    self.assertEqual(engine.cached_length("story"), 6)
                    self.assertEqual(adapter.nbytes, allocated)
                    self.assertEqual(allocated, sum(
                        ((backend.in_features + 127) // 128 * 128)
                        * ((backend.out_features + 127) // 128 * 128) + 4
                        for backend in resources))
                    for identity, backend in adapter._compute._backends.items():
                        self.assertEqual(counts[identity], {"weight": 1, "activation": 3})
                        source = engine.weights.entries[identity[0][0]].gpu_weight
                        self.assertIs(backend._source(), source)
                        self.assertEqual(source.shape, (backend.out_features, backend.in_features))
                    self.assertTrue(all(before is backend._weight for before, backend in zip(cached, resources)))
                    self.assertTrue(all(parameter.count_nonzero().item() == 0 for parameter in selected.parameters()))
                    self.assertTrue(all(entry.active_leases == 0 for entry in engine.weights.entries.values()))
                self.assertEqual(adapter.nbytes, 0)
                self.assertTrue(all(backend.nbytes == 0 for backend in resources))

    def test_flashinfer_attention_core_composes_with_low_precision_projections(self):
        from tierweave.inference import InferenceEngine, gpt_adapter

        torch = self.torch
        constructed, prepared, executions = [], [], []
        test = self

        class PagedAttention:
            def __init__(self, spec, dtype, operations, *, workspace_bytes, decode_graph_batch_sizes):
                self.spec, self.dtype, self.device = spec, dtype, operations.device
                self.nbytes, self.closed = workspace_bytes, False
                constructed.append(self)

            def prepare_cache(self, num_pages, page_size, tensors):
                prepared.append((num_pages, page_size))

            def run(self, state, query, key, value):
                test.assertFalse(self.closed)
                test.assertEqual(state.dtype, self.dtype)
                test.assertEqual(state.device, self.device)
                state.append(key, value)
                keys, values, valid = state.read()
                positions = torch.arange(keys.shape[1])
                allowed = (valid[:, None, None, :]
                           & (positions[None, None, None, :] <= state.positions[:, None, :, None]))
                result = torch.nn.functional.scaled_dot_product_attention(
                    query.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2), attn_mask=allowed)
                executions.append((state.batch.phase, tuple(query.shape), state.spec.key))
                return result.transpose(1, 2)

            def close(self):
                self.closed, self.nbytes = True, 0

        reference, selected, values = self.sources(attention_backend="flashinfer")
        tokens = torch.tensor([[1, 2, 3, 4, 5]])
        with torch.no_grad():
            expected = reference(tokens)
        adapter = gpt_adapter(selected, backend_options={"flashinfer": {"workspace_bytes": 384}})
        with self.fp8_library(), \
                mock.patch("tierweave.inference.backends.flashinfer.FlashInferBackend", PagedAttention), \
                InferenceEngine(adapter, weight_values=values, num_pages=8, page_size=2) as engine:
            engine.create("agent")
            outputs = [engine.prefill(("agent",), tokens[:, :2]),
                       engine.prefill(("agent",), tokens[:, 2:4]),
                       engine.decode(("agent",), tokens[:, 4:])]
            self.assert_relative_error(torch.cat(outputs, dim=1), expected)
            self.assertEqual(len(constructed), 1)
            self.assertEqual(prepared, [(8, 2)])
            self.assertEqual([phase for phase, *_ in executions], ["prefill", "prefill", "decode"])
            self.assertEqual(engine.cached_length("agent"), 5)
            self.assertEqual(adapter.nbytes, 384 + adapter._compute.nbytes)
            self.assertEqual(len(adapter._compute._backends), 5)
        self.assertTrue(constructed[0].closed)
        self.assertEqual(adapter.nbytes, 0)

    def test_tied_embedding_and_head_keep_one_canonical_loaded_weight(self):
        from tierweave.inference import InferenceEngine, gpt_adapter

        torch = self.torch
        reference, selected, values = self.sources(tied=True, bias=False)
        names = {name: "weights/" + name for name in values}
        self.assertNotIn("head.projection.weight", values)
        adapter = gpt_adapter(selected, parameter_names=names)
        self.assertEqual(adapter._aliases["head.projection.weight"], names["embedding.token.weight"])
        tokens = torch.tensor([[7, 9, 11, 13]])
        with torch.no_grad():
            expected = reference(tokens)
        with self.fp8_library(), InferenceEngine(adapter, weight_values=values, num_pages=8, page_size=2) as engine:
            engine.create("tied")
            first = engine.prefill(("tied",), tokens[:, :3])
            last = engine.decode(("tied",), tokens[:, 3:])
            self.assert_relative_error(torch.cat((first, last), dim=1), expected)
            self.assertEqual(set(engine.weights.entries), set(names.values()))
            head = next(backend for identity, backend in adapter._compute._backends.items()
                        if identity[0][0] == names["embedding.token.weight"])
            self.assertIs(head._source(), engine.weights.entries[names["embedding.token.weight"]].gpu_weight)
            self.assertIs(selected.head.projection.weight, selected.embedding.token.weight)
            self.assertEqual(tuple(head._source().shape), (137, 80))
            self.assertEqual(head.nbytes, 256 * 128 + 4)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class LowPrecisionCompositionCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if (not torch.cuda.is_available() or torch.version.hip is not None
                or torch.cuda.get_device_capability() != (10, 0)):
            raise unittest.SkipTest("Native combined-component validation requires a supported NVIDIA GPU")
        try:
            installed = version("flashinfer-python")
        except PackageNotFoundError:
            raise unittest.SkipTest("FlashInfer is unavailable")
        if installed.split("+")[0].split(".")[:3] != ["0", "7", "6"]:
            raise unittest.SkipTest("Native combined-component validation requires FlashInfer 0.7.6.x")
        cls.torch = torch

    def test_fp8_and_nvfp4_full_models_cached_execution_smoke(self):
        from tierweave.inference import InferenceEngine, gpt_adapter
        from tierweave.modeling.gpt import GPTConfig, build_gpt

        torch = self.torch
        config = GPTConfig(vocab_size=137, hidden_size=256, num_heads=4,
                           intermediate_size=384, max_seq_len=12, num_layers=1)
        with torch.random.fork_rng():
            torch.manual_seed(719)
            reference = build_gpt(config).to(dtype=torch.bfloat16).eval()
        values = {name: value.detach().clone() for name, value in reference.named_parameters()}
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
        with torch.no_grad():
            expected = reference.to("cuda")(tokens.to("cuda")).float().cpu()
        for precision, tolerance in (("fp8", 0.12), ("nvfp4", 0.35)):
            with self.subTest(precision=precision):
                selected = _components_model(config, precision).to(dtype=torch.bfloat16).eval()
                adapter = gpt_adapter(selected)
                with InferenceEngine(adapter, device="cuda", weight_values=values,
                                     num_pages=8, page_size=2) as engine:
                    engine.create("gpu")
                    parts = [engine.prefill(("gpu",), tokens[:, :3]),
                             engine.prefill(("gpu",), tokens[:, 3:5]),
                             engine.decode(("gpu",), tokens[:, 5:])]
                    actual = torch.cat(parts, dim=1).float()
                    self.assertEqual(actual.shape, expected.shape)
                    self.assertTrue(torch.isfinite(actual).all())
                    self.assertLess(((actual - expected).norm() / expected.norm()).item(), tolerance)
                    self.assertEqual(engine.cached_length("gpu"), 6)
                    self.assertEqual(len(adapter._compute._backends), 5)
                    self.assertGreater(adapter.nbytes, 0)
                self.assertEqual(adapter.nbytes, 0)


if __name__ == "__main__":
    unittest.main()
