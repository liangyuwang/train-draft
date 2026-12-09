"""Prepared low-precision projections: numerical FP8 reference and resource lifetime.

CPU substitutes exercise the public FlashInfer call boundary, not CUDA kernels.
NVFP4 substitutes test scale/layout plumbing only. A separate optional NVIDIA GPU test
compares the actual selected FlashInfer kernels with ordinary linear arithmetic.
"""
from contextlib import contextmanager
import importlib.util
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import weakref


BACKEND = "tierweave.modeling.backends.flashinfer_linear"


class LowPrecisionImportTests(unittest.TestCase):
    def test_import_does_not_load_torch_or_optional_kernels(self):
        script = """
import sys
class Guard:
    independent = True
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'flashinfer', 'triton'):
            raise AssertionError(fullname)
        if self.independent and fullname.startswith(('tierweave.inference', 'tierweave.runtime', 'tierweave.training')):
            raise AssertionError(fullname)
guard = Guard()
sys.meta_path.insert(0, guard)
from tierweave.modeling.backends.flashinfer_linear import FlashInferLinearBackend
assert not any(name.startswith(('tierweave.inference', 'tierweave.runtime', 'tierweave.training')) for name in sys.modules)
# The same kernel may be adapted by inference, whose public preparation stays lazy.
guard.independent = False
from tierweave.inference.adapters.gpt import gpt_adapter
"""
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True,
                                text=True, cwd=Path(__file__).resolve().parents[1], timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class _LowPrecisionCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def setUp(self):
        from tierweave.runtime.backends.device import prepare_device_operations

        self.operations = prepare_device_operations("cpu")
        self.gemms = []

    def bmm(self, activation, weight, activation_scale, weight_scale, dtype, *, backend):
        torch = self.torch
        self.assertFalse(torch.is_inference_mode_enabled())
        self.assertEqual(backend, "cutlass")
        self.assertEqual(activation.dtype, torch.float8_e4m3fn)
        self.assertEqual(weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(weight.stride(-2), 1)
        self.gemms.append((tuple(activation.shape), tuple(weight.shape), dtype))
        return ((activation.float() * activation_scale).bmm(weight.float() * weight_scale)).to(dtype)

    @contextmanager
    def fp8_library(self):
        with mock.patch(BACKEND + "._check_device"), \
                mock.patch(BACKEND + "._load_kernels", return_value=(self.bmm, None, None)):
            yield

    def backend(self, *, dtype=None):
        from tierweave.modeling.backends.flashinfer_linear import FlashInferLinearBackend

        with self.fp8_library():
            backend = FlashInferLinearBackend("flashinfer_fp8", 128, 256,
                                             self.torch.bfloat16 if dtype is None else dtype, self.operations.device)
        self.addCleanup(backend.close)
        return backend


class LowPrecisionBackendTests(_LowPrecisionCase):
    def test_explicit_operands_reuse_weights_and_keep_activation_and_bias_live(self):
        torch = self.torch
        backend = self.backend()
        weight = torch.randn(256, 128, dtype=torch.bfloat16) * 0.04
        first = torch.randn(3, 128, dtype=torch.bfloat16)
        second = torch.randn_like(first)
        bias = torch.randn(256, dtype=torch.bfloat16)
        with torch.no_grad():
            original = backend.operands(first, weight)
            expected = backend.run(second, weight, bias)
            current = backend.operands(second, weight, bias)
            self.assertEqual(backend.borrowed_inputs, (1, 2))
            self.assertEqual(len(current), len(original) + 1)
            self.assertIs(current[0], second)
            self.assertIs(current[-1], bias)
            for index in backend.borrowed_inputs:
                self.assertIs(current[index], original[index])
            with mock.patch.object(backend, "operands", side_effect=AssertionError("repeated source preparation")):
                torch.testing.assert_close(backend.calculate(*current), expected, rtol=0, atol=0)
            # Native math must read its explicit operand, not the cached field.
            changed = (*current[:1], torch.zeros_like(current[1]), *current[2:])
            torch.testing.assert_close(backend.calculate(*changed), bias.expand(3, -1), rtol=0, atol=0)
            weight.add_(1)
            with self.assertRaisesRegex(RuntimeError, "weight changed"):
                backend.operands(second, weight, bias)

    def test_fp8_matches_linear_reference_for_decode_prefill_and_zero(self):
        torch = self.torch
        for dtype in (torch.float16, torch.bfloat16):
            backend = self.backend(dtype=dtype)
            weight = torch.randn(256, 128, dtype=dtype) * 0.04
            bias = torch.randn(256, dtype=dtype) * 0.01
            for shape in ((128,), (1, 1, 128), (2, 24, 128)):
                with self.subTest(dtype=dtype, shape=shape), torch.no_grad():
                    hidden = torch.randn(shape, dtype=dtype)
                    output = backend.run(hidden, weight, bias)
                    expected = torch.nn.functional.linear(hidden.float(), weight.float(), bias.float())
                    error = (output.float() - expected).norm() / expected.norm()
                    self.assertLess(error.item(), 0.09)
                    self.assertEqual(output.dtype, dtype)
                    self.assertEqual(tuple(output.shape), (*shape[:-1], 256))
                    self.assertFalse(output.requires_grad)
            zero_backend = self.backend(dtype=dtype)
            with torch.no_grad():
                output = zero_backend.run(torch.zeros(1, 128, dtype=dtype), torch.zeros_like(weight))
            self.assertTrue(torch.isfinite(output).all())
            self.assertEqual(output.count_nonzero().item(), 0)

    def test_prepared_weight_is_encoded_once_and_activations_are_current(self):
        torch = self.torch
        backend = self.backend()
        weight = torch.randn(256, 128, dtype=torch.bfloat16)
        encode = backend._encode
        seen = []

        def traced(value):
            seen.append((id(value), tuple(value.shape)))
            return encode(value)

        backend._encode = traced
        with torch.no_grad():
            first = backend.run(torch.ones(1, 128, dtype=torch.bfloat16), weight)
            second = backend.run(torch.full((1, 128), 2.0, dtype=torch.bfloat16), weight)
        self.assertEqual(sum(identifier == id(weight) for identifier, _ in seen), 1)
        self.assertEqual(len(seen), 3)
        torch.testing.assert_close(second, first * 2, rtol=0, atol=0)
        self.assertEqual(backend.nbytes, 256 * 128 + 4)

    def test_kernel_padding_preserves_logical_parameters_and_output(self):
        from tierweave.modeling.backends.flashinfer_linear import FlashInferLinearBackend

        torch = self.torch
        for inputs, outputs in ((80, 137), (128, 31), (129, 256)):
            with self.subTest(inputs=inputs, outputs=outputs), self.fp8_library():
                backend = FlashInferLinearBackend("flashinfer_fp8", inputs, outputs,
                                                 torch.bfloat16, self.operations.device)
                self.addCleanup(backend.close)
                weight = torch.randn(outputs, inputs, dtype=torch.bfloat16) * 0.04
                hidden = torch.randn(2, 3, inputs, dtype=torch.bfloat16)
                original = weight.clone()
                shapes = []
                encode = backend._encode

                def traced(value):
                    shapes.append(tuple(value.shape))
                    return encode(value)

                backend._encode = traced
                with torch.no_grad():
                    output = backend.run(hidden, weight)
                    again = backend.run(hidden, weight)
                padded_inputs = ((inputs + 127) // 128) * 128
                padded_outputs = ((outputs + 127) // 128) * 128
                self.assertEqual(shapes, [(padded_outputs, padded_inputs),
                                          (6, padded_inputs), (6, padded_inputs)])
                self.assertEqual(output.shape, (2, 3, outputs))
                torch.testing.assert_close(output, again, rtol=0, atol=0)
                torch.testing.assert_close(weight, original, rtol=0, atol=0)
                expected = torch.nn.functional.linear(hidden.float(), weight.float())
                self.assertLess(((output.float() - expected).norm() / expected.norm()).item(), 0.09)
                self.assertEqual(backend.nbytes, padded_outputs * padded_inputs + 4)

    def test_changed_source_identity_or_version_requires_rebuild(self):
        torch = self.torch
        for kind in ("replace", "mutate"):
            with self.subTest(kind=kind):
                backend = self.backend()
                weight = torch.randn(256, 128, dtype=torch.bfloat16)
                hidden = torch.randn(1, 128, dtype=torch.bfloat16)
                with torch.no_grad():
                    backend.run(hidden, weight)
                    if kind == "replace":
                        weight = weight.clone()
                    else:
                        weight.add_(1)
                    with mock.patch.object(backend, "_encode", side_effect=AssertionError("re-encoded")), \
                            self.assertRaisesRegex(RuntimeError, "weight changed"):
                        backend.run(hidden, weight)

    def test_cache_owns_only_derived_tensors_and_close_is_idempotent(self):
        torch = self.torch
        backend = self.backend()
        weight = torch.ones(256, 128, dtype=torch.bfloat16)
        hidden = torch.ones(1, 128, dtype=torch.bfloat16)
        source_ref, hidden_ref = weakref.ref(weight), weakref.ref(hidden)
        with torch.inference_mode():
            output = backend.run(hidden, weight)
        payload_ref, scale_ref = weakref.ref(backend._weight), weakref.ref(backend._scale)
        self.assertFalse(backend._weight.is_inference())
        self.assertGreater(backend.nbytes, 0)
        del output, weight, hidden
        self.assertIsNone(source_ref())
        self.assertIsNone(hidden_ref())
        backend.close()
        backend.close()
        self.assertIsNone(payload_ref())
        self.assertIsNone(scale_ref())
        self.assertEqual(backend.nbytes, 0)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            backend.run(None, None)

    def test_source_created_inside_inference_mode_has_no_version_counter(self):
        torch = self.torch
        backend = self.backend()
        with torch.inference_mode():
            weight = torch.randn(256, 128, dtype=torch.bfloat16)
            hidden = torch.randn(1, 128, dtype=torch.bfloat16)
            self.assertTrue(weight.is_inference())
            first = backend.run(hidden, weight)
            second = backend.run(hidden, weight)
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_nvfp4_opaque_scale_orientation_and_global_scale_direction(self):
        torch = self.torch
        from tierweave.modeling.backends.flashinfer_linear import FlashInferLinearBackend

        for flat_scales in (False, True):
            with self.subTest(flat_scales=flat_scales):
                inputs, outputs = (80, 137) if flat_scales else (128, 256)
                quantized_values, calls = [], []
                marker = object()

                def quantize(value, global_scale, **options):
                    self.assertEqual(options, {"sfLayout": marker, "do_shuffle": False,
                                              "sf_vec_size": 16, "backend": "cuda", "nvfp4_4over6": None})
                    rows, columns = value.shape
                    packed = torch.zeros(rows, columns // 2, dtype=torch.uint8)
                    scales = torch.arange(128 * ((rows + 127) // 128) * 4, dtype=torch.int32).to(torch.uint8)
                    if not flat_scales:
                        scales = scales.reshape(-1, 4)
                    quantized_values.append((packed, scales, global_scale.clone()))
                    return packed, scales

                def gemm(activation, weight, activation_scale, weight_scale, **options):
                    calls.append(options)
                    weight_packed, weight_scales, weight_global = quantized_values[0]
                    activation_packed, activation_scales, activation_global = quantized_values[-1]
                    self.assertIs(activation, activation_packed)
                    self.assertIs(activation_scale, activation_scales)
                    self.assertEqual(weight.data_ptr(), weight_packed.data_ptr())
                    self.assertEqual(tuple(weight.shape), (64, 256))
                    expected_scale = weight_scales if flat_scales else weight_scales.t()
                    torch.testing.assert_close(weight_scale, expected_scale)
                    self.assertEqual(weight_scale.stride(), expected_scale.stride())
                    self.assertEqual(weight_scale.data_ptr(), weight_scales.data_ptr())
                    torch.testing.assert_close(options["alpha"], (weight_global * activation_global).reciprocal())
                    self.assertEqual({key: value for key, value in options.items() if key != "alpha"},
                                     {"out_dtype": torch.bfloat16, "block_size": 16,
                                      "use_8x4_sf_layout": False, "backend": "cutlass", "use_nvfp4": True})
                    return torch.zeros(activation.shape[0], 256, dtype=torch.bfloat16)

                with mock.patch(BACKEND + "._check_device"), \
                        mock.patch(BACKEND + "._load_kernels", return_value=(gemm, quantize, marker)):
                    backend = FlashInferLinearBackend("flashinfer_nvfp4", inputs, outputs,
                                                     torch.bfloat16, self.operations.device)
                with torch.no_grad():
                    weight = torch.full((outputs, inputs), 4.0, dtype=torch.bfloat16)
                    hidden = torch.full((2, 3, inputs), 2.0, dtype=torch.bfloat16)
                    bias = torch.ones(outputs, dtype=torch.bfloat16)
                    output = backend.run(hidden, weight, bias)
                self.assertEqual(tuple(output.shape), (2, 3, outputs))
                torch.testing.assert_close(output, torch.ones_like(output))
                self.assertEqual(quantized_values[0][2].item(), 672.0)
                self.assertEqual(quantized_values[1][2].item(), 1344.0)
                self.assertEqual(len(calls), 1)
                self.assertEqual(backend.nbytes, 256 * 64 + 256 * 4 + 4)
                backend.close()

    def test_invalid_constructor_inputs_fail_before_importing_library(self):
        torch = self.torch
        from tierweave.modeling.backends.flashinfer_linear import FlashInferLinearBackend

        with mock.patch(BACKEND + "._load_kernels", side_effect=AssertionError("imported")):
            for implementation, inputs, outputs, dtype in (
                    ("unknown", 128, 128, torch.bfloat16),
                    ("flashinfer_fp8", 0, 128, torch.bfloat16),
                    ("flashinfer_fp8", 128, -1, torch.bfloat16),
                    ("flashinfer_fp8", True, 128, torch.bfloat16),
                    ("flashinfer_fp8", 128, 128, torch.float32)):
                with self.subTest(implementation=implementation, inputs=inputs, outputs=outputs, dtype=dtype), \
                        self.assertRaises(ValueError):
                    FlashInferLinearBackend(implementation, inputs, outputs, dtype, self.operations.device)
            with self.assertRaisesRegex(ValueError, "NVIDIA GPU"):
                FlashInferLinearBackend("flashinfer_fp8", 128, 128, torch.bfloat16, self.operations.device)

    def test_library_version_and_missing_dependency_fail_explicitly(self):
        from tierweave.modeling.backends.flashinfer_linear import _load_kernels

        for installed in ("0.6.3", "0.7.5", "0.7.7", "1.0.0"):
            with mock.patch(BACKEND + ".version", return_value=installed), \
                    self.assertRaisesRegex(ImportError, "flashinfer-python>=0.7.6,<0.7.7"):
                _load_kernels("flashinfer_fp8")
        with mock.patch(BACKEND + ".version", side_effect=PackageNotFoundError("flashinfer-python")), \
                self.assertRaisesRegex(ImportError, "compatible PyTorch/CUDA"):
            _load_kernels("flashinfer_nvfp4")

    def test_input_geometry_dtype_and_execution_mode_are_checked(self):
        torch = self.torch
        backend = self.backend()
        hidden = torch.randn(1, 128, dtype=torch.bfloat16)
        weight = torch.randn(256, 128, dtype=torch.bfloat16)
        with self.assertRaisesRegex(RuntimeError, "disabled gradients"):
            backend.run(hidden, weight)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16), \
                self.assertRaisesRegex(RuntimeError, "autocast"):
            backend.run(hidden, weight)
        for bad_hidden, bad_weight, bad_bias in (
                (hidden.float(), weight, None), (hidden.to("meta"), weight, None),
                (hidden, weight.t().contiguous().t(), None), (hidden[:, :127], weight, None),
                (hidden[:0], weight, None), (hidden, weight[:128], None),
                (hidden, weight, torch.ones(255, dtype=torch.bfloat16))):
            with self.subTest(hidden=bad_hidden.shape, weight=bad_weight.shape), torch.no_grad(), \
                    self.assertRaises(ValueError):
                backend.run(bad_hidden, bad_weight, bad_bias)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class LowPrecisionAdapterTests(_LowPrecisionCase):
    def model(self, *, attention="sdpa", layers=1, tied=False):
        from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt

        torch = self.torch
        model = build_gpt(GPTConfig(vocab_size=31, hidden_size=128, intermediate_size=128,
                                   num_heads=4, max_seq_len=12, num_layers=layers),
                          GPTComponents(attention=attention, mlp="flashinfer_fp8_gelu"))
        if tied:
            model.blocks[0].mlp.down.weight = model.blocks[0].mlp.up.weight
        return model.to(dtype=torch.bfloat16).eval()

    def engine(self, model=None, **options):
        from tierweave.inference.engine.execution import InferenceEngine
        from tierweave.inference.adapters.gpt import gpt_adapter

        adapter = gpt_adapter(self.model() if model is None else model)
        with self.fp8_library():
            engine = InferenceEngine(adapter, num_pages=12, page_size=2, max_batch_size=2, **options)
        self.addCleanup(engine.close)
        return engine

    def test_loaded_weights_and_warm_chunk_prefill_decode_use_prepared_copies(self):
        from tierweave.modeling.gpt import build_gpt

        torch = self.torch
        model = self.model()
        values = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        reference = build_gpt(model.config).to(dtype=torch.bfloat16).eval()
        reference.load_state_dict(values)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        engine = self.engine(model, weight_values=values)
        counts = {}
        for key, backend in engine.adapter._compute._backends.items():
            encode = backend._encode
            counts[key] = []

            def trace(value, *, encode=encode, bucket=counts[key]):
                bucket.append(id(value))
                return encode(value)

            backend._encode = trace
        engine.create("story")
        first = engine.prefill(("story",), torch.tensor([[1, 2]]))
        nbytes = engine.adapter.nbytes
        with mock.patch.object(model, "named_modules", side_effect=AssertionError("discovery")), \
                mock.patch.object(model, "named_parameters", side_effect=AssertionError("discovery")):
            second = engine.prefill(("story",), torch.tensor([[3]]))
            third = engine.decode(("story",), torch.tensor([[4]]))
        self.assertEqual(engine.cached_length("story"), 4)
        self.assertEqual(engine.adapter.nbytes, nbytes)
        self.assertGreater(first.count_nonzero().item(), 0)
        self.assertTrue(all(torch.isfinite(value).all() for value in (first, second, third)))
        with torch.no_grad():
            expected = reference(torch.tensor([[1, 2, 3, 4]])).float()
        actual = torch.cat((first, second, third), dim=1).float()
        self.assertLess(((actual - expected).norm() / expected.norm()).item(), 0.1)
        for identity, backend in engine.adapter._compute._backends.items():
            source = engine.weights.entries[identity[0][0]].gpu_weight
            self.assertIs(backend._source(), source)
            self.assertIsNot(backend._source(), engine.adapter.parameters[identity[0][0]])
            self.assertEqual(counts[identity].count(id(source)), 1)
            self.assertEqual(len(counts[identity]), 4)
        self.assertTrue(all(parameter.count_nonzero().item() == 0 for parameter in model.parameters()))
        self.assertTrue(all(entry.active_leases == 0 for entry in engine.weights.entries.values()))

    def test_tied_projection_weights_share_backend_and_byte_accounting(self):
        torch = self.torch
        engine = self.engine(self.model(tied=True))
        self.assertEqual(len(engine.adapter._compute._backends), 1)
        kernels = tuple(engine.adapter._compute._kernels.values())
        self.assertIs(kernels[0].__self__, kernels[1].__self__)
        engine.create("one")
        engine.prefill(("one",), torch.tensor([[1]]))
        backend = kernels[0].__self__
        self.assertEqual(backend.nbytes, 128 * 128 + 4)
        self.assertEqual(engine.adapter.nbytes, backend.nbytes)

    def test_store_version_change_is_rejected_without_extending_history(self):
        torch = self.torch
        engine = self.engine()
        engine.create("one")
        engine.prefill(("one",), torch.tensor([[1]]))
        engine.weights.restore_many({key: (entry.backing, 1) for key, entry in engine.weights.entries.items()})
        with self.assertRaisesRegex(RuntimeError, "version changed"):
            engine.decode(("one",), torch.tensor([[2]]))
        self.assertEqual(engine.cached_length("one"), 1)
        self.assertTrue(all(entry.active_leases == 0 for entry in engine.weights.entries.values()))

    def test_adapter_computation_rejects_new_or_released_lease(self):
        torch = self.torch
        engine = self.engine()
        engine.create("one")
        engine.prefill(("one",), torch.tensor([[1]]))
        for lease, pattern in ((SimpleNamespace(version=1, released=False), "version changed"),
                               (SimpleNamespace(version=0, released=True), "live weight lease")):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(RuntimeError, pattern):
                with engine.adapter._compute.bind(lease):
                    self.fail("invalid lease accepted")
        lease = engine.weights.acquire_weights(engine.adapter.parameter_keys, 0)
        reference = weakref.ref(lease)
        with engine.adapter._compute.bind(lease):
            pass
        engine.weights.release_weights(lease)
        del lease
        self.assertIsNone(reference())

    def test_same_version_store_restore_or_replacement_rejects_stale_derived_weights(self):
        torch = self.torch
        for replace in (False, True):
            engine = self.engine()
            engine.create("one")
            engine.prefill(("one",), torch.tensor([[1]]))
            key = next(iter(engine.adapter._compute._backends))[0][0]
            entry = engine.weights.entries[key]
            if replace:
                entry.gpu_weight = entry.gpu_weight.clone()
            else:
                engine.weights.restore_many({key: (entry.backing + 1, 0)})
            with self.subTest(replace=replace), self.assertRaisesRegex(RuntimeError, "weight changed"):
                engine.decode(("one",), torch.tensor([[2]]))
            self.assertEqual(engine.cache.length("one"), 1)
            self.assertTrue(all(item.active_leases == 0 for item in engine.weights.entries.values()))

    def test_failed_execution_drains_before_derived_weight_release(self):
        torch = self.torch
        engine = self.engine()
        engine.create("one")
        compute = engine.adapter._compute
        backends = tuple(compute._backends.values())
        closed = []
        runtime_close = engine.backend.close

        def close_runtime():
            closed.append("runtime")
            runtime_close()

        engine.backend.close = close_runtime
        for backend in backends:
            close_backend = backend.close

            def close_projection(close=close_backend):
                closed.append("projection")
                close()

            backend.close = close_projection

        def failure(*args, **kwargs):
            raise RuntimeError("gemm failed")

        backends[0]._gemm = failure
        with self.assertRaisesRegex(RuntimeError, "gemm failed"):
            engine.prefill(("one",), torch.tensor([[1, 2]]))
        self.assertEqual(engine.cache.length("one"), 0)
        self.assertTrue(all(entry.active_leases == 0 for entry in engine.weights.entries.values()))
        self.assertGreater(backends[0].nbytes, 0)
        reference = weakref.ref(backends[0]._weight)
        engine.close()
        self.assertEqual(engine.adapter.nbytes, 0)
        self.assertEqual(compute.nbytes, 0)
        self.assertIsNone(reference())
        self.assertTrue(all(backend._closed for backend in backends))
        self.assertEqual(closed, ["runtime", "runtime", *(["projection"] * len(backends))])

    def test_preparation_failure_closes_already_constructed_projection_backends(self):
        from tierweave.inference.adapters.gpt import gpt_adapter
        from tierweave.modeling.backends.flashinfer_linear import FlashInferLinearBackend

        adapter = gpt_adapter(self.model())
        created = []

        def construct(*args, **kwargs):
            if created:
                raise RuntimeError("prepare failed")
            result = FlashInferLinearBackend(*args, **kwargs)
            created.append(result)
            return result

        with self.fp8_library(), mock.patch(BACKEND + ".FlashInferLinearBackend", side_effect=construct), \
                self.assertRaisesRegex(RuntimeError, "prepare failed"):
            adapter.resolve_execution(self.operations, num_pages=8, page_size=2, max_batch_size=2)
            adapter.prepare(self.operations)
        self.assertTrue(adapter._closed)
        self.assertTrue(created[0]._closed)
        self.assertEqual(adapter.nbytes, 0)

    def test_attention_options_and_projection_preparation_remain_independent(self):
        from tierweave.inference.adapters.gpt import gpt_adapter

        constructed = []

        class AttentionBackend:
            def __init__(self, spec, dtype, operations, *, workspace_bytes, decode_graph_batch_sizes):
                self.nbytes = workspace_bytes
                self.closed = False
                constructed.append(self)

            def close(self):
                self.closed = True
                self.nbytes = 0

        adapter = gpt_adapter(self.model(attention="flashinfer", layers=2),
                              backend_options={"flashinfer": {"workspace_bytes": 384}})
        with self.fp8_library(), \
                mock.patch("tierweave.inference.backends.flashinfer.FlashInferBackend", AttentionBackend):
            adapter.resolve_execution(self.operations, num_pages=8, page_size=2, max_batch_size=2)
            adapter.prepare(self.operations)
        self.assertEqual(len(constructed), 1)
        self.assertEqual(len(adapter.cache_backends), 2)
        self.assertEqual(len(adapter._compute._backends), 4)
        self.assertEqual(adapter.nbytes, 384)
        adapter.close()
        self.assertTrue(constructed[0].closed)
        self.assertEqual(adapter.nbytes, 0)

    def test_projection_metadata_and_dimensions_are_guarded(self):
        from tierweave.inference.adapters.gpt import gpt_adapter

        for field, changed in (("projection_backend", "flashinfer_nvfp4"), ("in_features", 256),
                               ("out_features", 256)):
            model = self.model()
            adapter = gpt_adapter(model)
            setattr(model.blocks[0].mlp.up, field, changed)
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, "changed"):
                adapter.check()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class FlashInferLowPrecisionCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if (not torch.cuda.is_available() or torch.version.hip is not None
                or torch.cuda.get_device_capability() != (10, 0)):
            raise unittest.SkipTest("Native low-precision validation requires a supported NVIDIA GPU")
        try:
            installed = version("flashinfer-python")
        except PackageNotFoundError:
            raise unittest.SkipTest("FlashInfer is unavailable")
        if installed.split("+")[0].split(".")[:3] != ["0", "7", "6"]:
            raise unittest.SkipTest("Native low-precision validation requires FlashInfer 0.7.6.x")
        cls.torch = torch

    def test_native_graph_replays_current_activations_and_bias_without_weight_copies(self):
        from tierweave.modeling.backends.flashinfer_linear import FlashInferLinearBackend
        from tierweave.runtime.backends.graphs import prepare_cuda_graph

        torch = self.torch
        device = torch.device("cuda", torch.cuda.current_device())
        for implementation in ("flashinfer_fp8", "flashinfer_nvfp4"):
            with self.subTest(implementation=implementation):
                backend = FlashInferLinearBackend(implementation, 256, 256, torch.bfloat16, device)
                graph = None
                try:
                    with torch.inference_mode():
                        weight = torch.randn(256, 256, device=device, dtype=torch.bfloat16) * 0.04
                        bias = torch.randn(256, device=device, dtype=torch.bfloat16) * 0.01
                        hidden = torch.randn(3, 256, device=device, dtype=torch.bfloat16)
                        operands = backend.operands(hidden, weight, bias)
                        graph = prepare_cuda_graph(backend.calculate, operands,
                                                   borrowed_inputs=backend.borrowed_inputs)
                        for _ in range(2):
                            current = backend.operands(torch.randn_like(hidden), weight, torch.randn_like(bias))
                            expected = backend.calculate(*current)
                            self.assertTrue(graph.matches(current))
                            actual = graph(*current)
                            torch.testing.assert_close(actual, expected)
                        self.assertLess(graph.nbytes, weight.numel() * weight.element_size())
                finally:
                    if graph is not None:
                        graph.close()
                    torch.cuda.synchronize(device)
                    backend.close()

    def test_fp8_and_nvfp4_decode_prefill_against_dense_reference(self):
        from tierweave.modeling.backends.flashinfer_linear import FlashInferLinearBackend
        from tierweave.runtime.backends.device import prepare_device_operations

        torch = self.torch
        operations = prepare_device_operations("cuda")
        for implementation in ("flashinfer_fp8", "flashinfer_nvfp4"):
            for dtype in (torch.float16, torch.bfloat16):
                backend = FlashInferLinearBackend(implementation, 256, 256, dtype, operations.device)
                try:
                    with torch.inference_mode():
                        weight = torch.randn(256, 256, device=operations.device, dtype=dtype) * 0.04
                        bias = torch.randn(256, device=operations.device, dtype=dtype) * 0.01
                        for rows in (1, 48):
                            with self.subTest(implementation=implementation, dtype=dtype, rows=rows):
                                hidden = torch.randn(rows, 256, device=operations.device, dtype=dtype)
                                output = backend.run(hidden, weight, bias)
                                expected = torch.nn.functional.linear(hidden.float(), weight.float(), bias.float())
                                self.assertTrue(torch.isfinite(output).all())
                                self.assertEqual(output.dtype, dtype)
                                relative_error = (output.float() - expected).norm() / expected.norm()
                                self.assertLess(relative_error.item(), 0.1 if implementation.endswith("fp8") else 0.4)
                finally:
                    torch.cuda.synchronize(operations.device)
                    backend.close()

    def test_ragged_widths_and_zero_blocks(self):
        from tierweave.modeling.backends.flashinfer_linear import FlashInferLinearBackend
        from tierweave.runtime.backends.device import prepare_device_operations

        torch = self.torch
        operations = prepare_device_operations("cuda")
        for implementation in ("flashinfer_fp8", "flashinfer_nvfp4"):
            for zero in (False, True):
                backend = FlashInferLinearBackend(implementation, 80, 137, torch.bfloat16, operations.device)
                try:
                    with torch.inference_mode():
                        weight = torch.randn(137, 80, device=operations.device, dtype=torch.bfloat16) * 0.04
                        weight[:, 32:64] = 0
                        if zero:
                            weight.zero_()
                        for rows in (1, 48):
                            with self.subTest(implementation=implementation, zero=zero, rows=rows):
                                hidden = torch.randn(rows, 80, device=operations.device, dtype=torch.bfloat16)
                                hidden[:, 32:64] = 0
                                if zero:
                                    hidden.zero_()
                                output = backend.run(hidden, weight)
                                self.assertEqual(output.shape, (rows, 137))
                                self.assertTrue(torch.isfinite(output).all())
                                expected = torch.nn.functional.linear(hidden.float(), weight.float())
                                if zero:
                                    self.assertEqual(output.count_nonzero().item(), 0)
                                else:
                                    relative_error = (output.float() - expected).norm() / expected.norm()
                                    self.assertLess(relative_error.item(), 0.1 if implementation.endswith("fp8") else 0.4)
                finally:
                    torch.cuda.synchronize(operations.device)
                    backend.close()


if __name__ == "__main__":
    unittest.main()
