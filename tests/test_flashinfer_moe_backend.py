"""Public fused-MoE API plumbing, prepared weights and invocation lifetime.

CPU FP8 substitutes implement real E4M3 block encoding. NVFP4 substitutes only
verify layout/scalar plumbing; optional NVIDIA GPU tests exercise the actual library.
"""
from importlib import util
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import weakref


BACKEND = "tierweave.modeling.backends.flashinfer_moe"


class MoEBackendImportTests(unittest.TestCase):
    def test_import_is_inert(self):
        script = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.split('.')[0] in ('torch', 'flashinfer', 'triton')
                or fullname.startswith(('tierweave.inference', 'tierweave.runtime', 'tierweave.training'))):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from tierweave.modeling.backends.flashinfer_moe import FlashInferMoEBackend
assert not any(name.startswith(('tierweave.inference', 'tierweave.runtime', 'tierweave.training')) for name in sys.modules)
"""
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True,
                                text=True, cwd=Path(__file__).resolve().parents[1], timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(util.find_spec("torch"), "PyTorch is unavailable")
class MoEBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def setUp(self):
        self.device = self.torch.device("cpu")
        self.num_experts, self.hidden, self.intermediate, self.top_k = 4, 128, 256, 2
        self.prepared_count = self.activation_count = self.call_count = 0
        self.prepared_refs = []
        self.recipe = None

    def weights(self):
        torch = self.torch
        shapes = ((self.intermediate, self.hidden), (self.intermediate, self.hidden),
                  (self.hidden, self.intermediate)) * self.num_experts
        return tuple(torch.randn(shape, dtype=torch.bfloat16) * 0.03 for shape in shapes)

    def inputs(self, rows=7):
        torch = self.torch
        hidden = torch.randn(rows, self.hidden, dtype=torch.bfloat16) * 0.5
        # Leave one expert empty and route uneven token counts to the others.
        ids = (torch.arange(rows)[:, None] + torch.arange(self.top_k)) % (self.num_experts - 1)
        gates = torch.randn(rows, self.top_k).softmax(-1)
        return hidden, ids, gates

    def quantize_activation(self, value):
        torch = self.torch
        blocks = value.float().reshape(value.shape[0], -1, 128)
        scales = blocks.abs().amax(-1).clamp_min(1e-12) / 448.0
        quantized = (blocks / scales[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        return quantized.reshape(value.shape), scales.t().contiguous()

    def quantize_weight(self, value):
        torch = self.torch
        experts, n, k = value.shape
        blocks = value.float().reshape(experts, n // 128, 128, k // 128, 128)
        scales = blocks.abs().amax((2, 4)).clamp_min(1e-12) / 448.0
        quantized = (blocks / scales[:, :, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        return quantized.reshape(value.shape), scales

    def dequantize_weight(self, value, scale):
        experts, n, k = value.shape
        return (value.float().reshape(experts, n // 128, 128, k // 128, 128)
                * scale[:, :, None, :, None]).reshape(value.shape)

    def api(self, implementation):
        torch = self.torch
        fp8 = implementation == "flashinfer_fp8_moe"
        quant = object()

        def prepare_weights(w1, w2, **kwargs):
            self.assertFalse(torch.is_inference_mode_enabled())
            self.assertEqual(tuple(w1.shape), (self.num_experts, 2 * self.intermediate, self.hidden))
            self.assertEqual(tuple(w2.shape), (self.num_experts, self.hidden, self.intermediate))
            self.assertIs(kwargs["quant"], quant)
            self.assertEqual(kwargs["num_local_experts"], self.num_experts)
            self.prepared_count += 1
            if fp8:
                q1, s1 = self.quantize_weight(w1)
                q2, s2 = self.quantize_weight(w2)
                view = {"gemm1_weights": q1, "gemm1_weights_scale": s1,
                        "gemm2_weights": q2, "gemm2_weights_scale": s2}
            else:
                self.assertEqual(kwargs["permute_cache"], {})
                # Deliberately opaque fake scales: the adapter must pass these
                # through, not recompute, transpose or reinterpret them.
                ones = torch.ones(self.num_experts)
                view = {"gemm1_weights": w1.clone(), "gemm1_weights_scale": torch.tensor([11.0]),
                        "gemm2_weights": w2.clone(), "gemm2_weights_scale": torch.tensor([13.0]),
                        "output1_scale_scalar": ones, "output1_scale_gate_scalar": ones,
                        "output2_scale_scalar": ones, "gemm1_alpha": ones}
            self.prepared_refs.extend(weakref.ref(value) for value in view.values())
            return view

        def prepare_activations(value, **kwargs):
            self.assertIs(kwargs["quant"], quant)
            self.activation_count += 1
            return self.quantize_activation(value) if fp8 else (value.clone(), torch.tensor([17.0]))

        def kernel(**kwargs):
            self.call_count += 1
            self.assertEqual(kwargs["local_expert_offset"], 0)
            self.assertEqual(kwargs["local_num_experts"], self.num_experts)
            self.assertTrue(kwargs["do_finalize"])
            self.assertIsNone(kwargs["routing_bias"])
            self.assertIsNone(kwargs["routed_scaling_factor"])
            ids, gates = kwargs["topk_ids"]
            self.assertEqual(ids.dtype, torch.int32)
            self.assertEqual(gates.dtype, torch.float32)
            hidden = kwargs["hidden_states"]
            if fp8:
                self.assertFalse(kwargs["use_shuffled_weight"])
                hidden = (hidden.float().reshape(hidden.shape[0], -1, 128)
                          * kwargs["hidden_states_scale"].t()[..., None]).reshape(hidden.shape)
                w1 = self.dequantize_weight(kwargs["gemm1_weights"], kwargs["gemm1_weights_scale"])
                w2 = self.dequantize_weight(kwargs["gemm2_weights"], kwargs["gemm2_weights_scale"])
            else:
                for name in ("gemm1_bias", "gemm1_beta", "gemm1_clamp_limit", "gemm2_bias", "nvfp4_4over6"):
                    self.assertIsNone(kwargs[name])
                self.assertEqual(kwargs["gemm1_weights_scale"].item(), 11.0)
                self.assertEqual(kwargs["gemm2_weights_scale"].item(), 13.0)
                self.assertEqual(kwargs["hidden_states_scale"].item(), 17.0)
                self.assertIs(kwargs["output1_scale_scalar"], kwargs["gemm1_alpha"])
                w1, w2 = kwargs["gemm1_weights"].float(), kwargs["gemm2_weights"].float()
            output = torch.zeros(hidden.shape, dtype=torch.float32, device=hidden.device)
            for expert in range(self.num_experts):
                rows, slots = torch.where(ids == expert)
                up, gate = (hidden[rows].float() @ w1[expert].t()).split(self.intermediate, dim=-1)
                activated = up * torch.nn.functional.silu(gate)
                if fp8 and rows.numel():
                    encoded, scales = self.quantize_activation(activated)
                    activated = (encoded.float().reshape(rows.numel(), -1, 128)
                                 * scales.t()[..., None]).reshape(activated.shape)
                output.index_add_(0, rows, (activated @ w2[expert].t()) * gates[rows, slots, None])
            result = output.to(torch.bfloat16)
            return result if fp8 else [result]

        prepare = SimpleNamespace(prepare_weights=prepare_weights, prepare_activations=prepare_activations)
        return prepare, quant, kernel, None if fp8 else lambda: self.recipe

    def backend(self, implementation="flashinfer_fp8_moe"):
        from tierweave.modeling.backends.flashinfer_moe import FlashInferMoEBackend

        with mock.patch(BACKEND + "._check_device"), mock.patch(BACKEND + "._load_moe_api", side_effect=self.api):
            backend = FlashInferMoEBackend(implementation, self.hidden, self.intermediate,
                                          self.num_experts, self.top_k, self.torch.bfloat16, self.device)
        self.addCleanup(backend.close)
        return backend

    def reference(self, hidden, ids, gates, weights):
        torch = self.torch
        output = torch.zeros(hidden.shape, dtype=torch.float32, device=hidden.device)
        for expert in range(self.num_experts):
            rows, slots = torch.where(ids == expert)
            gate, up, down = weights[3 * expert:3 * expert + 3]
            projected = torch.nn.functional.silu(hidden[rows].float() @ gate.float().t())
            projected *= hidden[rows].float() @ up.float().t()
            output.index_add_(0, rows, (projected @ down.float().t()) * gates[rows, slots, None])
        return output

    def test_explicit_native_operands_reuse_weights_and_keep_routing_live(self):
        torch = self.torch
        for implementation in ("flashinfer_fp8_moe", "flashinfer_nvfp4_moe"):
            with self.subTest(implementation=implementation), torch.no_grad():
                backend, weights = self.backend(implementation), self.weights()
                hidden, ids, gates = self.inputs()
                original = backend.operands(hidden, ids, gates, weights)
                changed_hidden, changed_ids, changed_gates = self.inputs()
                changed_ids = (changed_ids + 1) % self.num_experts
                current = backend.operands(changed_hidden, changed_ids, changed_gates, weights)
                self.assertEqual(backend.borrowed_inputs, tuple(range(3, len(current))))
                for index in backend.borrowed_inputs:
                    self.assertIs(current[index], original[index])
                expected = backend.run(changed_hidden, changed_ids, changed_gates, weights)
                with mock.patch.object(backend, "_prepare_weights", side_effect=AssertionError("weight preparation")):
                    torch.testing.assert_close(backend.calculate(*current), expected, rtol=0, atol=0)
                    zero_gates = (*current[:2], torch.zeros_like(changed_gates), *current[3:])
                    self.assertEqual(backend.calculate(*zero_gates).count_nonzero().item(), 0)
                weights[0].add_(1)
                with self.assertRaisesRegex(RuntimeError, "weight changed"):
                    backend.operands(hidden, ids, gates, weights)

    def test_fp8_block_math_ragged_routing_and_weight_preparation_once(self):
        torch = self.torch
        backend, weights = self.backend(), self.weights()
        with torch.inference_mode():
            for rows in (48, 1, 7, 1):
                hidden, ids, gates = self.inputs(rows)
                actual = backend.run(hidden, ids, gates, weights)
                expected = self.reference(hidden, ids, gates, weights)
                self.assertLess(((actual.float() - expected).norm() / expected.norm()).item(), 0.12)
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertEqual(tuple(actual.shape), (rows, self.hidden))
        self.assertEqual((self.prepared_count, self.activation_count, self.call_count), (1, 4, 4))

    def test_nvfp4_public_preparation_and_scalars_pass_unchanged(self):
        torch = self.torch
        backend, weights = self.backend("flashinfer_nvfp4_moe"), self.weights()
        with torch.no_grad():
            for rows in (1, 9):
                hidden, ids, gates = self.inputs(rows)
                actual = backend.run(hidden, ids, gates, weights)
                expected = self.reference(hidden, ids, gates, weights).to(torch.bfloat16)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual((self.prepared_count, self.activation_count), (1, 2))

    def test_sources_requests_and_prepared_storage_lifetime(self):
        torch = self.torch
        backend, weights = self.backend("flashinfer_nvfp4_moe"), self.weights()
        hidden, ids, gates = self.inputs()
        refs = [weakref.ref(value) for value in (*weights, hidden, ids, gates)]
        with torch.no_grad():
            output = backend.run(hidden, ids, gates, weights)
        # W1/W2 copies plus two opaque scales and one shared expert scalar.
        expected_bytes = self.num_experts * 3 * self.hidden * self.intermediate * 2 + 8 + self.num_experts * 4
        self.assertEqual(backend.nbytes, expected_bytes)
        self.assertGreater(backend.nbytes, 0)
        del weights, hidden, ids, gates, output
        self.assertTrue(all(item() is None for item in refs))
        self.assertTrue(all(item() is not None for item in self.prepared_refs))
        backend.close()
        self.assertEqual(backend.nbytes, 0)
        self.assertTrue(all(item() is None for item in self.prepared_refs))
        backend.close()
        with self.assertRaisesRegex(RuntimeError, "closed"), torch.no_grad():
            backend.run(None, None, None, ())

    def test_changed_weight_identity_or_numerical_version_rejects(self):
        torch = self.torch
        for replacement in (False, True):
            backend, weights = self.backend(), self.weights()
            hidden, ids, gates = self.inputs()
            with torch.no_grad():
                backend.run(hidden, ids, gates, weights)
                if replacement:
                    weights = (weights[0].clone(), *weights[1:])
                else:
                    weights[0].add_(1)
                with self.assertRaisesRegex(RuntimeError, "weight changed"):
                    backend.run(hidden, ids, gates, weights)

    def test_inference_tensor_source_uses_identity_without_version_counter(self):
        torch = self.torch
        backend = self.backend()
        with torch.inference_mode():
            weights = self.weights()
            hidden, ids, gates = self.inputs()
            backend.run(hidden, ids, gates, weights)
            backend.run(hidden, ids, gates, weights)
        self.assertEqual(self.prepared_count, 1)

    def test_failures_do_not_retain_partial_preparation_or_discard_live_pack(self):
        torch = self.torch
        backend, weights = self.backend(), self.weights()
        hidden, ids, gates = self.inputs()
        original = backend._prepare.prepare_weights
        with torch.no_grad(), mock.patch.object(backend._prepare, "prepare_weights", side_effect=RuntimeError("prepare")):
            with self.assertRaisesRegex(RuntimeError, "prepare"):
                backend.run(hidden, ids, gates, weights)
        self.assertEqual(backend.nbytes, 0)
        self.assertIsNone(backend._sources)
        self.assertIs(backend._prepare.prepare_weights, original)
        def fail_launch(**kwargs):
            raise RuntimeError("launch")

        with torch.no_grad(), mock.patch.object(backend, "_kernel", fail_launch):
            with self.assertRaisesRegex(RuntimeError, "launch"):
                backend.run(hidden, ids, gates, weights)
        self.assertGreater(backend.nbytes, 0)
        backend.close()
        self.assertTrue(all(item() is None for item in self.prepared_refs))

    def test_nvfp4_recipe_guard_on_construction_and_warm_execution(self):
        torch = self.torch
        self.recipe = object()
        with self.assertRaisesRegex(ValueError, "4OVER6"):
            self.backend("flashinfer_nvfp4_moe")
        self.recipe = None
        backend, weights = self.backend("flashinfer_nvfp4_moe"), self.weights()
        hidden, ids, gates = self.inputs()
        with torch.no_grad():
            backend.run(hidden, ids, gates, weights)
            self.recipe = object()
            with self.assertRaisesRegex(ValueError, "4OVER6"):
                backend.run(hidden, ids, gates, weights)
        self.assertEqual(self.activation_count, 1)

    def test_dtype_geometry_routing_and_execution_guards(self):
        torch = self.torch
        from tierweave.modeling.backends.flashinfer_moe import FlashInferMoEBackend

        invalid = [("other", 128, 256, 4, 2, torch.bfloat16),
                   ("flashinfer_fp8_moe", 127, 256, 4, 2, torch.bfloat16),
                   ("flashinfer_fp8_moe", 128, 0, 4, 2, torch.bfloat16),
                   ("flashinfer_fp8_moe", 128, 256, 4, 5, torch.bfloat16),
                   ("flashinfer_fp8_moe", 128, 256, 4, 2, torch.float16)]
        for args in invalid:
            with self.subTest(args=args), self.assertRaises(ValueError), mock.patch(BACKEND + "._load_moe_api") as load:
                FlashInferMoEBackend(*args, self.device)
            load.assert_not_called()
        with self.assertRaisesRegex(ValueError, "NVIDIA GPU"):
            FlashInferMoEBackend("flashinfer_fp8_moe", 128, 256, 4, 2, torch.bfloat16, self.device)
        backend, weights = self.backend(), self.weights()
        hidden, ids, gates = self.inputs()
        with self.assertRaisesRegex(RuntimeError, "gradients"):
            backend.run(hidden, ids, gates, weights)
        with torch.no_grad():
            for values in ((hidden.float(), ids, gates, weights), (hidden[:, :-1], ids, gates, weights),
                           (hidden, ids, gates.bfloat16(), weights), (hidden, ids[:, :1], gates, weights),
                           (hidden, ids, gates, weights[:-1]),
                           (hidden, ids, gates, (weights[0].t(), *weights[1:]))):
                with self.assertRaises(ValueError):
                    backend.run(*values)
            with torch.autocast("cpu", dtype=torch.bfloat16), self.assertRaisesRegex(RuntimeError, "autocast"):
                backend.run(hidden, ids, gates, weights)

    def test_dependency_failure_is_lazy_and_explicit(self):
        from tierweave.modeling.backends.flashinfer_moe import _load_moe_api

        with mock.patch("tierweave.modeling.backends.flashinfer_linear.version", side_effect=PackageNotFoundError):
            with self.assertRaisesRegex(ImportError, "0.7.6"):
                _load_moe_api("flashinfer_fp8_moe")

    def test_real_nvidia_gpu_flashinfer_fp8_and_nvfp4(self):
        torch = self.torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
            self.skipTest("Requires a supported NVIDIA GPU")
        try:
            installed = version("flashinfer-python")
        except PackageNotFoundError:
            self.skipTest("FlashInfer is unavailable")
        if installed.split("+")[0].split(".")[:3] != ["0", "7", "6"]:
            self.skipTest("Requires FlashInfer 0.7.6.x")
        from tierweave.modeling.backends.flashinfer_moe import FlashInferMoEBackend
        from tierweave.runtime.backends.graphs import prepare_cuda_graph

        device = torch.device("cuda", torch.cuda.current_device())
        weights = tuple(value.to(device) for value in self.weights())
        for implementation, tolerance in (("flashinfer_fp8_moe", 0.15), ("flashinfer_nvfp4_moe", 0.5)):
            backend = FlashInferMoEBackend(implementation, self.hidden, self.intermediate,
                                          self.num_experts, self.top_k, torch.bfloat16, device)
            try:
                for rows in (1, 48):
                    with self.subTest(implementation=implementation, rows=rows), torch.no_grad():
                        hidden, ids, gates = (value.to(device) for value in self.inputs(rows))
                        actual = backend.run(hidden, ids, gates, weights)
                        expected = self.reference(hidden, ids, gates, weights)
                        torch.cuda.synchronize()
                        self.assertEqual(actual.dtype, torch.bfloat16)
                        self.assertTrue(torch.isfinite(actual).all())
                        self.assertLess(((actual.float() - expected).norm() / expected.norm()).item(), tolerance)
                        operands = backend.operands(hidden, ids, gates, weights)
                        graph = prepare_cuda_graph(backend.calculate, operands,
                                                   borrowed_inputs=backend.borrowed_inputs)
                        try:
                            # Changed routing and gates must remain graph inputs.
                            current = backend.operands(hidden * 0.5, (ids + 1) % self.num_experts,
                                                       gates.flip(-1).contiguous(), weights)
                            expected_graph = backend.calculate(*current)
                            self.assertTrue(graph.matches(current))
                            torch.testing.assert_close(graph(*current), expected_graph)
                        finally:
                            graph.close()
            finally:
                torch.cuda.synchronize()
                backend.close()


if __name__ == "__main__":
    unittest.main()
