"""Optional attention adapters: CPU mocks test wiring, CUDA tests real kernels."""
from dataclasses import replace
import importlib.util
from pathlib import Path
import subprocess
import sys
import textwrap
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.modeling.gpt import GPTConfig


ROOT = Path(__file__).resolve().parents[1]


class AttentionBackendImportTests(unittest.TestCase):
    def test_catalog_import_does_not_import_optional_backend_or_torch(self):
        source = """
            import sys
            class ForbiddenImports:
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in ('torch', 'flash_attn'):
                        raise AssertionError('Eager backend import: ' + fullname)
            sys.meta_path.insert(0, ForbiddenImports())
            from tierweave.modeling.gpt import GPTComponents
            from tierweave.modeling.gpt.components import resolve_components
            factory = resolve_components(GPTComponents(attention='flash_attn'))['attention']
            assert callable(factory)
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_dependency_has_actionable_error_and_original_cause(self):
        from tierweave.modeling.gpt.components.attention import flash_attention

        with patch.dict(sys.modules, {"flash_attn": None}):
            with self.assertRaisesRegex(ImportError, "optional flash-attn") as error:
                flash_attention(GPTConfig(vocab_size=17, hidden_size=8, num_heads=2))
        self.assertIsInstance(error.exception.__cause__, ImportError)

    def test_unsupported_heads_fail_before_loading_the_backend(self):
        from tierweave.modeling.gpt.components.attention import flash_attention

        for width, dropout in ((514, 0.0), (512, 0.1)):
            with self.subTest(width=width, dropout=dropout), patch.dict(sys.modules, {"flash_attn": None}):
                with self.assertRaisesRegex(ValueError, "head dimension"):
                    flash_attention(GPTConfig(vocab_size=17, hidden_size=width, num_heads=2, dropout=dropout))

    def test_broken_native_dependency_preserves_its_loading_error(self):
        import builtins
        from tierweave.modeling.gpt.components.attention import flash_attention

        original_import = builtins.__import__
        native_error = OSError("incompatible native CUDA extension")

        def failing_import(name, *args, **kwargs):
            if name == "flash_attn":
                raise native_error
            return original_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=failing_import):
            with self.assertRaises(ImportError) as error:
                flash_attention(GPTConfig(vocab_size=17, hidden_size=8, num_heads=2))
        self.assertIs(error.exception.__cause__, native_error)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class MockFlashAttentionTests(unittest.TestCase):
    """CPU math validates the adapter, not FlashAttention kernel correctness."""

    @classmethod
    def setUpClass(cls):
        import torch

        previous_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

    def setUp(self):
        import torch
        from tierweave.modeling.gpt.components.attention import softmax as attention

        self.torch, self.attention = torch, attention
        self.config = GPTConfig(vocab_size=17, hidden_size=8, num_heads=2, num_layers=1)
        self.calls = []

        def packed_kernel(qkv, *, dropout_p, causal, deterministic):
            self.calls.append((tuple(qkv.shape), dropout_p, causal, deterministic))
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p, is_causal=causal,
            ).transpose(1, 2)

        package = ModuleType("flash_attn")
        package.flash_attn_qkvpacked_func = packed_kernel
        previous = sys.modules.get("flash_attn")
        sys.modules["flash_attn"] = package

        def restore_package():
            # Restore this optional module only: patch.dict(sys.modules) would
            # unload lazily imported PyTorch modules but keep their C++ registrations.
            if previous is None:
                sys.modules.pop("flash_attn", None)
            else:
                sys.modules["flash_attn"] = previous

        self.addCleanup(restore_package)

    def test_parameter_schema_initialization_and_rng_match_dense_attention(self):
        torch = self.torch
        for bias in (False, True):
            with self.subTest(bias=bias):
                config = replace(self.config, bias=bias)
                torch.manual_seed(81)
                expected = self.attention.sdpa_attention(config)
                state = torch.get_rng_state().clone()
                torch.manual_seed(81)
                actual = self.attention.flash_attention(config)
                self.assertEqual(tuple(actual.state_dict()), tuple(expected.state_dict()))
                for key, value in actual.state_dict().items():
                    torch.testing.assert_close(value, expected.state_dict()[key], rtol=0, atol=0)
                self.assertTrue(torch.equal(torch.get_rng_state(), state))
                self.assertEqual(list(actual.named_buffers()), [])

    def test_wrapper_packed_layout_causality_forward_and_gradients(self):
        torch = self.torch
        torch.manual_seed(66)
        expected = self.attention.sdpa_attention(self.config)
        actual = self.attention.flash_attention(self.config)
        actual.load_state_dict(expected.state_dict())
        source = torch.randn(2, 8, 5).transpose(1, 2)
        self.assertFalse(source.is_contiguous())
        left, right = source.detach().requires_grad_(), source.detach().requires_grad_()
        with patch.object(self.attention, "_check_flash_attention_tensor"):
            reference, output = expected(left), actual(right)
            cotangent = torch.randn_like(output)
            reference.backward(cotangent)
            output.backward(cotangent)
            changed = source.clone()
            changed[:, 3:] += 7
            prefix = actual(changed)[:, :3]
        torch.testing.assert_close(output, reference)
        torch.testing.assert_close(prefix, output[:, :3])
        torch.testing.assert_close(left.grad, right.grad)
        for name, parameter in actual.named_parameters():
            torch.testing.assert_close(parameter.grad, dict(expected.named_parameters())[name].grad)
        self.assertEqual(self.calls[0], ((2, 5, 3, 2, 4), 0.0, True, False))

    def test_eval_disables_dropout_and_deterministic_setting_reaches_kernel(self):
        torch = self.torch
        model = self.attention.flash_attention(replace(self.config, dropout=0.2))
        hidden = torch.zeros(2, 3, 8)
        with patch.object(self.attention, "_check_flash_attention_tensor"), \
                patch.object(torch, "are_deterministic_algorithms_enabled", return_value=True):
            model(hidden)
            model.eval()(hidden)
        self.assertEqual([call[1:] for call in self.calls], [(0.2, True, True), (0.0, True, True)])

    def test_unsupported_local_inputs_and_kernel_device_fail_without_fallback(self):
        torch = self.torch
        model = self.attention.flash_attention(self.config)
        for hidden in (torch.empty(2, 0, 8), torch.zeros(2, 3, 7), torch.ones(2, 3, 8, dtype=torch.int64)):
            with self.subTest(shape=hidden.shape), self.assertRaisesRegex(ValueError, "nonempty floating-point"):
                model(hidden)
        with self.assertRaisesRegex(ValueError, "NVIDIA CUDA"):
            model(torch.zeros(2, 3, 8))
        with self.assertRaises(TypeError):
            model(None)
        self.assertEqual(self.calls, [])
        with self.assertRaisesRegex(ValueError, "FP16/BF16"):
            self.attention._check_flash_attention_tensor(SimpleNamespace(
                device=torch.device("cuda"), dtype=torch.float32,
            ))
        with patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)), \
                self.assertRaisesRegex(ValueError, "Ampere"):
            self.attention._check_flash_attention_tensor(SimpleNamespace(
                device=torch.device("cuda"), dtype=torch.float16,
            ))

    def test_meta_injection_and_recompute_replay_match_retained_dropout_gradients(self):
        torch = self.torch
        from tierweave.training.adapters import FunctionalBlock

        config = replace(self.config, dropout=0.2)
        reference = self.attention.sdpa_attention(config)
        hidden, cotangent = torch.randn(2, 5, 8), torch.randn(2, 5, 8)
        reference_input = hidden.clone().requires_grad_()
        torch.manual_seed(199)
        expected = reference(reference_input)
        rng_after_forward = torch.get_rng_state().clone()
        expected.backward(cotangent)

        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy):
                model = self.attention.flash_attention(config)
                weights = {name: value.detach().clone() for name, value in reference.named_parameters()}
                model.to("meta")
                lease = SimpleNamespace(tensors=weights, released=False, version=0)
                gradients = {}
                sink = SimpleNamespace(parameter_version=lambda key: 0,
                                       accumulate=lambda key, value: gradients.__setitem__(key, value))
                block = FunctionalBlock(model, {key: key for key in weights}, activation_policy=policy)
                self.calls.clear()
                torch.manual_seed(199)
                with patch.object(self.attention, "_check_flash_attention_tensor"):
                    record = block.forward(hidden, lease, 0)
                    torch.testing.assert_close(record.output, expected)
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng_after_forward))
                    torch.rand(9)
                    current_rng = torch.get_rng_state().clone()
                    input_gradient = block.backward(record, cotangent, lease, sink)
                self.assertTrue(torch.equal(torch.get_rng_state(), current_rng))
                torch.testing.assert_close(input_gradient, reference_input.grad)
                for name, parameter in reference.named_parameters():
                    torch.testing.assert_close(gradients[name], parameter.grad)
                self.assertEqual(len(self.calls), 1 if policy == "retain" else 2)
                record.release()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class RealFlashAttentionCUDATests(unittest.TestCase):
    def setUp(self):
        import torch

        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("Real FlashAttention test requires an NVIDIA CUDA device")
        if torch.cuda.get_device_capability()[0] not in (8, 9):
            self.skipTest("This adapter currently targets Ampere/Ada/Hopper")
        if importlib.util.find_spec("flash_attn") is None:
            self.skipTest("Optional flash-attn package is not installed")

    def test_real_kernel_forward_and_backward_match_float32_reference(self):
        import torch
        from tierweave.modeling.gpt.components.attention import eager_attention, flash_attention

        config = GPTConfig(vocab_size=17, hidden_size=128, num_heads=2, num_layers=1, bias=False)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(17)
                actual = flash_attention(config).cuda().to(dtype=dtype)
                reference = eager_attention(config).cuda()
                reference.load_state_dict({name: value.float() for name, value in actual.state_dict().items()})
                hidden = torch.randn(2, 13, 128, device="cuda", dtype=dtype).requires_grad_()
                expected_input = hidden.detach().float().requires_grad_()
                output, expected = actual(hidden), reference(expected_input)
                cotangent = torch.randn_like(output)
                output.backward(cotangent)
                expected.backward(cotangent.float())
                torch.testing.assert_close(output.float(), expected, rtol=3e-2, atol=3e-3)
                torch.testing.assert_close(hidden.grad.float(), expected_input.grad, rtol=4e-2, atol=4e-3)
                for name, parameter in actual.named_parameters():
                    torch.testing.assert_close(parameter.grad.float(), dict(reference.named_parameters())[name].grad,
                                               rtol=4e-2, atol=4e-3)

    def test_real_kernel_cuda_dropout_replays_with_functional_meta_parameters(self):
        import torch
        from tierweave.modeling.gpt.components.attention import flash_attention
        from tierweave.training.adapters import FunctionalBlock

        config = GPTConfig(vocab_size=17, hidden_size=128, num_heads=2, num_layers=1,
                           bias=False, dropout=0.1)
        reference = flash_attention(config).cuda().to(dtype=torch.float16)
        hidden = torch.randn(2, 13, 128, device="cuda", dtype=torch.float16)
        cotangent = torch.randn_like(hidden)
        reference_input = hidden.clone().requires_grad_()
        torch.cuda.manual_seed(211)
        expected = reference(reference_input)
        expected.backward(cotangent)
        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy):
                blueprint = flash_attention(config).to("meta")
                weights = {name: value.detach().clone() for name, value in reference.named_parameters()}
                lease = SimpleNamespace(tensors=weights, released=False, version=0)
                gradients = {}
                sink = SimpleNamespace(parameter_version=lambda key: 0,
                                       accumulate=lambda key, value: gradients.__setitem__(key, value))
                block = FunctionalBlock(blueprint, {key: key for key in weights}, activation_policy=policy)
                torch.cuda.manual_seed(211)
                record = block.forward(hidden, lease, 0)
                torch.testing.assert_close(record.output, expected)
                torch.rand(9, device="cuda")
                current_rng = torch.cuda.get_rng_state().clone()
                gradient = block.backward(record, cotangent, lease, sink)
                self.assertTrue(torch.equal(torch.cuda.get_rng_state(), current_rng))
                torch.testing.assert_close(gradient, reference_input.grad, rtol=3e-3, atol=3e-3)
                for name, parameter in reference.named_parameters():
                    torch.testing.assert_close(gradients[name], parameter.grad, rtol=3e-3, atol=3e-3)
                record.release()


if __name__ == "__main__":
    unittest.main()
