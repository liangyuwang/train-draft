"""CPU spies validate FA4 adapter wiring; CUDA tests validate native kernels."""
from dataclasses import replace
import importlib.metadata
import importlib.util
from pathlib import Path
import subprocess
import sys
import textwrap
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.modeling.backends import flash_attention as backend
from tierweave.modeling.gpt import GPTConfig


ROOT = Path(__file__).resolve().parents[1]
CONFIG = GPTConfig(vocab_size=17, hidden_size=16, num_heads=2, num_layers=1)


class FlashAttention4ImportTests(unittest.TestCase):
    def test_catalog_and_decorator_do_not_import_torch_or_optional_kernel(self):
        source = """
            import sys
            class ForbiddenImports:
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in ('torch', 'flash_attn'):
                        raise AssertionError('Eager backend import: ' + fullname)
            sys.meta_path.insert(0, ForbiddenImports())
            from tierweave.modeling.gpt.components import get_component_info, use_components
            from tierweave.modeling.gpt.components.attention import flash_attention4
            info = get_component_info('attention', 'flash_attn4')
            assert info.supports('training') and info.supports('prefill')
            assert not info.supports('decode')
            assert info.parameter_schema == 'attention.qkv_projection.v1'
            assert 'flash-attn-4>=4.0.0b28,<4.1' in info.dependencies
            @use_components(attention='flash_attn4')
            def block(builder, index):
                raise AssertionError('Decoration must not construct a module')
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_dependency_preserves_original_cause(self):
        from tierweave.modeling.gpt.components.attention import flash_attention4

        with patch.dict(sys.modules, {"flash_attn.cute": None}):
            with self.assertRaisesRegex(ImportError, "optional flash-attn-4") as error:
                flash_attention4(CONFIG)
        self.assertIsInstance(error.exception.__cause__, ImportError)

    def test_broken_native_dependency_preserves_original_cause(self):
        import builtins
        from tierweave.modeling.gpt.components.attention import flash_attention4

        original = builtins.__import__
        native_error = OSError("incompatible CuTe native dependency")

        def failing_import(name, *args, **kwargs):
            if name == "flash_attn.cute":
                raise native_error
            return original(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=failing_import):
            with self.assertRaises(ImportError) as error:
                flash_attention4(CONFIG)
        self.assertIs(error.exception.__cause__, native_error)

    def test_unsupported_configuration_fails_before_optional_import(self):
        from tierweave.modeling.gpt.components.attention import flash_attention4

        with patch.dict(sys.modules, {"flash_attn.cute": None}):
            for head in (4, 12, 136, 256):
                with self.subTest(head=head), self.assertRaisesRegex(ValueError, "head dimension"):
                    flash_attention4(replace(CONFIG, hidden_size=2 * head))
            with self.assertRaisesRegex(ValueError, "dropout=0"):
                flash_attention4(replace(CONFIG, dropout=0.1))
            with self.assertRaisesRegex(TypeError, "GPTConfig"):
                flash_attention4(None)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class MockFlashAttention4Tests(unittest.TestCase):
    """The CPU SDPA spy checks the adapter, not the CUDA implementation."""

    @classmethod
    def setUpClass(cls):
        import torch

        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def setUp(self):
        import torch
        from tierweave.modeling.gpt.components.attention import softmax as flash4
        from tierweave.modeling.gpt.components.attention import sdpa_attention

        self.torch, self.flash4, self.sdpa = torch, flash4, sdpa_attention
        self.calls = []

        def kernel(q, k, v, *, causal, deterministic):
            self.calls.append((tuple(q.shape), tuple(k.shape), tuple(v.shape), causal, deterministic))
            value = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal,
            ).transpose(1, 2)
            return value, None

        self.package = ModuleType("flash_attn.cute")
        self.package.flash_attn_func = kernel
        parent = ModuleType("flash_attn")
        parent.__path__ = []
        parent.cute = self.package
        previous = {name: sys.modules.get(name) for name in ("flash_attn", "flash_attn.cute")}
        sys.modules.update({"flash_attn": parent, "flash_attn.cute": self.package})

        def restore_packages():
            # Avoid patch.dict(sys.modules) across lazy torch imports: unloading
            # Python modules would leave their native registrations behind.
            for name, value in previous.items():
                if value is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value

        self.addCleanup(restore_packages)

    def test_parameter_schema_initialization_and_rng_match_dense_attention(self):
        torch = self.torch
        for bias in (False, True):
            with self.subTest(bias=bias):
                config = replace(CONFIG, bias=bias)
                torch.manual_seed(81)
                expected = self.sdpa(config)
                rng_after = torch.get_rng_state().clone()
                torch.manual_seed(81)
                actual = self.flash4.flash_attention4(config)
                self.assertEqual(tuple(actual.state_dict()), tuple(expected.state_dict()))
                for name, value in actual.state_dict().items():
                    torch.testing.assert_close(value, expected.state_dict()[name], rtol=0, atol=0)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng_after))
                self.assertEqual(list(actual.named_buffers()), [])

    def test_qkv_layout_causality_forward_and_backward_match_sdpa(self):
        torch = self.torch
        torch.manual_seed(17)
        expected, actual = self.sdpa(CONFIG), self.flash4.flash_attention4(CONFIG)
        actual.load_state_dict(expected.state_dict())
        source = torch.randn(2, 16, 5).transpose(1, 2)
        self.assertFalse(source.is_contiguous())
        left, right = source.detach().requires_grad_(), source.detach().requires_grad_()
        with patch.object(backend, "_check_qkv"):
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
        self.assertEqual(self.calls[0], ((2, 5, 2, 8),) * 3 + (True, False))

    def test_training_and_eval_forward_deterministic_policy_without_dropout_argument(self):
        torch = self.torch
        actual = self.flash4.flash_attention4(CONFIG)
        with patch.object(backend, "_check_qkv"), \
                patch.object(torch, "are_deterministic_algorithms_enabled", return_value=True):
            actual(torch.zeros(2, 5, 16))
            actual.eval()(torch.zeros(2, 5, 16))
        self.assertEqual([call[-2:] for call in self.calls], [(True, True), (True, True)])

    def test_invalid_inputs_and_hardware_fail_without_kernel_fallback(self):
        torch = self.torch
        actual = self.flash4.flash_attention4(CONFIG)
        for hidden in (torch.empty(2, 0, 16), torch.zeros(2, 5, 15),
                       torch.ones(2, 5, 16, dtype=torch.int64), torch.zeros(16)):
            with self.subTest(shape=hidden.shape), self.assertRaisesRegex(ValueError, "nonempty floating-point"):
                actual(hidden)
        with self.assertRaisesRegex(TypeError, "expects a Tensor"):
            actual(None)
        with self.assertRaisesRegex(ValueError, "NVIDIA CUDA"):
            actual(torch.zeros(2, 5, 16))
        self.assertEqual(self.calls, [])
        with self.assertRaisesRegex(ValueError, "FP16/BF16"):
            backend._check_qkv(torch, SimpleNamespace(
                device=torch.device("cuda:0"), dtype=torch.float32,
            ), "flash_attn4")
        for capability in ((8, 0), (12, 0)):
            with self.subTest(capability=capability), \
                    patch.object(torch.cuda, "get_device_capability", return_value=capability), \
                    self.assertRaisesRegex(ValueError, "NVIDIA GPU"):
                backend._check_qkv(torch, SimpleNamespace(
                    device=torch.device("cuda:0"), dtype=torch.float16,
                ), "flash_attn4")
        with patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)), \
                patch.object(torch.cuda, "current_device", return_value=1), \
                self.assertRaisesRegex(ValueError, "current CUDA device"):
            backend._check_qkv(torch, SimpleNamespace(
                device=torch.device("cuda:0"), dtype=torch.float16,
            ), "flash_attn4")

    def test_architecture_follows_projection_device_but_current_device_is_checked_each_call(self):
        torch = self.torch
        qkv = SimpleNamespace(device=torch.device("cuda:0"), dtype=torch.float16)
        with patch.object(torch.cuda, "get_device_capability", side_effect=[(9, 0), (10, 0)]) as capability, \
                patch.object(torch.cuda, "current_device", side_effect=[0, 1, 1]):
            backend._check_qkv(torch, qkv, "flash_attn4")
            with self.assertRaisesRegex(ValueError, "current CUDA device"):
                backend._check_qkv(torch, qkv, "flash_attn4")
            qkv.device = torch.device("cuda:1")
            backend._check_qkv(torch, qkv, "flash_attn4")
        self.assertEqual([call.args for call in capability.call_args_list], [(0,), (1,)])

    def test_incompatible_backend_return_contract_fails_explicitly(self):
        torch = self.torch
        for result in (torch.zeros(2, 5, 2, 8), (torch.zeros(2, 5, 16), None)):
            with self.subTest(shape=getattr(result, "shape", None)):
                self.package.flash_attn_func = lambda *args, **kwargs: result
                actual = self.flash4.flash_attention4(CONFIG)
                with patch.object(backend, "_check_qkv"), self.assertRaises(RuntimeError):
                    actual(torch.zeros(2, 5, 16))

    def test_functional_meta_parameters_and_recompute_match_dense_gradients(self):
        torch = self.torch
        from tierweave.training.adapters import FunctionalBlock

        reference = self.sdpa(CONFIG)
        hidden, cotangent = torch.randn(2, 5, 16), torch.randn(2, 5, 16)
        reference_input = hidden.clone().requires_grad_()
        expected = reference(reference_input)
        expected.backward(cotangent)
        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy):
                blueprint = self.flash4.flash_attention4(CONFIG).to("meta")
                weights = {name: value.detach().clone() for name, value in reference.named_parameters()}
                lease = SimpleNamespace(tensors=weights, released=False, version=0)
                gradients = {}
                sink = SimpleNamespace(parameter_version=lambda key: 0,
                                       accumulate=lambda key, value: gradients.__setitem__(key, value))
                block = FunctionalBlock(blueprint, {key: key for key in weights}, activation_policy=policy)
                self.calls.clear()
                with patch.object(backend, "_check_qkv"):
                    record = block.forward(hidden, lease, 0)
                    torch.testing.assert_close(record.output, expected)
                    gradient = block.backward(record, cotangent, lease, sink)
                torch.testing.assert_close(gradient, reference_input.grad)
                for name, parameter in reference.named_parameters():
                    torch.testing.assert_close(gradients[name], parameter.grad)
                self.assertEqual(len(self.calls), 1 if policy == "retain" else 2)
                record.release()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class RealFlashAttention4CUDATests(unittest.TestCase):
    def setUp(self):
        import torch

        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("Real FA4 kernel test requires an NVIDIA CUDA device")
        if torch.cuda.get_device_capability()[0] not in (9, 10):
            self.skipTest("This FA4 adapter currently supports compatible NVIDIA GPUs")
        try:
            importlib.metadata.version("flash-attn-4")
        except importlib.metadata.PackageNotFoundError:
            self.skipTest("Optional flash-attn-4 package is not installed")

    def test_real_kernel_forward_backward_and_meta_recompute_match_reference(self):
        import torch
        from tierweave.modeling.gpt.components.attention import eager_attention
        from tierweave.modeling.gpt.components.attention import flash_attention4
        from tierweave.training.adapters import FunctionalBlock

        config = replace(CONFIG, hidden_size=128, bias=False)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(17)
                actual = flash_attention4(config).cuda().to(dtype=dtype)
                reference = eager_attention(config).cuda()
                reference.load_state_dict({name: value.float() for name, value in actual.state_dict().items()})
                hidden = torch.randn(2, 13, 128, device="cuda", dtype=dtype).requires_grad_()
                reference_input = hidden.detach().float().requires_grad_()
                output, expected = actual(hidden), reference(reference_input)
                cotangent = torch.randn_like(output)
                output.backward(cotangent)
                expected.backward(cotangent.float())
                torch.testing.assert_close(output.float(), expected, rtol=3e-2, atol=3e-3)
                torch.testing.assert_close(hidden.grad.float(), reference_input.grad, rtol=4e-2, atol=4e-3)
                for name, parameter in actual.named_parameters():
                    torch.testing.assert_close(parameter.grad.float(), dict(reference.named_parameters())[name].grad,
                                               rtol=4e-2, atol=4e-3)
                for policy in ("retain", "recompute"):
                    blueprint = flash_attention4(config).to("meta")
                    weights = {name: value.detach().clone() for name, value in actual.named_parameters()}
                    lease = SimpleNamespace(tensors=weights, released=False, version=0)
                    gradients = {}
                    sink = SimpleNamespace(parameter_version=lambda key: 0,
                                           accumulate=lambda key, value: gradients.__setitem__(key, value))
                    block = FunctionalBlock(blueprint, {key: key for key in weights}, activation_policy=policy)
                    record = block.forward(hidden.detach(), lease, 0)
                    torch.testing.assert_close(record.output, output)
                    gradient = block.backward(record, cotangent, lease, sink)
                    torch.testing.assert_close(gradient, hidden.grad, rtol=3e-3, atol=3e-3)
                    for name, parameter in actual.named_parameters():
                        torch.testing.assert_close(gradients[name], parameter.grad, rtol=3e-3, atol=3e-3)
                    record.release()


if __name__ == "__main__":
    unittest.main()
