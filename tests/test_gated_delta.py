"""Gated DeltaNet math, explicit FLA contract and functional weight rebinding.

CPU substitutes use the matrix form of the recurrence, not the external kernel.
The conditional CUDA test is the only test that executes an installed FLA kernel.
"""
from contextlib import contextmanager
from dataclasses import replace
import importlib.util
from pathlib import Path
import subprocess
import sys
import textwrap
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.modeling.backends.fla import check_fla_input
from tierweave.modeling.gpt import GPTConfig, get_component_info
from tierweave.modeling.gpt.components.attention import gated_delta


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def _fla_substitute(torch, calls, *, bad_output=None):
    """Independent affine-matrix recurrence behind the public FLA signature."""
    def kernel(*, q, k, v, g, beta, scale, initial_state, output_final_state,
               use_qk_l2norm_in_kernel):
        calls.append({"q": q, "k": k, "v": v, "g": g, "beta": beta,
                      "scale": scale, "initial_state": initial_state,
                      "output_final_state": output_final_state,
                      "normalize": use_qk_l2norm_in_kernel})
        if bad_output is not None:
            return bad_output(q, v)
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        state = torch.zeros(q.shape[0], q.shape[2], q.shape[-1], v.shape[-1],
                            dtype=dtype, device=q.device)
        eye = torch.eye(q.shape[-1], dtype=dtype, device=q.device)
        outputs = []
        for index in range(q.shape[1]):
            key = k[:, index].to(dtype).unsqueeze(-1)
            strength = beta[:, index].to(dtype)[..., None, None]
            transition = (eye - strength * (key @ key.transpose(-1, -2)))
            state = transition @ (state * g[:, index].to(dtype).exp()[..., None, None])
            state = state + strength * key @ v[:, index].to(dtype).unsqueeze(-2)
            outputs.append((q[:, index].to(dtype).unsqueeze(-2) @ state).squeeze(-2) * scale)
        return torch.stack(outputs, dim=1).to(v.dtype), None

    modules = {}
    for name in ("fla", "fla.ops", "fla.ops.gated_delta_rule"):
        modules[name] = ModuleType(name)
        modules[name].__path__ = []
    modules["fla.ops.gated_delta_rule"].chunk_gated_delta_rule = kernel
    previous = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        with patch.object(gated_delta, "_check_fla_input"):
            yield
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class GatedDeltaMetadataTests(unittest.TestCase):
    def test_metadata_does_not_load_torch_fla_or_training(self):
        source = """
            import sys
            class ForbiddenImports:
                def find_spec(self, fullname, path=None, target=None):
                    for prefix in ('torch', 'fla', 'triton', 'tierweave.training', 'tierweave.runtime'):
                        if fullname == prefix or fullname.startswith(prefix + '.'):
                            raise AssertionError('Eager import: ' + fullname)
            sys.meta_path.insert(0, ForbiddenImports())
            from tierweave.modeling.gpt.components.attention.gated_delta import (
                gated_delta_attention, fla_gated_delta_attention,
            )
            from tierweave.modeling.gpt.components import get_component_info
            assert get_component_info('attention', 'gated_delta').supports('training')
            assert get_component_info('attention', 'fla_gated_delta').supports('prefill')
            assert not get_component_info('attention', 'gated_delta').supports('decode')
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_shared_parameter_schema_and_explicit_backend_contract(self):
        native = get_component_info("attention", "gated_delta")
        fused = get_component_info("attention", "fla_gated_delta")
        self.assertEqual(native.parameter_schema, fused.parameter_schema)
        self.assertEqual(native.modes, ("training", "prefill"))
        self.assertEqual(fused.modes, native.modes)
        self.assertEqual(fused.backend, "fla")
        self.assertEqual(fused.devices, ("cuda",))
        self.assertEqual(fused.dtypes, ("float16", "bfloat16"))
        self.assertIn("flash-linear-attention", fused.dependencies)

    def test_invalid_config_fails_before_loading_optional_dependency(self):
        config = GPTConfig(vocab_size=19, hidden_size=32, num_heads=2)
        with patch.dict(sys.modules, {"fla": None}):
            for options in ({"head_dim": 0}, {"value_head_dim": True}, {"scale": 0},
                            {"scale": float("nan")}, {"qk_norm_eps": -1}):
                for factory in (gated_delta.gated_delta_attention, gated_delta.fla_gated_delta_attention):
                    with self.subTest(options=options, factory=factory.__name__), self.assertRaises(ValueError):
                        factory(config, **options)
            with self.assertRaisesRegex(ValueError, "dropout=0"):
                gated_delta.fla_gated_delta_attention(replace(config, dropout=0.1))
            with self.assertRaisesRegex(ValueError, "head_dim"):
                gated_delta.fla_gated_delta_attention(config, head_dim=24)

    def test_missing_dependency_keeps_original_error(self):
        with patch.dict(sys.modules, {"fla": None}):
            with self.assertRaisesRegex(ImportError, "flash-linear-attention") as error:
                gated_delta.fla_gated_delta_attention(GPTConfig(vocab_size=19, hidden_size=32, num_heads=2))
        self.assertIsInstance(error.exception.__cause__, ImportError)

    def test_explicit_architecture_is_reused_but_current_device_is_checked_each_call(self):
        capability = Mock(side_effect=lambda index: (8, 0) if index == 1 else (7, 5))
        current = Mock(return_value=1)
        torch = SimpleNamespace(version=SimpleNamespace(hip=None), float16=object(), bfloat16=object(),
                                cuda=SimpleNamespace(get_device_capability=capability, current_device=current))
        hidden = SimpleNamespace(device=SimpleNamespace(type="cuda", index=1), dtype=torch.float16)
        with patch.dict(sys.modules, {"torch": torch}):
            check_fla_input(hidden)
            current.return_value = 0
            with self.assertRaisesRegex(ValueError, "current CUDA device"):
                check_fla_input(hidden)
            capability.assert_called_once_with(1)
            hidden.device.index = 0
            with self.assertRaisesRegex(ValueError, "supported CUDA"):
                check_fla_input(hidden)
            capability.assert_called_with(0)
            hidden.dtype = object()
            with self.assertRaisesRegex(ValueError, "FP16/BF16"):
                check_fla_input(hidden)
            self.assertEqual(capability.call_count, 2)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class GatedDeltaNumericsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def setUp(self):
        import torch

        self.torch = torch
        self.config = GPTConfig(vocab_size=19, hidden_size=32, num_heads=2, num_layers=1)

    def test_reference_float64_recurrence_and_module_gradcheck(self):
        torch = self.torch
        torch.manual_seed(32)
        vectors = [torch.randn(1, 3, 1, 2, dtype=torch.float64, requires_grad=True) for _ in range(3)]
        g = (-torch.rand(1, 3, 1, dtype=torch.float64)).requires_grad_()
        beta = torch.rand(1, 3, 1, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda q, k, v, g, b: gated_delta._recurrent(q, k, v, g, b, 0.7), (*vectors, g, beta)))
        config = GPTConfig(vocab_size=7, hidden_size=4, num_heads=1, num_layers=1)
        module = gated_delta.gated_delta_attention(config, head_dim=2, value_head_dim=3).double()
        hidden = torch.randn(1, 3, 4, dtype=torch.float64, requires_grad=True)
        self.assertEqual(module(hidden).dtype, torch.float64)
        self.assertTrue(torch.autograd.gradcheck(module, (hidden,)))

    def test_same_initialization_parameters_rng_and_no_persistent_buffers(self):
        torch = self.torch
        for bias in (False, True):
            config = replace(self.config, bias=bias)
            torch.manual_seed(29)
            native = gated_delta.gated_delta_attention(config, value_head_dim=32)
            expected_rng = torch.get_rng_state().clone()
            with _fla_substitute(torch, []):
                torch.manual_seed(29)
                fused = gated_delta.fla_gated_delta_attention(config, value_head_dim=32)
            self.assertEqual(tuple(native.state_dict()), tuple(fused.state_dict()))
            for key, value in native.state_dict().items():
                torch.testing.assert_close(fused.state_dict()[key], value, rtol=0, atol=0)
            torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
            self.assertEqual(list(fused.named_buffers()), [])

    def test_kernel_layout_gates_normalization_scale_and_causality(self):
        torch = self.torch
        torch.manual_seed(9)
        calls = []
        with _fla_substitute(torch, calls):
            actual = gated_delta.fla_gated_delta_attention(self.config, value_head_dim=32,
                                                          qk_norm_eps=0.02, scale=0.7)
            expected = gated_delta.gated_delta_attention(self.config, value_head_dim=32,
                                                         qk_norm_eps=0.02, scale=0.7)
            expected.load_state_dict(actual.state_dict())
            source = torch.randn(2, 32, 5).transpose(1, 2)
            left, right = source.detach().requires_grad_(), source.detach().requires_grad_()
            native, fused = expected(left), actual(right)
            torch.testing.assert_close(fused, native, rtol=3e-5, atol=2e-6)
            cotangent = torch.randn_like(native)
            native.backward(cotangent)
            fused.backward(cotangent)
            torch.testing.assert_close(right.grad, left.grad, rtol=3e-4, atol=1e-5)
            for (name, parameter), (_, reference) in zip(actual.named_parameters(), expected.named_parameters()):
                with self.subTest(parameter=name):
                    self.assertIsNotNone(parameter.grad)
                    torch.testing.assert_close(parameter.grad, reference.grad, rtol=3e-4, atol=1e-5)
            call = calls[0]
            self.assertEqual(call["q"].shape, (2, 5, 2, 16))
            self.assertEqual(call["v"].shape, (2, 5, 2, 32))
            self.assertEqual(call["scale"], 0.7)
            self.assertIsNone(call["initial_state"])
            self.assertFalse(call["output_final_state"])
            self.assertFalse(call["normalize"])
            raw = torch.nn.functional.silu(actual.q_proj(source)).reshape(2, 5, 2, 16)
            torch.testing.assert_close(call["q"], raw / (raw.square().sum(-1, keepdim=True) + 0.02).sqrt())
            torch.testing.assert_close(call["g"], -actual.A_log.exp() * torch.nn.functional.softplus(
                actual.a_proj(source) + actual.dt_bias))
            torch.testing.assert_close(call["beta"], actual.b_proj(source).sigmoid())
            changed = source.clone()
            changed[:, 3:] += 3
            torch.testing.assert_close(actual(changed)[:, :3], fused[:, :3])
            torch.testing.assert_close(actual(source[:, :3]), fused[:, :3])

    def _functional_parity(self, *, policy, device="cpu", dtype=None):
        from tierweave.training.adapters import FunctionalBlock

        torch = self.torch
        dtype = torch.float32 if dtype is None else dtype
        native = gated_delta.gated_delta_attention(self.config).to(device=device, dtype=dtype)
        selected = gated_delta.fla_gated_delta_attention(self.config).to(device=device, dtype=dtype)
        selected.load_state_dict(native.state_dict())
        names = {name: name for name, _ in selected.named_parameters()}
        block = FunctionalBlock(selected, names, activation_policy=policy)
        selected.to("meta")
        tolerance = {"rtol": 4e-4, "atol": 2e-5} if dtype == torch.float32 else {"rtol": 0.06, "atol": 0.03}
        for version in range(2):
            with torch.no_grad():
                for parameter in native.parameters():
                    parameter.add_(0.03)
            native.zero_grad(set_to_none=True)
            weights = {name: value.detach().clone() for name, value in native.named_parameters()}
            lease = SimpleNamespace(tensors=weights, version=version, released=False)
            gradients = {}
            sink = SimpleNamespace(parameter_version=lambda key: version,
                                   accumulate=lambda key, value: gradients.update({key: value.clone()}))
            hidden = torch.randn(2, 5, self.config.hidden_size, device=device, dtype=dtype)
            original = hidden.clone()
            reference_input = hidden.detach().requires_grad_()
            expected = native(reference_input)
            cotangent = torch.randn_like(expected)
            expected.backward(cotangent)
            record = block.forward(hidden, lease, version)
            actual_input_gradient = block.backward(record, cotangent, lease, sink)
            torch.testing.assert_close(record.output, expected, **tolerance)
            torch.testing.assert_close(actual_input_gradient, reference_input.grad, **tolerance)
            torch.testing.assert_close(hidden, original, rtol=0, atol=0)
            for name, parameter in native.named_parameters():
                with self.subTest(policy=policy, version=version, parameter=name):
                    torch.testing.assert_close(gradients[name], parameter.grad, **tolerance)
            record.release()

    def test_functional_retain_recompute_and_new_weight_versions(self):
        with _fla_substitute(self.torch, []):
            for policy in ("retain", "recompute"):
                with self.subTest(policy=policy):
                    self._functional_parity(policy=policy)

    def test_invalid_inputs_and_autocast_do_not_reach_the_kernel(self):
        torch = self.torch
        calls = []
        class NonLocalTensor(torch.Tensor):
            pass

        with _fla_substitute(torch, calls):
            module = gated_delta.fla_gated_delta_attention(self.config)
            hidden = torch.randn(2, 4, 32)
            for value in (hidden[:0], hidden[:, :0], hidden[..., :-1], hidden.to_sparse()):
                with self.subTest(shape=value.shape), self.assertRaises(ValueError):
                    module(value)
            with self.assertRaisesRegex(TypeError, "plain local"):
                module(hidden.as_subclass(NonLocalTensor))
            with self.assertRaisesRegex(ValueError, "matching dtype"):
                module(hidden.double())
            with torch.autocast("cpu", dtype=torch.bfloat16), self.assertRaisesRegex(ValueError, "without autocast"):
                module(hidden)
            self.assertEqual(calls, [])

    def test_real_kernel_guard_and_return_contract(self):
        torch = self.torch
        with self.assertRaisesRegex(ValueError, "NVIDIA CUDA"):
            check_fla_input(torch.ones(1, 1, 32))
        for bad in (lambda q, v: v, lambda q, v: (v, v), lambda q, v: (v[..., :1], None),
                    lambda q, v: (v.double(), None), lambda q, v: (v.to("meta"), None)):
            with _fla_substitute(torch, [], bad_output=bad):
                module = gated_delta.fla_gated_delta_attention(self.config)
                with self.assertRaisesRegex(RuntimeError, "FLA"):
                    module(torch.randn(1, 2, 32))

    def test_real_fla_cuda_forward_backward_when_available(self):
        torch = self.torch
        if not torch.cuda.is_available() or importlib.util.find_spec("fla") is None:
            self.skipTest("Real FLA requires a compatible flash-linear-attention CUDA installation")
        if torch.version.hip is not None or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("The FLA adapter requires a supported NVIDIA GPU")
        for dtype in (torch.float16, torch.bfloat16):
            for policy in ("retain", "recompute"):
                with self.subTest(dtype=dtype, policy=policy):
                    self._functional_parity(policy=policy, device="cuda", dtype=dtype)


if __name__ == "__main__":
    unittest.main()
