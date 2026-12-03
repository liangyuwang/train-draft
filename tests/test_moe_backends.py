"""ScatterMoE adapter semantics; real kernels are tested only on CUDA hosts."""
from contextlib import contextmanager
from dataclasses import replace
import importlib.util
from pathlib import Path
import subprocess
import sys
import textwrap
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

from tierweave.modeling.gpt import GPTConfig
from tierweave.modeling.gpt.components.ffn import build_scattermoe


class MoEBackendMetadataTests(unittest.TestCase):
    def test_import_does_not_load_optional_backends(self):
        source = """
            import sys
            class ForbiddenImports:
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in ('torch', 'scattermoe', 'triton'):
                        raise AssertionError(fullname)
            sys.meta_path.insert(0, ForbiddenImports())
            from tierweave.modeling.gpt.components.ffn import build_scattermoe
            from tierweave.modeling.gpt import GPTConfig
            for kwargs in ({'num_experts': 0}, {'top_k': 5}, {'top_k': True}):
                try:
                    build_scattermoe(GPTConfig(vocab_size=19), **kwargs)
                except ValueError:
                    pass
                else:
                    raise AssertionError(kwargs)
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def _dense_moe(config, num_experts=4, top_k=2):
    import torch
    from tierweave.modeling.gpt.components.ffn import gelu_mlp

    class ReferenceMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.router = torch.nn.Linear(config.hidden_size, num_experts, bias=False)
            self.experts = torch.nn.ModuleDict({str(index): gelu_mlp(config)
                                               for index in range(num_experts)})

        def forward(self, hidden):
            flat = hidden.reshape(-1, config.hidden_size)
            selected, ids = self.router(flat).float().topk(top_k, dim=-1)
            gates = selected.softmax(dim=-1).to(flat.dtype)
            output = sum(expert(flat) * (gates * (ids == index)).sum(-1, keepdim=True)
                         for index, expert in enumerate(self.experts.values()))
            return output.reshape(hidden.shape)

    return ReferenceMoE()


@contextmanager
def _cpu_kernel_spy():
    """Replace only external kernels and the CUDA guard; use real autograd math."""
    import torch

    calls = []
    package = ModuleType("scattermoe")
    backend = ModuleType("scattermoe.parallel_experts")

    def flatten_sort_count(indices, num_experts):
        flat = indices.flatten()
        sorted_ids, order = flat.sort()
        calls.append(("routes", indices.detach().clone()))
        return sorted_ids, order, torch.bincount(flat, minlength=num_experts).cumsum(0)

    def parallel_linear(inputs, weights, k, sorted_ids, order, offsets,
                        expert_biases=None, gates=None, grouped_in=False, grouped_out=False):
        calls.append(("linear", k, grouped_in, grouped_out, gates is not None))
        grouped = inputs if grouped_in else inputs.index_select(0, order // k)
        outputs = torch.bmm(grouped.unsqueeze(1), weights[sorted_ids]).squeeze(1)
        if expert_biases is not None:
            outputs = outputs + expert_biases[sorted_ids]
        if not grouped_out:
            outputs = torch.zeros_like(outputs).index_copy(0, order, outputs)
        if gates is not None:
            outputs = (outputs.reshape(*gates.shape, -1) * gates.unsqueeze(-1)).sum(1)
        return outputs

    backend.flatten_sort_count = flatten_sort_count
    backend.parallel_linear = parallel_linear
    with mock.patch.dict(sys.modules, {"scattermoe": package, "scattermoe.parallel_experts": backend}):
        with mock.patch.object(torch.Tensor, "is_cuda", property(lambda self: True)):
            yield calls


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class ScatterMoEAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        previous_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

    def setUp(self):
        import torch

        self.torch = torch
        self.config = GPTConfig(vocab_size=19, hidden_size=8, num_heads=2, intermediate_size=12)
        torch.manual_seed(21)

    def assert_parameter_gradients_close(self, actual, reference, **tolerance):
        self.assertEqual(tuple(dict(actual.named_parameters())), tuple(dict(reference.named_parameters())))
        for (name, parameter), (_, expected) in zip(actual.named_parameters(), reference.named_parameters()):
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertIsNotNone(expected.grad)
                self.torch.testing.assert_close(parameter.grad, expected.grad, **tolerance)

    def test_missing_dependency_is_explicit_and_transitive_failure_is_preserved(self):
        with mock.patch.dict(sys.modules, {"scattermoe": None, "scattermoe.parallel_experts": None}):
            # A genuine missing package carries name='scattermoe'. Simulate it
            # at the import boundary without depending on the host installation.
            import builtins

            original_import = builtins.__import__

            def missing(name, *args, **kwargs):
                if name == "scattermoe.parallel_experts":
                    raise ModuleNotFoundError("No module named scattermoe", name="scattermoe")
                return original_import(name, *args, **kwargs)

            with mock.patch("builtins.__import__", side_effect=missing):
                with self.assertRaisesRegex(ImportError, "optional dependency scattermoe"):
                    build_scattermoe(self.config)

            failure = ModuleNotFoundError("No module named triton", name="triton")

            def broken(name, *args, **kwargs):
                if name == "scattermoe.parallel_experts":
                    raise failure
                return original_import(name, *args, **kwargs)

            with mock.patch("builtins.__import__", side_effect=broken):
                with self.assertRaises(ModuleNotFoundError) as raised:
                    build_scattermoe(self.config)
                self.assertIs(raised.exception, failure)

    def test_forward_backward_routing_and_parameter_schema_match_dense(self):
        torch = self.torch
        for bias, top_k in ((False, 2), (True, 2), (True, 1)):
            with self.subTest(bias=bias, top_k=top_k), _cpu_kernel_spy() as calls:
                config = replace(self.config, bias=bias)
                torch.manual_seed(101)
                actual = build_scattermoe(config, top_k=top_k)
                torch.manual_seed(101)
                reference = _dense_moe(config, top_k=top_k)
                self.assertEqual(set(actual.state_dict()), set(reference.state_dict()))
                for name, value in actual.state_dict().items():
                    torch.testing.assert_close(value, reference.state_dict()[name], rtol=0, atol=0)
                self.assertFalse(list(actual.named_buffers()))
                self.assertTrue(all(parameter.ndim == 2 for name, parameter in actual.named_parameters()
                                    if name.endswith("weight")))
                # Unbalanced routing leaves experts 2 and 3 entirely unused.
                with torch.no_grad():
                    actual.router.weight.zero_()
                    actual.router.weight[0, 0] = 3
                    actual.router.weight[1, 0] = 2
                    actual.router.weight[2:, 0] = -4
                reference.load_state_dict(actual.state_dict())
                x = torch.randn(2, 3, 8).transpose(0, 1).detach()
                x[..., 0].abs_().add_(1)
                x.requires_grad_()
                expected_x = x.detach().clone().requires_grad_()
                output = actual(x)
                expected = reference(expected_x)
                torch.testing.assert_close(output, expected)
                gradient = torch.randn_like(output)
                output.backward(gradient)
                expected.backward(gradient)
                torch.testing.assert_close(x.grad, expected_x.grad)
                self.assert_parameter_gradients_close(actual, reference)
                self.assertEqual(calls[1:], [("linear", top_k, False, True, False),
                                            ("linear", 1, True, False, True)])
                self.assertEqual(actual.experts["3"].up.weight.grad.count_nonzero().item(), 0)
                if top_k == 1:
                    self.assertEqual(actual.router.weight.grad.count_nonzero().item(), 0)

    def test_empty_tokens_have_zero_gradients_without_kernel_launches(self):
        torch = self.torch
        with _cpu_kernel_spy() as calls:
            module = build_scattermoe(self.config)
            for shape in ((0, 8), (2, 0, 8)):
                module.zero_grad(set_to_none=True)
                x = torch.empty(shape, requires_grad=True)
                output = module(x)
                self.assertEqual(output.shape, x.shape)
                output.sum().backward()
                self.assertEqual(x.grad.shape, x.shape)
                for parameter in module.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertEqual(parameter.grad.count_nonzero().item(), 0)
            self.assertEqual(calls, [])

    def test_functional_call_uses_each_fresh_parameter_binding(self):
        torch = self.torch
        with _cpu_kernel_spy():
            module = build_scattermoe(self.config).to("meta")
            x = torch.randn(3, 8)
            previous = None
            for _ in range(2):
                reference = _dense_moe(self.config)
                parameters = {name: value.detach().clone().requires_grad_()
                              for name, value in reference.named_parameters()}
                output = torch.func.functional_call(module, parameters, (x,), strict=True)
                expected = reference(x)
                torch.testing.assert_close(output, expected)
                output.square().sum().backward()
                expected.square().sum().backward()
                for name, parameter in reference.named_parameters():
                    torch.testing.assert_close(parameters[name].grad, parameter.grad)
                self.assertTrue(all(value.is_meta for value in module.parameters()))
                if previous is not None:
                    self.assertFalse(torch.equal(previous, output))
                previous = output.detach()

    def test_validation_rejects_unsupported_inputs(self):
        torch = self.torch
        with _cpu_kernel_spy():
            module = build_scattermoe(self.config)
            for value in (None, torch.ones(8), torch.ones(2, 7), torch.ones(2, 8, dtype=torch.float64)):
                with self.subTest(value=type(value)), self.assertRaises((ValueError, TypeError)):
                    module(value)
            with self.assertRaisesRegex(ValueError, "dtypes must match"):
                module(torch.ones(2, 8, dtype=torch.float16))
            with mock.patch("torch.is_autocast_enabled", return_value=True):
                with self.assertRaisesRegex(ValueError, "without CUDA autocast"):
                    module(torch.ones(2, 8))
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            module(torch.ones(2, 8))

    def test_local_tensor_contract_rejects_subclasses_and_mixed_expert_bindings_before_math(self):
        torch = self.torch

        class WrappedTensor(torch.Tensor):
            pass

        with _cpu_kernel_spy() as calls:
            module = build_scattermoe(self.config)
            x = torch.ones(2, 8)
            parameters = {name: value.detach().clone() for name, value in module.named_parameters()}
            # A non-local tensor subclass must never dispatch through router
            # arithmetic, even when its advertised shape/device/dtype match.
            with mock.patch.object(module.router, "forward", side_effect=AssertionError("router executed")):
                with self.assertRaisesRegex(TypeError, "plain local Tensor"):
                    module(x.as_subclass(WrappedTensor))
                with self.assertRaisesRegex(ValueError, "strided layout"):
                    module(x.to_sparse())
                for name in ("router.weight", "experts.3.down.weight"):
                    bad = dict(parameters)
                    bad[name] = bad[name].as_subclass(WrappedTensor)
                    with self.subTest(parameter=name), self.assertRaisesRegex(TypeError, "plain local Tensor"):
                        torch.func.functional_call(module, bad, (x,), strict=True)
                for name in ("experts.3.up.weight", "experts.3.down.bias"):
                    replacements = (
                        (parameters[name].to(torch.float16), "dtypes must match"),
                        (parameters[name].to("meta"), "devices must match"),
                        (parameters[name].to_sparse(), "strided layout"),
                    )
                    for replacement, error in replacements:
                        bad = dict(parameters)
                        bad[name] = replacement
                        with self.subTest(parameter=name, error=error), self.assertRaisesRegex(ValueError, error):
                            torch.func.functional_call(module, bad, (x,), strict=True)
            self.assertEqual(calls, [])

    def test_functional_retain_and_recompute_training_match_dense(self):
        from tierweave.training.adapters import FunctionalBlock

        torch = self.torch
        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy), _cpu_kernel_spy() as calls:
                reference = _dense_moe(self.config)
                module = build_scattermoe(self.config)
                module.load_state_dict(reference.state_dict())
                names = {name: name for name, _ in module.named_parameters()}
                block = FunctionalBlock(module, names, activation_policy=policy)
                module.to("meta")
                x = torch.randn(5, 8, requires_grad=True)
                expected = reference(x)
                dy = torch.randn_like(expected)
                expected.backward(dy)
                weights = {name: parameter.detach().clone() for name, parameter in reference.named_parameters()}
                lease = SimpleNamespace(version=0, tensors=weights, released=False)
                record = block.forward(x.detach(), lease, 0)
                torch.testing.assert_close(record.output, expected)

                class Sink:
                    def __init__(self):
                        self.gradients = {}

                    def parameter_version(self, key):
                        return 0

                    def accumulate(self, key, gradient):
                        self.gradients[key] = gradient.clone()

                sink = Sink()
                dx = block.backward(record, dy, lease, sink)
                torch.testing.assert_close(dx, x.grad)
                for name, parameter in reference.named_parameters():
                    torch.testing.assert_close(sink.gradients[name], parameter.grad)
                self.assertEqual(sum(call[0] == "routes" for call in calls),
                                 2 if policy == "recompute" else 1)
                self.assertTrue(record.consumed)
                record.release()

    def test_real_cuda_kernels_match_dense_forward_and_backward(self):
        torch = self.torch
        if not torch.cuda.is_available() or importlib.util.find_spec("scattermoe") is None:
            self.skipTest("CUDA and optional ScatterMoE are required for the real kernel test")
        config = replace(self.config, hidden_size=128, intermediate_size=256)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            for bias in (False, True):
                with self.subTest(dtype=dtype, bias=bias):
                    config = replace(config, bias=bias)
                    actual = build_scattermoe(config).cuda().to(dtype)
                    reference = _dense_moe(config).cuda().to(dtype)
                    reference.load_state_dict(actual.state_dict())
                    x = torch.randn(2, 19, 128, device="cuda", dtype=dtype, requires_grad=True)
                    expected_x = x.detach().clone().requires_grad_()
                    output, expected = actual(x), reference(expected_x)
                    torch.testing.assert_close(output, expected, rtol=3e-2, atol=3e-3)
                    dy = torch.randn_like(output)
                    output.backward(dy)
                    expected.backward(dy)
                    torch.testing.assert_close(x.grad, expected_x.grad, rtol=4e-2, atol=1e-2)
                    self.assert_parameter_gradients_close(actual, reference, rtol=5e-2, atol=3e-2)


if __name__ == "__main__":
    unittest.main()
