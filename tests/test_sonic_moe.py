"""SonicMoE public API wiring; CPU substitutes do not validate CUDA kernels."""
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
from tierweave.modeling.gpt.components.ffn.moe import build_sonicmoe


class SonicMoEMetadataTests(unittest.TestCase):
    def test_registration_and_argument_checks_do_not_import_optional_dependencies(self):
        source = """
            import sys
            class ForbiddenImports:
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in ('torch', 'sonicmoe', 'quack', 'cutlass', 'triton'):
                        raise AssertionError(fullname)
            sys.meta_path.insert(0, ForbiddenImports())
            from tierweave.modeling.gpt import GPTConfig, get_component_info
            from tierweave.modeling.gpt.components.ffn.moe import build_sonicmoe
            info = get_component_info('mlp', 'sonicmoe')
            assert info.modes == ('training', 'prefill', 'decode')
            assert info.parameter_schema == 'moe.router_global_swiglu_experts.v1'
            assert info.dtypes == ('float16', 'bfloat16')
            for kwargs in ({'num_experts': 0}, {'num_experts': 32769}, {'top_k': 5}, {'top_k': True}):
                try:
                    build_sonicmoe(GPTConfig(vocab_size=19), **kwargs)
                except ValueError:
                    pass
                else:
                    raise AssertionError(kwargs)
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def _reference(config, num_experts=4, top_k=2):
    import torch
    from tierweave.modeling.gpt.components.ffn.dense import swiglu_mlp

    class ReferenceMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.router = torch.nn.Linear(config.hidden_size, num_experts, bias=False)
            self.experts = torch.nn.ModuleDict({str(index): swiglu_mlp(config)
                                               for index in range(num_experts)})

        def forward(self, hidden):
            flat = hidden.reshape(-1, config.hidden_size)
            selected, indices = self.router(flat).float().topk(top_k, dim=-1)
            gates = selected.softmax(-1)
            output = sum(expert(flat).float() * (gates * (indices == index)).sum(-1, keepdim=True)
                         for index, expert in enumerate(self.experts.values()))
            return output.to(hidden.dtype).reshape(hidden.shape)

    return ReferenceMoE()


@contextmanager
def _cpu_sonic_spy():
    """Implement the reviewed packed API in PyTorch, including concat layout."""
    import torch
    from torch.nn import functional as F

    calls, stream = [], {"id": 101}
    package, functional = ModuleType("sonicmoe"), ModuleType("sonicmoe.functional")

    def moe_TC_softmax_topk_layer(x, router_w, w1, b1, w2, b2, K, stream_id,
                                 activation_type="swiglu", is_inference_mode_enabled=False,
                                 is_softmax_over_topk=True, norm_topk_probs=False, concat_layout=False):
        intermediate, width, experts = w1.shape[0] // 2, x.shape[1], router_w.shape[0]
        assert w1.shape == (2 * intermediate, width, experts)
        assert w2.shape == (width, intermediate, experts)
        assert w1.stride() == (width, 1, 2 * intermediate * width)
        assert w2.stride() == (intermediate, 1, width * intermediate)
        assert x.is_contiguous() and router_w.is_contiguous()
        assert activation_type == "swiglu" and concat_layout
        assert is_softmax_over_topk and not norm_topk_probs
        assert (b1 is None) == (b2 is None)
        if b1 is not None:
            assert b1.shape == (experts, 2 * intermediate) and b1.is_contiguous()
            assert b2.shape == (experts, width) and b2.is_contiguous()
        calls.append({"stream": stream_id, "inference": is_inference_mode_enabled,
                      "w1": w1.detach().clone(), "w2": w2.detach().clone()})
        logits = F.linear(x, router_w)
        selected, indices = logits.float().topk(K, -1)
        scores = selected.softmax(-1)
        output = x.float() * 0
        for index in range(experts):
            projected = F.linear(x, w1[:, :, index], None if b1 is None else b1[index])
            gate, up = projected.chunk(2, -1)
            expert_output = F.linear(F.silu(gate) * up, w2[:, :, index],
                                     None if b2 is None else b2[index])
            output = output + expert_output.float() * (scores * (indices == index)).sum(-1, keepdim=True)
        return output.to(x.dtype), logits, torch.bincount(indices.flatten(), minlength=experts)

    functional.moe_TC_softmax_topk_layer = moe_TC_softmax_topk_layer
    with mock.patch.dict(sys.modules, {"sonicmoe": package, "sonicmoe.functional": functional}), \
            mock.patch.object(torch.Tensor, "is_cuda", property(lambda self: True)), \
            mock.patch("torch.cuda.get_device_capability", return_value=(9, 0)), \
            mock.patch("torch.cuda.current_device", return_value=None), \
            mock.patch("torch.cuda.current_stream", side_effect=lambda device: SimpleNamespace(cuda_stream=stream["id"])):
        yield calls, stream


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class SonicMoEAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def setUp(self):
        import torch

        self.torch = torch
        self.config = GPTConfig(vocab_size=19, hidden_size=16, num_heads=2, intermediate_size=32)
        torch.manual_seed(27)

    def assert_gradients_close(self, actual, expected, **tolerance):
        self.assertEqual(tuple(dict(actual.named_parameters())), tuple(dict(expected.named_parameters())))
        for (name, value), (_, reference) in zip(actual.named_parameters(), expected.named_parameters()):
            with self.subTest(parameter=name):
                self.assertIsNotNone(value.grad)
                self.assertIsNotNone(reference.grad)
                self.torch.testing.assert_close(value.grad, reference.grad, **tolerance)

    def test_missing_dependency_and_transitive_failure_are_explicit(self):
        import builtins

        original = builtins.__import__
        for missing in ("sonicmoe", "quack"):
            failure = ModuleNotFoundError(f"No module named {missing}", name=missing)

            def fail(name, *args, **kwargs):
                if name == "sonicmoe.functional":
                    raise failure
                return original(name, *args, **kwargs)

            with self.subTest(missing=missing), mock.patch("builtins.__import__", side_effect=fail):
                if missing == "sonicmoe":
                    with self.assertRaisesRegex(ImportError, "optional dependency sonic-moe") as raised:
                        build_sonicmoe(self.config)
                    self.assertIs(raised.exception.__cause__, failure)
                else:
                    with self.assertRaises(ModuleNotFoundError) as raised:
                        build_sonicmoe(self.config)
                    self.assertIs(raised.exception, failure)

    def test_forward_backward_packing_initialization_and_router_match_reference(self):
        torch = self.torch
        for bias, top_k, dtype in ((False, 2, torch.float16), (True, 2, torch.float16),
                                  (True, 1, torch.bfloat16)):
            with self.subTest(bias=bias, top_k=top_k, dtype=dtype), _cpu_sonic_spy() as (calls, _):
                config = replace(self.config, bias=bias)
                torch.manual_seed(31)
                actual = build_sonicmoe(config, top_k=top_k).to(dtype)
                torch.manual_seed(31)
                expected = _reference(config, top_k=top_k).to(dtype)
                for name, value in actual.state_dict().items():
                    torch.testing.assert_close(value, expected.state_dict()[name], rtol=0, atol=0)
                self.assertFalse(list(actual.named_buffers()))
                self.assertTrue(all(value.ndim == 2 for name, value in actual.named_parameters()
                                    if name.endswith("weight")))
                with torch.no_grad():
                    actual.router.weight.zero_()
                    actual.router.weight[:, 0] = torch.tensor([3, 2, -3, -4], dtype=dtype)
                expected.load_state_dict(actual.state_dict())
                x = torch.randn(2, 3, 16, dtype=dtype).transpose(0, 1)
                x[..., 0].abs_().add_(1)
                x.requires_grad_()
                reference_x = x.detach().clone().requires_grad_()
                output, reference_output = actual(x), expected(reference_x)
                tolerance = {"rtol": 3e-2, "atol": 2e-3}
                torch.testing.assert_close(output, reference_output, **tolerance)
                dy = torch.randn_like(output)
                output.backward(dy)
                reference_output.backward(dy)
                torch.testing.assert_close(x.grad, reference_x.grad, **tolerance)
                self.assert_gradients_close(actual, expected, **tolerance)
                self.assertEqual(len(calls), 1)
                torch.testing.assert_close(calls[0]["w1"][:32, :, 2], actual.experts["2"].gate.weight)
                torch.testing.assert_close(calls[0]["w1"][32:, :, 2], actual.experts["2"].up.weight)
                self.assertEqual(actual.experts["3"].down.weight.grad.count_nonzero().item(), 0)
                if top_k == 1:
                    self.assertEqual(actual.router.weight.grad.count_nonzero().item(), 0)

    def test_empty_tokens_keep_zero_gradients_without_kernel_calls(self):
        torch = self.torch
        with _cpu_sonic_spy() as (calls, _):
            module = build_sonicmoe(self.config).half()
            for shape in ((0, 16), (2, 0, 16)):
                module.zero_grad(set_to_none=True)
                x = torch.empty(shape, dtype=torch.float16, requires_grad=True)
                output = module(x)
                output.sum().backward()
                self.assertEqual(output.shape, shape)
                self.assertEqual(x.grad.shape, shape)
                for value in module.parameters():
                    self.assertIsNotNone(value.grad)
                    self.assertEqual(value.grad.count_nonzero().item(), 0)
            self.assertEqual(calls, [])

    def test_current_stream_and_grad_mode_are_resolved_for_each_call(self):
        torch = self.torch
        with _cpu_sonic_spy() as (calls, stream):
            module = build_sonicmoe(self.config).half().eval()
            x = torch.randn(2, 16, dtype=torch.float16, requires_grad=True)
            module(x).sum().backward()
            self.assertIsNotNone(x.grad)
            stream["id"] = 202
            with torch.no_grad():
                self.assertFalse(module(x).requires_grad)
            self.assertEqual([(call["stream"], call["inference"]) for call in calls],
                             [(101, False), (202, True)])

    def test_functional_retain_recompute_and_fresh_parameter_versions(self):
        from tierweave.training.adapters import FunctionalBlock

        torch = self.torch
        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy), _cpu_sonic_spy() as (calls, _):
                module = build_sonicmoe(self.config).half()
                names = {name: name for name, _ in module.named_parameters()}
                block = FunctionalBlock(module, names, activation_policy=policy)
                module.to("meta")
                previous = None
                for version in (0, 1):
                    expected = _reference(self.config).half()
                    x = torch.randn(5, 16, dtype=torch.float16, requires_grad=True)
                    output = expected(x)
                    dy = torch.randn_like(output)
                    output.backward(dy)
                    weights = {name: value.detach().clone() for name, value in expected.named_parameters()}
                    lease = SimpleNamespace(version=version, tensors=weights, released=False)
                    record = block.forward(x.detach(), lease, version)

                    class Sink:
                        def __init__(self):
                            self.gradients = {}

                        def parameter_version(self, key):
                            return version

                        def accumulate(self, key, gradient):
                            self.gradients[key] = gradient.clone()

                    sink = Sink()
                    dx = block.backward(record, dy, lease, sink)
                    torch.testing.assert_close(record.output, output, rtol=1e-2, atol=1e-3)
                    torch.testing.assert_close(dx, x.grad, rtol=1e-2, atol=1e-3)
                    for name, value in expected.named_parameters():
                        torch.testing.assert_close(sink.gradients[name], value.grad, rtol=1e-2, atol=1e-3)
                    if previous is not None:
                        self.assertFalse(torch.equal(previous, record.output))
                    previous = record.output.clone()
                    record.release()
                    self.assertTrue(all(value.is_meta for value in module.parameters()))
                flags = [call["inference"] for call in calls]
                self.assertEqual(flags, [True, False, True, False] if policy == "recompute" else [False, False])

    def test_validation_rejects_unsupported_inputs_before_backend(self):
        torch = self.torch

        class WrappedTensor(torch.Tensor):
            pass

        with self.assertRaisesRegex(ValueError, "divisible by 16"):
            build_sonicmoe(replace(self.config, hidden_size=8))
        with _cpu_sonic_spy() as (calls, _):
            module = build_sonicmoe(self.config).half()
            x = torch.ones(2, 16, dtype=torch.float16)
            for value in (None, torch.ones(16), torch.ones(2, 15), x.float(), x.to_sparse(),
                          x.as_subclass(WrappedTensor)):
                with self.subTest(value=type(value)), self.assertRaises((TypeError, ValueError)):
                    module(value)
            parameters = {name: value.detach().clone() for name, value in module.named_parameters()}
            for name in ("router.weight", "experts.3.down.weight", "experts.3.gate.bias"):
                for replacement in (parameters[name].float(), parameters[name].to("meta"),
                                    parameters[name].to_sparse(), parameters[name].as_subclass(WrappedTensor)):
                    with self.subTest(parameter=name), self.assertRaises((TypeError, ValueError)):
                        torch.func.functional_call(module, {**parameters, name: replacement}, (x,), strict=True)
            for target, value, message in (("torch.cuda.get_device_capability", (8, 0), "SM90/SM100"),
                                           ("torch.cuda.current_device", 1, "current CUDA device"),
                                           ("torch.is_autocast_enabled", True, "without CUDA autocast"),
                                           ("torch.compiler.is_compiling", True, "torch.compile")):
                with mock.patch(target, return_value=value), self.assertRaisesRegex(ValueError, message):
                    module(x)
            self.assertEqual(calls, [])
        with self.assertRaisesRegex(ValueError, "NVIDIA CUDA"):
            module(x)

    def test_real_cuda_public_api_matches_reference(self):
        torch = self.torch
        if not torch.cuda.is_available() or importlib.util.find_spec("sonicmoe") is None:
            self.skipTest("Real SonicMoE requires an installed CUDA backend")
        if torch.cuda.get_device_capability() not in ((9, 0), (10, 0)):
            self.skipTest("Real SonicMoE adapter targets SM90/SM100")
        config = replace(self.config, hidden_size=128, intermediate_size=256)
        for bias in (False, True):
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(bias=bias, dtype=dtype):
                    current = replace(config, bias=bias)
                    actual = build_sonicmoe(current, num_experts=8).cuda().to(dtype)
                    expected = _reference(current, num_experts=8).cuda().to(dtype)
                    expected.load_state_dict(actual.state_dict())
                    x = torch.randn(2, 19, 128, device="cuda", dtype=dtype, requires_grad=True)
                    reference_x = x.detach().clone().requires_grad_()
                    output, reference_output = actual(x), expected(reference_x)
                    torch.testing.assert_close(output, reference_output, rtol=4e-2, atol=5e-3)
                    dy = torch.randn_like(output)
                    output.backward(dy)
                    reference_output.backward(dy)
                    torch.testing.assert_close(x.grad, reference_x.grad, rtol=5e-2, atol=1e-2)
                    self.assert_gradients_close(actual, expected, rtol=6e-2, atol=3e-2)


if __name__ == "__main__":
    unittest.main()
