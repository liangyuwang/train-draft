"""Optional dense kernels: lazy selection and functional training compatibility.

CPU substitutes test the integration contract, not the third-party GPU kernels.
Real Liger forward/backward is exercised only when CUDA and the package exist.
"""
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import importlib.util
from pathlib import Path
import subprocess
import sys
import textwrap
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.modeling.gpt import GPTComponents, GPTConfig
from tierweave.modeling.gpt.components import resolve_components
from tierweave.modeling.gpt.components.registry import get_component_info
from tierweave.modeling.gpt.components.mlp import liger_swiglu_mlp, swiglu_mlp
from tierweave.modeling.gpt.components.norm import (
    layer_norm, liger_layer_norm, liger_rms_norm, rms_norm, torch_rms_norm,
)


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def liger_substitutes(torch, *, allow_cpu=True):
    """Mirror the invoked APIs with PyTorch arithmetic and record the contract."""
    from tierweave.modeling.gpt.components.utils import _validate_liger_tensors

    calls = {"rms_init": [], "rms": [], "layer": [], "swiglu": []}

    def validate_cpu_substitute(component, *args, **kwargs):
        try:
            _validate_liger_tensors(component, *args, **kwargs)
        except ValueError as error:
            # Keep every input check; only permit CPU for the substitute kernels.
            if str(error) != f"{component} requires CUDA tensors, got cpu":
                raise

    class RMSNorm(torch.nn.Module):
        def __init__(self, hidden_size, **options):
            super().__init__()
            calls["rms_init"].append(dict(options))
            self.weight = torch.nn.Parameter(torch.ones(hidden_size))
            self.options = options

        def forward(self, hidden):
            calls["rms"].append(hidden)
            value = hidden.float()
            value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.options["eps"])
            return value.to(hidden.dtype) * self.weight

    class LayerNormFunction:
        @staticmethod
        def apply(hidden, weight, bias, eps):
            calls["layer"].append((bias.requires_grad, eps))
            return torch.nn.functional.layer_norm(hidden, (weight.numel(),), weight, bias, eps)

    class SiLUMulFunction:
        @staticmethod
        def apply(gate, up):
            calls["swiglu"].append((gate.shape, up.shape))
            return torch.nn.functional.silu(gate) * up

    modules = {}
    for name in ("liger_kernel", "liger_kernel.ops", "liger_kernel.transformers"):
        module = ModuleType(name)
        module.__path__ = []
        modules[name] = module
    for name, symbol, value in (
        ("liger_kernel.transformers.rms_norm", "LigerRMSNorm", RMSNorm),
        ("liger_kernel.ops.layer_norm", "LigerLayerNormFunction", LayerNormFunction),
        ("liger_kernel.ops.swiglu", "LigerSiLUMulFunction", SiLUMulFunction),
    ):
        module = ModuleType(name)
        setattr(module, symbol, value)
        modules[name] = module
    with ExitStack() as stack:
        stack.enter_context(patch.dict(sys.modules, modules))
        if allow_cpu:
            for component in ("norm", "mlp"):
                stack.enter_context(patch(f"tierweave.modeling.gpt.components.{component}._validate_liger_tensors",
                                          side_effect=validate_cpu_substitute))
        yield calls


class DenseBackendMetadataTests(unittest.TestCase):
    def test_selection_is_lazy_without_torch_or_optional_libraries(self):
        source = """
            import sys
            class ForbiddenImports:
                def find_spec(self, fullname, path=None, target=None):
                    for prefix in ('torch', 'liger_kernel', 'triton', 'apex',
                                   'tierweave.training', 'tierweave.runtime'):
                        if fullname == prefix or fullname.startswith(prefix + '.'):
                            raise AssertionError('Metadata imported ' + fullname)
            sys.meta_path.insert(0, ForbiddenImports())
            from tierweave.modeling.gpt import GPTComponents
            from tierweave.modeling.gpt.components import resolve_components
            for name in ('layer_norm', 'rms_norm', 'torch_rms_norm',
                         'liger_rms_norm', 'liger_layer_norm'):
                assert callable(resolve_components(GPTComponents(norm=name))['norm'])
            assert callable(resolve_components(GPTComponents(mlp='liger_swiglu'))['mlp'])
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_registered_names_resolve_to_the_explicit_factories(self):
        for name, factory in (("torch_rms_norm", torch_rms_norm),
                              ("liger_rms_norm", liger_rms_norm),
                              ("liger_layer_norm", liger_layer_norm)):
            self.assertIs(resolve_components(GPTComponents(norm=name))["norm"], factory)
        self.assertIs(resolve_components(GPTComponents(mlp="liger_swiglu"))["mlp"], liger_swiglu_mlp)

    def test_declared_modes_and_parameter_schemas_preserve_component_boundaries(self):
        for kind, baseline, alternatives in (
            ("norm", "rms_norm", ("torch_rms_norm", "liger_rms_norm")),
            ("norm", "layer_norm", ("liger_layer_norm",)),
            ("mlp", "swiglu", ("liger_swiglu",)),
        ):
            expected = get_component_info(kind, baseline)
            for name in alternatives:
                with self.subTest(name=name):
                    info = get_component_info(kind, name)
                    self.assertEqual(info.modes, ("training", "prefill", "decode"))
                    self.assertEqual(info.parameter_schema, expected.parameter_schema)
                    self.assertTrue(info.constraints)
                    if name.startswith("liger_"):
                        self.assertEqual(info.backend, "liger")
                        self.assertIn("liger-kernel", info.dependencies)
                        self.assertEqual(info.devices, ("cuda",))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class DenseBackendNumericsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        previous_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

    def setUp(self):
        import torch

        self.torch = torch
        self.config = GPTConfig(vocab_size=19, hidden_size=8, num_heads=2,
                                intermediate_size=16, norm_eps=0.0003)

    def assert_functional_parity(self, reference_factory, selected_factory, *, policy,
                                config=None, device="cpu", dtype=None):
        from tierweave.training.adapters import FunctionalBlock

        torch = self.torch
        config = self.config if config is None else config
        dtype = torch.float32 if dtype is None else dtype
        torch.manual_seed(310)
        reference = reference_factory(config).to(device=device, dtype=dtype)
        torch.manual_seed(310)
        selected = selected_factory(config).to(device=device, dtype=dtype)
        self.assertEqual(list(reference.state_dict()), list(selected.state_dict()))
        for key, value in reference.state_dict().items():
            torch.testing.assert_close(value, selected.state_dict()[key], rtol=0, atol=0)
        self.assertEqual(list(selected.named_buffers()), [])

        # Inject weights different from the template to catch hidden parameter captures.
        with torch.no_grad():
            for parameter in reference.parameters():
                parameter.add_(0.07)
        weights = {name: value.detach().clone() for name, value in reference.named_parameters()}
        names = {name: name for name in weights}
        block = FunctionalBlock(selected, names, activation_policy=policy)
        selected.to("meta")
        lease = SimpleNamespace(tensors=weights, version=0, released=False)
        actual_gradients = {}
        sink = SimpleNamespace(parameter_version=lambda key: 0,
                               accumulate=lambda key, value: actual_gradients.update({key: value.clone()}))
        hidden = torch.randn(2, 3, config.hidden_size, device=device, dtype=dtype)
        unchanged = hidden.clone()
        expected_input = hidden.detach().clone().requires_grad_()
        expected = reference(expected_input)
        cotangent = torch.randn_like(expected)
        saved_cotangent = cotangent.clone()
        (expected * cotangent).sum().backward()
        record = block.forward(hidden, lease, 0)
        input_gradient = block.backward(record, cotangent, lease, sink)
        tolerance = {"rtol": 3e-4, "atol": 3e-5} if dtype == torch.float32 else {"rtol": 0.03, "atol": 0.03}
        torch.testing.assert_close(record.output, expected, **tolerance)
        torch.testing.assert_close(input_gradient, expected_input.grad, **tolerance)
        torch.testing.assert_close(hidden, unchanged, rtol=0, atol=0)
        torch.testing.assert_close(cotangent, saved_cotangent, rtol=0, atol=0)
        for name, parameter in reference.named_parameters():
            torch.testing.assert_close(actual_gradients[name], parameter.grad, **tolerance)
        self.assertTrue(record.consumed)
        self.assertTrue(all(parameter.grad is None for parameter in selected.parameters()))
        record.release()

    def test_native_rmsnorm_functional_retain_and_recompute(self):
        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy):
                self.assert_functional_parity(rms_norm, torch_rms_norm, policy=policy)

    def test_liger_substitutes_preserve_parameters_and_functional_gradients(self):
        with liger_substitutes(self.torch) as calls:
            for bias in (False, True):
                for policy in ("retain", "recompute"):
                    for reference, selected in ((rms_norm, liger_rms_norm),
                                                (layer_norm, liger_layer_norm),
                                                (swiglu_mlp, liger_swiglu_mlp)):
                        with self.subTest(factory=selected.__name__, bias=bias, policy=policy):
                            self.assert_functional_parity(reference, selected, policy=policy,
                                                         config=replace(self.config, bias=bias))
            self.assertTrue(calls["swiglu"])
            self.assertTrue(calls["rms"])
            self.assertEqual({entry[0] for entry in calls["layer"]}, {False, True})
            self.assertEqual({entry[1] for entry in calls["layer"]}, {self.config.norm_eps})
            for options in calls["rms_init"]:
                self.assertEqual(options, {"eps": self.config.norm_eps, "offset": 0.0,
                                           "casting_mode": "llama", "init_fn": "ones",
                                           "in_place": False})

    def test_liger_layernorm_preserves_bias_configuration_and_rng(self):
        torch = self.torch
        with liger_substitutes(torch):
            for bias in (False, True):
                config = replace(self.config, bias=bias)
                torch.manual_seed(67)
                before = torch.get_rng_state()
                module = liger_layer_norm(config)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                self.assertEqual(set(dict(module.named_parameters())), {"weight", "bias"} if bias else {"weight"})
                if bias:
                    torch.testing.assert_close(module.bias, torch.zeros_like(module.bias), rtol=0, atol=0)
                else:
                    self.assertIsNone(module.bias)

    def test_liger_rmsnorm_rejects_mixed_dtype_instead_of_changing_output_promotion(self):
        with liger_substitutes(self.torch):
            module = liger_rms_norm(self.config)
            hidden = self.torch.ones(2, 3, self.config.hidden_size, dtype=self.torch.bfloat16)
            with self.assertRaisesRegex(ValueError, "matching input and weight dtypes"):
                module(hidden)

    def test_liger_rejects_tensor_subclasses_before_kernel_dispatch(self):
        torch = self.torch

        class NonLocalTensor(torch.Tensor):
            pass

        hidden = torch.ones(2, 3, self.config.hidden_size).as_subclass(NonLocalTensor)
        with liger_substitutes(torch) as calls:
            for factory in (liger_rms_norm, liger_layer_norm, liger_swiglu_mlp):
                with self.subTest(factory=factory.__name__), self.assertRaisesRegex(TypeError, "plain local"):
                    factory(self.config)(hidden)
            self.assertEqual(calls["rms"], [])
            self.assertEqual(calls["layer"], [])
            self.assertEqual(calls["swiglu"], [])

    def test_liger_rejects_parameter_subclasses_before_any_kernel_or_linear(self):
        torch = self.torch

        class NonLocalTensor(torch.Tensor):
            pass

        hidden = torch.ones(2, 3, self.config.hidden_size)
        with liger_substitutes(torch) as calls:
            for factory in (liger_rms_norm, liger_layer_norm, liger_swiglu_mlp):
                module = factory(self.config)
                owner = module.gate if factory is liger_swiglu_mlp else module
                owner.weight = torch.nn.Parameter(owner.weight.detach().as_subclass(NonLocalTensor))
                with self.subTest(factory=factory.__name__), self.assertRaisesRegex(TypeError, "plain local"):
                    module(hidden)
            self.assertEqual(calls["rms"], [])
            self.assertEqual(calls["layer"], [])
            self.assertEqual(calls["swiglu"], [])

    def test_liger_reports_unsupported_device_dtype_and_parameter_device(self):
        torch = self.torch
        with liger_substitutes(torch, allow_cpu=False):
            for factory in (liger_rms_norm, liger_layer_norm, liger_swiglu_mlp):
                with self.subTest(factory=factory.__name__):
                    module = factory(self.config)
                    hidden = torch.ones(2, 3, self.config.hidden_size)
                    with self.assertRaisesRegex(ValueError, "requires CUDA tensors"):
                        module(hidden)
                    with self.assertRaisesRegex(ValueError, "supports float16, bfloat16 and float32"):
                        module(hidden.double())
                    module.to("meta")
                    with self.assertRaisesRegex(ValueError, "same device"):
                        module(hidden)

    def test_liger_norm_rejects_wrong_feature_width_and_parameter_shapes(self):
        torch = self.torch
        width = self.config.hidden_size
        with liger_substitutes(torch) as calls:
            for factory in (liger_rms_norm, liger_layer_norm):
                for hidden in (torch.ones(2, 3, width - 1), torch.ones(())):
                    with self.subTest(factory=factory.__name__, input_shape=hidden.shape):
                        with self.assertRaisesRegex(ValueError, "input feature width"):
                            factory(self.config)(hidden)
                for shape in ((width - 1,), (width, 1), ()):
                    module = factory(self.config)
                    module.weight = torch.nn.Parameter(torch.ones(shape))
                    with self.subTest(factory=factory.__name__, weight_shape=shape):
                        with self.assertRaisesRegex(ValueError, "one-dimensional norm parameters"):
                            module(torch.ones(2, 3, width))
            module = liger_layer_norm(self.config)
            module.bias = torch.nn.Parameter(torch.ones(width - 1))
            with self.assertRaisesRegex(ValueError, "one-dimensional norm parameters"):
                module(torch.ones(2, 3, width))
            self.assertEqual(calls["rms"], [])
            self.assertEqual(calls["layer"], [])

    def test_liger_rejects_empty_input_and_non_strided_input_or_parameters(self):
        torch = self.torch
        hidden = torch.ones(2, 3, self.config.hidden_size)
        with liger_substitutes(torch) as calls:
            for factory in (liger_rms_norm, liger_layer_norm, liger_swiglu_mlp):
                with self.subTest(factory=factory.__name__):
                    module = factory(self.config)
                    with self.assertRaisesRegex(ValueError, "nonempty input"):
                        module(hidden[:0])
                    with self.assertRaisesRegex(ValueError, "strided inputs and parameters"):
                        module(hidden.to_sparse())
                    owner = module.gate if factory is liger_swiglu_mlp else module
                    owner.weight = torch.nn.Parameter(owner.weight.detach().to_sparse())
                    with self.assertRaisesRegex(ValueError, "strided inputs and parameters"):
                        module(hidden)
            self.assertEqual(calls["rms"], [])
            self.assertEqual(calls["layer"], [])
            self.assertEqual(calls["swiglu"], [])

    def test_optional_dependency_failures_name_the_selected_backend_and_keep_cause(self):
        with patch.dict(sys.modules, {"liger_kernel": None}):
            for factory, selection in ((liger_rms_norm, "norm/liger_rms_norm"),
                                       (liger_layer_norm, "norm/liger_layer_norm"),
                                       (liger_swiglu_mlp, "mlp/liger_swiglu")):
                with self.subTest(selection=selection), self.assertRaisesRegex(ImportError, selection) as error:
                    factory(self.config)
                self.assertIsInstance(error.exception.__cause__, ImportError)

    def test_real_liger_cuda_training_when_available(self):
        torch = self.torch
        if not torch.cuda.is_available() or importlib.util.find_spec("liger_kernel") is None:
            self.skipTest("Real Liger kernels require an installed liger-kernel and CUDA")
        config = replace(self.config, hidden_size=256, intermediate_size=512)
        for policy in ("retain", "recompute"):
            for dtype in (torch.float32, torch.bfloat16):
                if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                    continue
                for bias in (False, True):
                    for reference, selected in ((rms_norm, liger_rms_norm),
                                                (layer_norm, liger_layer_norm),
                                                (swiglu_mlp, liger_swiglu_mlp)):
                        with self.subTest(factory=selected.__name__, policy=policy, dtype=dtype, bias=bias):
                            self.assert_functional_parity(reference, selected, policy=policy,
                                                         config=replace(config, bias=bias),
                                                         device="cuda", dtype=dtype)


if __name__ == "__main__":
    unittest.main()
