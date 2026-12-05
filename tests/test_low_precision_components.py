"""Low-precision component boundaries and scoped projection binding, without CUDA."""
import importlib.util
from functools import partial
from itertools import product
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace
import unittest

from tierweave.modeling.gpt import (
    GPTComponents, GPTConfig, build_gpt, build_transformer_block, get_component_info,
    list_components, use_components,
)
from tierweave.modeling.gpt.components.registry import resolve_components
from tierweave.modeling.gpt.components.utils import bind_component_kernels, _get_component_kernel


CHOICES = tuple(f"flashinfer_{precision}_{activation}"
                for precision in ("fp8", "nvfp4") for activation in ("gelu", "swiglu"))
COMPONENTS = (tuple(("mlp", name, name.rsplit("_", 1)[1]) for name in CHOICES)
              + tuple((kind, f"flashinfer_{precision}", baseline)
                      for kind, baseline in (("attention", "sdpa"), ("head", "linear"))
                      for precision in ("fp8", "nvfp4")))


class LowPrecisionMetadataTests(unittest.TestCase):
    def test_catalogue_is_lazy_and_describes_only_external_precision(self):
        source = """
            import sys
            class Guard:
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in ('torch', 'flashinfer', 'triton'):
                        raise AssertionError(fullname)
            sys.meta_path.insert(0, Guard())
            from tierweave.modeling.gpt import list_components
            entries = [entry for entry in list_components()
                       if entry.name.startswith('flashinfer_') and '_quantized' not in entry.name]
            assert len(entries) == 10
            assert not any(name.startswith(('tierweave.inference', 'tierweave.runtime')) for name in sys.modules)
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for kind, name, baseline in COMPONENTS:
            info = get_component_info(kind, name)
            self.assertEqual(info.modes, ("prefill", "decode"))
            self.assertEqual(info.dtypes, ("float16", "bfloat16"))
            self.assertNotIn(info, list_components(kind, mode="training"))
            self.assertEqual(info.parameter_schema,
                             get_component_info(kind, baseline).parameter_schema)
            for contract in info.contracts:
                dtype = contract.name
                self.assertEqual(dict(contract.forward.inputs), {"activation": dtype, "weight": dtype})
                self.assertEqual(dict(contract.forward.outputs), {"activation": dtype})
                self.assertEqual(dict(contract.forward.guarantees), {})
                self.assertIsNone(contract.backward)
                self.assertEqual(contract.communication, ())

    def test_bindings_are_scoped_nested_and_restored_on_failure(self):
        first, second = object(), object()
        outer, inner = lambda *args: "outer", lambda *args: "inner"
        with self.assertRaisesRegex(RuntimeError, "prepared adapter"):
            _get_component_kernel(first)
        with bind_component_kernels({id(first): outer}):
            self.assertIs(_get_component_kernel(first), outer)
            with self.assertRaisesRegex(ValueError, "failure"):
                with bind_component_kernels({id(second): inner}):
                    self.assertIs(_get_component_kernel(second), inner)
                    with self.assertRaisesRegex(RuntimeError, "prepared adapter"):
                        _get_component_kernel(first)
                    raise ValueError("failure")
            self.assertIs(_get_component_kernel(first), outer)
        with self.assertRaisesRegex(RuntimeError, "prepared adapter"):
            _get_component_kernel(first)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class LowPrecisionComponentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def setUp(self):
        self.config = GPTConfig(vocab_size=23, hidden_size=128, num_heads=4,
                                intermediate_size=256, max_seq_len=8, num_layers=1)

    def component(self, name):
        return resolve_components(GPTComponents(mlp=name))["mlp"](self.config)

    def bindings(self, module, calls=None):
        torch = self.torch

        def linear(hidden, weight, bias):
            if calls is not None:
                calls.append((hidden.dtype, weight.dtype, None if bias is None else bias.dtype))
            return torch.nn.functional.linear(hidden, weight, bias)

        return {id(child): linear for child in module.modules() if hasattr(child, "projection_backend")}

    def test_parameter_names_layout_and_external_math_match_baselines(self):
        torch = self.torch
        from tierweave.core.parameter_layout import validate_parameter_layout_contract

        for name in CHOICES:
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(component=name, dtype=dtype):
                    reference = self.component(name.rsplit("_", 1)[1]).to(dtype=dtype).eval()
                    module = self.component(name).to(dtype=dtype).eval()
                    module.load_state_dict(reference.state_dict())
                    self.assertEqual(validate_parameter_layout_contract(module),
                                     validate_parameter_layout_contract(reference))
                    hidden = torch.randn(2, 3, self.config.hidden_size, dtype=dtype)
                    calls = []
                    with torch.no_grad(), bind_component_kernels(self.bindings(module, calls)):
                        output = module(hidden)
                        torch.testing.assert_close(output, reference(hidden), rtol=0, atol=0)
                    self.assertEqual(output.dtype, dtype)
                    self.assertEqual(calls, [(dtype, dtype, dtype)] * (3 if name.endswith("swiglu") else 2))
                    self.assertFalse(tuple(module.buffers()))

    def test_projection_hooks_remain_active_and_can_change_inputs_and_outputs(self):
        torch = self.torch
        module = self.component("flashinfer_fp8_gelu").to(dtype=torch.bfloat16).eval()
        hidden = torch.randn(1, 2, self.config.hidden_size, dtype=torch.bfloat16)
        calls = []

        def before(owner, args):
            calls.append("before")
            return (args[0] * 2,)

        def after(owner, args, output):
            calls.append("after")
            return output + 1

        module.up.register_forward_pre_hook(before)
        module.up.register_forward_hook(after)
        with torch.no_grad(), bind_component_kernels(self.bindings(module)):
            result = module(hidden)
            projected = torch.nn.functional.linear(hidden * 2, module.up.weight, module.up.bias) + 1
            expected = torch.nn.functional.linear(torch.nn.functional.gelu(projected),
                                                   module.down.weight, module.down.bias)
        self.assertEqual(calls, ["before", "after"])
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_eval_grad_autocast_and_missing_bindings_fail_explicitly(self):
        torch = self.torch
        module = self.component("flashinfer_nvfp4_swiglu").to(dtype=torch.bfloat16)
        hidden = torch.randn(1, 1, self.config.hidden_size, dtype=torch.bfloat16)
        with torch.no_grad(), bind_component_kernels(self.bindings(module)), \
                self.assertRaisesRegex(RuntimeError, "eval"):
            module(hidden)
        module.eval()
        with bind_component_kernels(self.bindings(module)), self.assertRaisesRegex(RuntimeError, "gradients"):
            module(hidden)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16), \
                bind_component_kernels(self.bindings(module)), \
                self.assertRaisesRegex(RuntimeError, "explicit precision"):
            module(hidden)
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "prepared adapter"):
            module(hidden)

    def test_use_components_selects_same_factories_without_loading_flashinfer(self):
        torch = self.torch
        for name in CHOICES:
            with self.subTest(component=name):
                @use_components(mlp=name)
                def block(builder, layer_index):
                    return build_transformer_block(builder, layer_index)

                with torch.device("meta"):
                    model = build_gpt(self.config, block_factory=block)
                selected = model.blocks[0].mlp
                self.assertEqual(selected._tierweave_component_info.name, name)
                self.assertEqual(selected.up.projection_backend,
                                 "flashinfer_nvfp4" if "nvfp4" in name else "flashinfer_fp8")
                self.assertTrue(all(value.device.type == "meta" for value in selected.parameters()))

    def test_default_components_keep_training_gradients(self):
        torch = self.torch
        for name in ("gelu", "swiglu"):
            with self.subTest(component=name):
                module = self.component(name)
                hidden = torch.randn(2, 3, self.config.hidden_size, requires_grad=True)
                module(hidden).square().sum().backward()
                self.assertIsNotNone(hidden.grad)
                self.assertTrue(all(parameter.grad is not None for parameter in module.parameters()))
                self.assertFalse(any(hasattr(child, "projection_backend") for child in module.modules()))

    def test_attention_and_head_preserve_parameters_layout_hooks_and_arbitrary_widths(self):
        torch = self.torch
        from tierweave.core.parameter_layout import validate_parameter_layout_contract

        config = GPTConfig(vocab_size=23, hidden_size=12, num_heads=3, intermediate_size=37, num_layers=1)
        for kind, name, baseline in COMPONENTS:
            if kind == "mlp":
                continue
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(kind=kind, name=name, dtype=dtype):
                    reference = resolve_components(GPTComponents(**{kind: baseline}))[kind](config).to(dtype=dtype).eval()
                    module = resolve_components(GPTComponents(**{kind: name}))[kind](config).to(dtype=dtype).eval()
                    module.load_state_dict(reference.state_dict())
                    self.assertEqual(validate_parameter_layout_contract(module),
                                     validate_parameter_layout_contract(reference))
                    hidden = torch.randn(2, 3, config.hidden_size, dtype=dtype)
                    hook_calls = []
                    target = module.qkv if kind == "attention" else module
                    target.register_forward_hook(lambda owner, args, output: hook_calls.append(output.shape))
                    calls = []
                    with torch.no_grad(), bind_component_kernels(self.bindings(module, calls)):
                        output = module(hidden)
                        torch.testing.assert_close(output, reference(hidden), rtol=0, atol=0)
                    self.assertEqual(len(hook_calls), 1)
                    self.assertEqual(len(calls), 2 if kind == "attention" else 1)
                    self.assertEqual(output.dtype, dtype)
                    self.assertEqual(tuple(output.shape), (2, 3, config.hidden_size if kind == "attention" else config.vocab_size))
                    if kind == "head":
                        self.assertIsNone(module.bias)
                    self.assertFalse(tuple(module.buffers()))

    def test_low_precision_attention_selects_cache_core_explicitly(self):
        torch = self.torch
        from tierweave.modeling.gpt.components.attention import flashinfer_fp8_attention, flashinfer_nvfp4_attention

        hidden = torch.randn(1, 2, self.config.hidden_size, dtype=torch.bfloat16)
        positions = torch.tensor([[3, 4]])
        for factory in (flashinfer_fp8_attention, flashinfer_nvfp4_attention):
            with self.subTest(factory=factory.__name__):
                plain = factory(self.config)
                self.assertFalse(hasattr(plain, "cache_backend"))
                selected = partial(factory, attention_backend="flashinfer")
                module = selected(self.config).to(dtype=torch.bfloat16).eval()
                self.assertEqual(module.cache_backend, "flashinfer")
                self.assertIsNotNone(get_component_info("attention", selected))
                calls = []

                def attend(query, key, value):
                    calls.append((query.shape, key.shape, value.shape))
                    return query + key + value

                cache = SimpleNamespace(spec=module.cache_spec("state"), positions=positions,
                                        dtype=hidden.dtype, device=hidden.device, attention=attend)
                with torch.no_grad(), bind_component_kernels(self.bindings(module)):
                    output = module(hidden, positions=positions, cache=cache)
                    qkv = torch.nn.functional.linear(hidden, module.qkv.weight, module.qkv.bias)
                    q, k, v = qkv.reshape(1, 2, 3, self.config.num_heads, -1).unbind(2)
                    expected = torch.nn.functional.linear((q + k + v).reshape_as(hidden),
                                                           module.projection.weight, module.projection.bias)
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                self.assertEqual(len(calls), 1)
                self.assertEqual(tuple(calls[0][0]), (1, 2, 4, 32))
                for invalid in ("eager", "unknown", None, True):
                    with self.assertRaisesRegex(ValueError, "attention_backend"):
                        factory(self.config, attention_backend=invalid)

    def test_use_components_combines_attention_ffn_head_without_changing_model_schema(self):
        torch = self.torch
        config = GPTConfig(vocab_size=23, hidden_size=12, num_heads=3, intermediate_size=37, num_layers=1)
        tokens = torch.tensor([[1, 2, 3]])
        for attention, mlp, head in product(("fp8", "nvfp4"), repeat=3):
            for activation in ("gelu", "swiglu"):
                with self.subTest(attention=attention, mlp=mlp, head=head, activation=activation):
                    reference = build_gpt(config, GPTComponents(mlp=activation)).to(dtype=torch.bfloat16).eval()

                    @use_components(attention=f"flashinfer_{attention}",
                                    mlp=f"flashinfer_{mlp}_{activation}", head=f"flashinfer_{head}")
                    def block(builder, layer_index):
                        return build_transformer_block(builder, layer_index)

                    # The head belongs to the model factory rather than a block.
                    from tierweave.modeling.gpt import build_sequential_gpt
                    model_factory = use_components(head=f"flashinfer_{head}")(build_sequential_gpt)
                    model = build_gpt(config, block_factory=block, model_factory=model_factory).to(dtype=torch.bfloat16).eval()
                    model.load_state_dict(reference.state_dict())
                    with torch.no_grad(), bind_component_kernels(self.bindings(model)):
                        torch.testing.assert_close(model(tokens), reference(tokens), rtol=0, atol=0)
                    projections = [child for child in model.modules() if hasattr(child, "projection_backend")]
                    self.assertEqual(len(projections), 6 if activation == "swiglu" else 5)
                    self.assertEqual(len({type(child) for child in projections}), 1)
                    self.assertEqual(tuple(model.state_dict()), tuple(reference.state_dict()))


if __name__ == "__main__":
    unittest.main()
