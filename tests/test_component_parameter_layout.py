"""Complete physical-layout declarations across every built-in component.

Optional libraries are replaced only for factory construction. These checks
certify parameter metadata and adapter gradients, not external CUDA kernels.
"""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import FrozenInstanceError
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import textwrap
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


BUILTINS = {
    "embedding": ("learned",),
    "attention": ("sdpa", "eager", "flash_attn", "context_parallel", "flash_attn4",
                  "te_context_parallel", "tensor_parallel", "torch_tensor_parallel", "gated_delta", "fla_gated_delta"),
    "mlp": ("gelu", "swiglu", "liger_swiglu", "expert_parallel", "scattermoe",
            "sonicmoe", "deep_ep_deepgemm", "flash_comm"),
    "norm": ("rms_norm", "torch_rms_norm", "liger_rms_norm"),
    "head": ("linear",),
}
PACKED = frozenset(("scattermoe", "sonicmoe", "deep_ep_deepgemm", "flash_comm"))
ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def _optional_modules(modules):
    """Restore only our import substitutes, preserving lazy PyTorch imports."""
    previous = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, original in previous.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


@contextmanager
def _constructed(kind, name, *, bias):
    import torch
    from tests.communication_substitutes import cpu_collectives
    from tierweave.core import GroupSpec
    from tierweave.modeling.gpt import GPTComponents, GPTConfig
    from tierweave.modeling.gpt.components import resolve_components
    from tierweave.modeling.gpt.components.attention import softmax
    from tierweave.modeling.gpt.components.ffn import moe

    config = GPTConfig(vocab_size=19, hidden_size=128, num_heads=2, num_layers=1,
                       intermediate_size=128, max_seq_len=8, bias=bias)
    factory = resolve_components(GPTComponents(**{kind: name}))[kind]
    options = {}
    with ExitStack() as stack:
        if name in ("flash_attn", "flash_attn4"):
            parent, cute = ModuleType("flash_attn"), ModuleType("flash_attn.cute")
            parent.__path__ = []

            def construction_only(*args, **kwargs):
                raise AssertionError("Factory metadata tests must not dispatch an optional kernel")

            parent.flash_attn_qkvpacked_func = construction_only
            cute.flash_attn_func = construction_only
            parent.cute = cute
            stack.enter_context(_optional_modules({"flash_attn": parent, "flash_attn.cute": cute}))
        elif name in ("liger_swiglu", "liger_rms_norm"):
            from tests.test_dense_backends import liger_substitutes
            stack.enter_context(liger_substitutes(torch, allow_cpu=False))
        elif name == "fla_gated_delta":
            from tests.test_gated_delta import _fla_substitute
            stack.enter_context(_fla_substitute(torch, []))
        elif name == "scattermoe":
            from tests.test_moe_backends import _cpu_kernel_spy
            stack.enter_context(_cpu_kernel_spy())
            options["num_experts"] = 4
        elif name == "sonicmoe":
            from tests.test_sonic_moe import _cpu_sonic_spy
            stack.enter_context(_cpu_sonic_spy())
            options["num_experts"] = 4
        if name in ("context_parallel", "te_context_parallel", "tensor_parallel", "torch_tensor_parallel"):
            stack.enter_context(patch("torch.distributed.get_rank", return_value=0))
            options.update(group=GroupSpec("context", "cp", (0, 1)), process_group=object())
            stack.enter_context(patch.object(softmax, "_validate_process_group",
                                            side_effect=lambda group, handle: handle))
            stack.enter_context(patch.object(softmax, "bind_communication", side_effect=cpu_collectives))
            stack.enter_context(patch("torch.distributed.get_backend", return_value="gloo"))
            if name == "torch_tensor_parallel":
                from tierweave.modeling.gpt.components import parallel_linear

                def construction_linears(hidden_size, local_width, bias, *args, **kwargs):
                    # This test covers the factory's storage contracts only;
                    # real DTensor hooks and collectives have distributed tests.
                    return (torch.nn.Linear(hidden_size, 3 * local_width, bias=bias),
                            torch.nn.Linear(local_width, hidden_size, bias=bias))

                stack.enter_context(patch.object(parallel_linear, "make_torch_parallel_linears",
                                                side_effect=construction_linears))
            if name == "te_context_parallel":
                from tests.test_transformer_engine_attention import _cpu_te_spy
                spy = stack.enter_context(_cpu_te_spy())
                stack.enter_context(patch("torch.distributed.get_backend", return_value="nccl"))
                options["cp_stream"] = spy.stream
        elif name in ("expert_parallel", "deep_ep_deepgemm", "flash_comm"):
            group = GroupSpec("experts", "ep", (0, 1))
            stack.enter_context(patch("torch.distributed.get_rank", return_value=1))
            if name == "deep_ep_deepgemm":
                from tests.test_deep_ep_moe import _Buffer, _substitutes
                buffer = _Buffer()
                stack.enter_context(_substitutes(buffer, distributed=True))
                options.update(group=group, process_group=None, buffer=buffer,
                               num_experts=4, max_tokens_per_rank=8)
            else:
                process_group = object()
                stack.enter_context(patch.object(moe, "_validate_process_group", return_value=process_group))
                options.update(group=group, process_group=process_group, num_experts=4)
                if name == "expert_parallel":
                    stack.enter_context(patch.object(moe, "bind_communication", side_effect=cpu_collectives))
                if name == "flash_comm":
                    from tests.test_flash_comm_moe import _cpu_flash_kernels
                    options["kernels"] = stack.enter_context(_cpu_flash_kernels(config, group, process_group))
        yield factory(config, **options)


class ComponentParameterLayoutMetadataTests(unittest.TestCase):
    def test_all_builtin_registry_records_have_explicit_kinds_and_recipes_without_dependencies(self):
        source = f"""
            import json
            import sys
            class ForbiddenImports:
                def find_spec(self, fullname, path=None, target=None):
                    for prefix in ('torch', 'triton', 'flash_attn', 'liger_kernel', 'fla',
                                   'sonicmoe', 'scattermoe', 'deep_ep', 'deep_gemm', 'flash_comm',
                                   'transformer_engine', 'tierweave.training', 'tierweave.runtime'):
                        if fullname == prefix or fullname.startswith(prefix + '.'):
                            raise AssertionError('Unexpected layout query import: ' + fullname)
            sys.meta_path.insert(0, ForbiddenImports())
            from tierweave.modeling.gpt import get_component_info
            builtins = {BUILTINS!r}
            packed = {tuple(PACKED)!r}
            records = []
            for kind, names in builtins.items():
                for name in names:
                    info = get_component_info(kind, name)
                    assert info.parameter_layout_kind == ('packed' if name in packed else 'direct')
                    assert info.parameter_layout_recipe
                    records.append(info.to_dict())
            print(json.dumps(records))
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        records = json.loads(result.stdout)
        self.assertEqual(len(records), 23)
        for record in records:
            self.assertIn(record["parameter_layout_kind"], ("direct", "packed"))
            self.assertTrue(record["parameter_layout_recipe"])

    def test_custom_registry_defaults_to_unknown_and_descriptors_are_immutable(self):
        from tierweave.core.parameter_layout import DirectParameterLayout, ParameterLayoutContract
        from tierweave.modeling.gpt import ComponentInfo, get_component_info

        info = ComponentInfo("mlp", "custom_layout_not_declared")
        self.assertEqual(info.parameter_layout_kind, "unknown")
        self.assertIsNone(info.parameter_layout_recipe)
        self.assertEqual(info.to_dict()["parameter_layout_kind"], "unknown")
        self.assertIsNone(get_component_info("mlp", lambda config: None))
        direct = DirectParameterLayout("weight", (3, 2))
        contract = ParameterLayoutContract("test.linear.v1", direct=(direct,))
        self.assertEqual(contract.kind, "direct")
        with self.assertRaises(FrozenInstanceError):
            direct.shape = (2, 3)
        with self.assertRaises(FrozenInstanceError):
            contract.recipe = "mutated"


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch installation")
class ComponentParameterLayoutConstructionTests(unittest.TestCase):
    def assert_complete(self, module, kind, name):
        from tierweave.core.parameter_layout import get_parameter_layout_contract, validate_parameter_layout_contract
        from tierweave.modeling.gpt import get_component_info

        contract = get_parameter_layout_contract(module)
        self.assertIsNotNone(contract)
        self.assertEqual(validate_parameter_layout_contract(module), contract)
        info = get_component_info(kind, name)
        self.assertEqual(contract.kind, info.parameter_layout_kind)
        self.assertEqual(contract.recipe, info.parameter_layout_recipe)
        parameters = dict(module.named_parameters())
        entries = list(contract.direct) + [member for pack in contract.packs for member in pack.members]
        self.assertEqual(len(entries), len({entry.key for entry in entries}))
        self.assertEqual({entry.key for entry in entries}, set(parameters))
        for entry in entries:
            self.assertEqual(entry.shape, tuple(parameters[entry.key].shape))
        if name in PACKED:
            self.assertEqual({entry.key for entry in contract.direct}, {"router.weight"})
            self.assertEqual(tuple(module.parameter_layouts()), contract.packs)
        else:
            self.assertEqual(contract.packs, ())
        if name in ("expert_parallel", "deep_ep_deepgemm", "flash_comm"):
            expert_keys = [entry.key for entry in entries if entry.key.startswith("experts.")]
            self.assertTrue(expert_keys)
            self.assertEqual({key.split(".")[1] for key in expert_keys}, {"2", "3"})
        if name in ("gated_delta", "fla_gated_delta"):
            self.assertTrue({"A_log", "dt_bias", "o_norm.weight"}.issubset(parameters))

    def test_every_factory_covers_all_weights_biases_and_router_parameters(self):
        observed = set()
        for kind, names in BUILTINS.items():
            for name in names:
                biases = (False,) if name in ("deep_ep_deepgemm", "flash_comm") else (False, True)
                for bias in biases:
                    with self.subTest(kind=kind, name=name, bias=bias), _constructed(kind, name, bias=bias) as module:
                        self.assert_complete(module, kind, name)
                        observed.add((kind, name))
        self.assertEqual(len(observed), 23)

    def test_parameterless_known_contract_is_distinct_from_unknown_custom_module(self):
        import torch
        from tierweave.core.parameter_layout import (
            declare_parameter_layout, get_parameter_layout_contract, validate_parameter_layout_contract,
        )

        module = torch.nn.Identity()
        self.assertIsNone(get_parameter_layout_contract(module))
        self.assertIsNone(validate_parameter_layout_contract(module))
        self.assertIs(declare_parameter_layout(module, "test.identity.v1"), module)
        contract = validate_parameter_layout_contract(module)
        self.assertEqual((contract.kind, contract.direct, contract.packs), ("direct", (), ()))
        self.assertIs(declare_parameter_layout(module, None), module)
        self.assertIsNone(get_parameter_layout_contract(module))
        self.assertIsNone(validate_parameter_layout_contract(module))

    def test_custom_expert_factory_does_not_inherit_default_expert_layout_recipe(self):
        import torch
        from tests.communication_substitutes import cpu_collectives
        from tierweave.core import GroupSpec
        from tierweave.core.parameter_layout import get_parameter_layout_contract, validate_parameter_layout_contract
        from tierweave.modeling.gpt import GPTConfig
        from tierweave.modeling.gpt.components.ffn import moe

        config = GPTConfig(vocab_size=19, hidden_size=8, num_heads=2, intermediate_size=12)
        with patch.object(moe, "_validate_process_group", return_value=None), \
                patch.object(moe, "bind_communication", side_effect=cpu_collectives), \
                patch("torch.distributed.get_rank", return_value=0):
            module = moe.build_expert_parallel_moe(
                config, GroupSpec("experts", "ep", (0, 1)), None, num_experts=4,
                expert_factory=lambda value: torch.nn.Linear(value.hidden_size, value.hidden_size),
                expert_signature="test.custom_linear.v1",
            )
        self.assertIsNone(get_parameter_layout_contract(module))
        self.assertIsNone(validate_parameter_layout_contract(module))

    def test_builder_checks_catalogue_kind_recipe_and_explicit_unknown_without_registry_leaks(self):
        source = """
            import torch
            from tierweave.core.parameter_layout import (
                ParameterPack, declare_parameter_layout, get_parameter_layout_contract,
            )
            from tierweave.modeling.gpt import GPTBuilder, GPTComponents, GPTConfig, register_component

            config = GPTConfig(vocab_size=19, hidden_size=8, num_heads=2, num_layers=1)
            def linear(config):
                return torch.nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            def wrong_recipe(config):
                return declare_parameter_layout(linear(config), 'test.instance.v1')
            def wrong_kind(config):
                module = linear(config)
                pack = ParameterPack.from_shapes('weight', (('weight', (8, 8)),), (8, 8))
                return declare_parameter_layout(module, 'test.catalogue.v1', packs=(pack,))
            def explicit_unknown(config):
                return declare_parameter_layout(linear(config), None)
            def method_unknown(config):
                module = linear(config)
                module.parameter_layout_contract = lambda: None
                return module

            for name, factory, accepted in (
                ('layout_builder_missing', linear, False),
                ('layout_builder_recipe', wrong_recipe, False),
                ('layout_builder_kind', wrong_kind, False),
                ('layout_builder_unknown', explicit_unknown, True),
                ('layout_builder_method_unknown', method_unknown, True),
            ):
                register_component('mlp', name, parameter_layout_kind='direct',
                                   parameter_layout_recipe='test.catalogue.v1')(factory)
                builder = GPTBuilder(config, GPTComponents(mlp=name), lambda *_: None)
                if accepted:
                    module = builder.component('mlp')
                    assert get_parameter_layout_contract(module) is None
                    assert not getattr(module, '_tierweave_contracts_unknown', False)
                else:
                    try:
                        builder.component('mlp')
                    except ValueError:
                        pass
                    else:
                        raise AssertionError('Builder accepted invalid layout: ' + name)
            print('PASS')
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.strip(), "PASS")

    def test_malformed_and_incomplete_contracts_are_rejected(self):
        import torch
        from tierweave.core.parameter_layout import (
            DirectParameterLayout, ParameterLayoutContract, ParameterPack,
            declare_parameter_layout, validate_parameter_layout_contract,
        )

        weight = DirectParameterLayout("weight", (2, 3))
        bias = DirectParameterLayout("bias", (2,))
        with self.assertRaises(ValueError):
            ParameterLayoutContract("test.duplicate.v1", direct=(weight, weight))
        pack = ParameterPack.from_shapes("projection", (("weight", (2, 3)),), (2, 3))
        with self.assertRaises(ValueError):
            ParameterLayoutContract("test.overlap.v1", direct=(weight, bias), packs=(pack,))
        cases = {
            "missing": (weight,),
            "extra": (weight, bias, DirectParameterLayout("extra", (1,))),
            "shape": (DirectParameterLayout("weight", (3, 2)), bias),
        }
        for name, direct in cases.items():
            with self.subTest(case=name):
                module = torch.nn.Linear(3, 2)
                contract = ParameterLayoutContract(f"test.{name}.v1", direct=direct)
                module.parameter_layout_contract = lambda: contract
                with self.assertRaises(ValueError):
                    validate_parameter_layout_contract(module)
        module = declare_parameter_layout(torch.nn.Linear(3, 2), "test.linear.v1")
        module.register_parameter("extra", torch.nn.Parameter(torch.ones(1)))
        with self.assertRaises(ValueError):
            validate_parameter_layout_contract(module)

    def test_direct_contract_preserves_retain_recompute_outputs_and_gradients(self):
        import torch
        from tierweave.core.parameter_layout import validate_parameter_layout_contract
        from tierweave.modeling.gpt import GPTConfig
        from tierweave.modeling.gpt.components.ffn import swiglu_mlp
        from tierweave.training.adapters.functional import FunctionalBlock

        config = GPTConfig(vocab_size=19, hidden_size=8, num_heads=2, intermediate_size=12, bias=True)
        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy):
                module = swiglu_mlp(config)
                reference = deepcopy(module)
                self.assertEqual(validate_parameter_layout_contract(module).kind, "direct")
                tensors = {name: parameter.detach().clone() for name, parameter in module.named_parameters()}
                module.to("meta")
                block = FunctionalBlock(module, {key: key for key in tensors}, activation_policy=policy)
                self.assertEqual(block.parameter_layouts, ())
                lease = SimpleNamespace(tensors=tensors, version=0, released=False)
                value = torch.randn(3, 8)
                expected_input = value.clone().requires_grad_()
                expected = reference(expected_input)
                expected_gradients = torch.autograd.grad(expected.sum(), (expected_input, *reference.parameters()))
                gradients = {}
                sink = SimpleNamespace(parameter_version=lambda _: 0,
                                       accumulate=lambda key, gradient: gradients.__setitem__(key, gradient))
                record = block.forward(value, lease, 0)
                input_gradient = block.backward(record, torch.ones_like(record.output), lease, sink)
                torch.testing.assert_close(record.output, expected)
                torch.testing.assert_close(input_gradient, expected_gradients[0])
                for (name, _), gradient in zip(reference.named_parameters(), expected_gradients[1:]):
                    torch.testing.assert_close(gradients[name], gradient)
                record.release()


if __name__ == "__main__":
    unittest.main()
