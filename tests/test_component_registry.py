"""Capability metadata must remain inert and survive component construction."""
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from functools import partial
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest
from unittest.mock import patch

from tierweave.modeling.gpt import (
    ComponentBenchmark, ComponentInfo, GPTComponents, GPTConfig, build_gpt, get_component_info,
    list_components, register_component,
)


ROOT = Path(__file__).resolve().parents[1]


class ComponentRegistryTests(unittest.TestCase):
    def test_catalogue_queries_do_not_import_or_probe_optional_dependencies(self):
        source = """
            import json
            import sys
            class ForbiddenImports:
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in ('torch', 'flash_attn', 'liger_kernel',
                                                   'scattermoe', 'triton', 'sonicmoe', 'deep_ep',
                                                   'deep_gemm', 'flash_comm', 'fla', 'flashinfer'):
                        raise AssertionError('Dependency was probed: ' + fullname)
            sys.meta_path.insert(0, ForbiddenImports())
            from tierweave.modeling.gpt import get_component_info, list_components
            assert get_component_info('attention', 'flash_attn').supports('training')
            assert get_component_info('mlp', 'scattermoe').supports('decode')
            assert list_components('norm', mode='prefill')
            assert 'tierweave.runtime' not in sys.modules
            assert 'tierweave.training' not in sys.modules
            print(json.dumps([info.to_dict() for info in list_components(mode='decode')]))
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows = json.loads(result.stdout)
        self.assertTrue(rows)
        self.assertTrue(all("decode" in row["modes"] for row in rows))
        self.assertEqual({row["name"] for row in rows if row["kind"] == "attention"},
                         {"auto", "sdpa", "eager", "flashinfer", "flashinfer_fp8", "flashinfer_nvfp4",
                          "flashinfer_fp8_quantized", "flashinfer_nvfp4_quantized",
                          "tensor_parallel", "torch_tensor_parallel"})
        self.assertEqual({row["name"] for row in rows if row["kind"] == "embedding"}, {"learned"})
        self.assertEqual({row["name"] for row in rows if row["kind"] == "norm"},
                         {"rms_norm", "torch_rms_norm", "liger_rms_norm"})

    def test_removed_layernorm_names_are_rejected(self):
        from tierweave.modeling.gpt.components import resolve_components

        for name in ("layer_norm", "liger_layer_norm"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "Unknown GPT norm"):
                    get_component_info("norm", name)
                with self.assertRaisesRegex(ValueError, "Unknown GPT norm"):
                    resolve_components(GPTComponents(norm=name))

    def test_modes_describe_input_contract_and_allow_multiple_uses(self):
        for kind, name in (("norm", "rms_norm"), ("mlp", "gelu"), ("head", "linear")):
            info = get_component_info(kind, name)
            self.assertEqual(info.modes, ("training", "prefill", "decode"))
            self.assertIn(info, list_components(kind, mode="decode"))
        for name in ("sdpa", "eager", "tensor_parallel", "torch_tensor_parallel"):
            self.assertEqual(get_component_info("attention", name).modes, ("training", "prefill", "decode"))
        self.assertEqual(get_component_info("attention", "flashinfer").modes, ("prefill", "decode"))
        for name in ("flash_attn", "context_parallel"):
            info = get_component_info("attention", name)
            self.assertEqual(info.modes, ("training", "prefill"))
            self.assertFalse(info.supports("decode"))
        self.assertTrue(get_component_info("embedding", "learned").supports("decode"))
        with self.assertRaises(ValueError):
            list_components(mode="train")
        with self.assertRaises(ValueError):
            list_components("unknown")
        with self.assertRaises(ValueError):
            get_component_info("norm", "not_registered")

    def test_capabilities_are_immutable_serializable_and_validated(self):
        info = ComponentInfo("norm", "metadata_test", modes=["decode", "training"],
                             dependencies=["example-kernels"], devices=["cuda"])
        self.assertEqual(info.modes, ("training", "decode"))
        self.assertEqual(info.dependencies, ("example-kernels",))
        self.assertEqual(json.loads(json.dumps(info.to_dict()))["devices"], ["cuda"])
        with self.assertRaises(FrozenInstanceError):
            info.backend = "changed"
        for kwargs in ({"modes": ()}, {"modes": ("unknown",)}, {"modes": ("training", "training")},
                       {"modes": "training"}, {"backend": " "}, {"devices": ("cuda", "cuda")},
                       {"dependencies": ("",)}, {"parameter_schema": ""}):
            with self.subTest(kwargs=kwargs), self.assertRaises((TypeError, ValueError)):
                register_component("norm", "invalid_metadata", **kwargs)
        with self.assertRaises(ValueError):
            get_component_info("norm", "invalid_metadata")

    def test_operation_benchmark_is_shared_by_registered_backends(self):
        from tierweave.modeling.gpt.components import registry

        info = get_component_info("attention", "sdpa")
        declaration = info.benchmark
        self.assertEqual(declaration, get_component_info("attention", "eager").benchmark)
        self.assertEqual(declaration.modes, ("training",))
        self.assertEqual(json.loads(json.dumps(info.to_dict()))["benchmark"], {
            "name": "causal_attention_training", "workload": "attention.causal.training",
            "reference": "eager", "reference_kind": "registered", "local_candidates": [], "modes": ["training"],
            "reference_modes": ["training", "prefill", "decode"],
            "parameters": ["batch_size", "sequence_length", "hidden_size", "num_heads", "dtype"],
            "defaults": {"batch_size": 2, "sequence_length": 8, "hidden_size": 64, "num_heads": 4, "dtype": "float32"},
        })
        with self.assertRaises(FrozenInstanceError):
            declaration.reference = "sdpa"
        self.assertIsNone(get_component_info("attention", "auto").benchmark)
        with patch.dict(registry._REGISTRY["attention"]):
            register_component("attention", "extra", operation=info.operation)(lambda config: None)
            self.assertEqual(get_component_info("attention", "extra").benchmark, declaration)
            with self.assertRaisesRegex(ValueError, "Conflicting benchmark"):
                register_component("attention", "conflict", operation=info.operation,
                                   benchmark=replace(declaration, reference="sdpa"))(lambda config: None)
            with self.assertRaisesRegex(ValueError, "Unknown GPT"):
                get_component_info("attention", "conflict")

    def test_benchmark_defaults_survive_copying_without_executing_or_exporting_the_factory(self):
        from tierweave.modeling.gpt.components import registry

        def inputs(shape):
            self.fail("Metadata queries must not execute the input factory")

        defaults = {"width": 8, "bias": False, "dtype": "float32"}
        declaration = ComponentBenchmark("example", "test.example", "example", ("training",), defaults, inputs)
        defaults["width"] = 4
        with patch.dict(registry._REGISTRY["norm"]):
            register_component("norm", "example", operation="example.v1", benchmark=declaration)(lambda config: None)
            info = deepcopy(get_component_info("norm", "example"))
            self.assertEqual(info.benchmark, declaration)
            self.assertIs(info.benchmark.inputs, inputs)
            exported = json.loads(json.dumps(info.to_dict()))["benchmark"]
            self.assertNotIn("inputs", exported)
            self.assertEqual(exported["defaults"]["width"], 8)
            with self.assertRaises(TypeError):
                info.benchmark.defaults["width"] = 16

    def test_invalid_benchmark_declarations_are_rejected(self):
        declaration = get_component_info("norm", "rms_norm").benchmark
        for kwargs in ({"name": ""}, {"modes": ()}, {"modes": ("invalid",)}, {"reference": ""},
                       {"workload": " "}, {"inputs": "module.run"}, {"inputs": None},
                       {"reference_kind": "unknown"}, {"local_candidates": "candidate"},
                       {"local_candidates": (declaration.reference,)}, {"local_candidates": ("a", "a")},
                       {"defaults": "dtype"}, {"defaults": {"mode": "invalid"}}, {"defaults": {"": 8}},
                       {"defaults": {"width": 1.5}}, {"defaults": {"width": [8]}}, {"defaults": {"f": lambda: 1}}):
            with self.subTest(kwargs=kwargs), self.assertRaises((TypeError, ValueError)):
                replace(declaration, **kwargs)
        with self.assertRaises(ValueError):
            register_component("norm", "invalid", benchmark=declaration)
        with self.assertRaises(TypeError):
            register_component("norm", "invalid", operation="test", benchmark="norm.rms")

    def test_functional_reference_and_local_candidates_survive_copying(self):
        original = get_component_info("mlp", "sonicmoe").benchmark
        declaration = deepcopy(original)
        self.assertEqual(original, declaration)
        exported = json.loads(json.dumps(declaration.to_dict()))
        self.assertEqual(exported["reference_kind"], "functional")
        self.assertEqual(exported["reference"], "all_experts")
        self.assertEqual(exported["local_candidates"], ["routed"])
        self.assertNotIn("inputs", exported)

    def test_registration_keeps_callable_identity_and_bound_metadata(self):
        calls = []

        def factory(config, *, setting=1):
            calls.append(setting)

        self.assertIs(register_component("mlp", "registry_identity_test")(factory), factory)
        info = get_component_info("mlp", factory)
        self.assertEqual(info.modes, ("training",))
        self.assertIs(get_component_info("mlp", partial(factory, setting=2)), info)
        self.assertEqual(calls, [])
        self.assertIsNone(get_component_info("mlp", lambda config: None))
        with self.assertRaises(ValueError):
            register_component("mlp", "registry_identity_test")(factory)
        with self.assertRaises(TypeError):
            register_component("mlp", "registry_noncallable_test")(None)
        register_component("mlp", "registry_identical_alias_test")(factory)
        self.assertIs(get_component_info("mlp", partial(factory, setting=3)), info)
        register_component("mlp", "registry_alias_test", modes=("prefill",))(factory)
        self.assertEqual(get_component_info("mlp", "registry_alias_test").modes, ("prefill",))
        with self.assertRaisesRegex(ValueError, "multiple registrations"):
            get_component_info("mlp", factory)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class ComponentModeIntegrationTests(unittest.TestCase):
    def test_graph_baseline_math_configuration_has_explicit_live_guards(self):
        from tierweave.core.module_effects import get_forward_rng_contract
        from tierweave.modeling.gpt.components.ffn.dense import gelu_mlp
        from tierweave.modeling.gpt.components.norm.rms import rms_norm
        from tierweave.training.adapters.schema import ModuleSchema

        config = GPTConfig(vocab_size=19, hidden_size=8, num_heads=2)
        for factory, path, field, changed in ((gelu_mlp, "activation", "approximate", "tanh"),
                                               (rms_norm, "", "eps", 0.1)):
            with self.subTest(factory=factory):
                module = factory(config)
                owner = module.get_submodule(path) if path else module
                declaration = get_forward_rng_contract(module)
                self.assertIn((path, field, getattr(owner, field)), declaration.attributes)
                schema = ModuleSchema(module, freeze_call=True)
                schema.check_metadata()
                setattr(owner, field, changed)
                self.assertIsNone(get_forward_rng_contract(module))
                with self.assertRaisesRegex(RuntimeError, "attribute changed"):
                    schema.check_metadata()

    def test_registered_and_partial_capabilities_reach_training_boundary(self):
        from torch import nn
        from tierweave.training.adapters import gpt_invocations, make_parallel_invocation_factory

        @register_component("norm", "registry_decode_norm", modes=("decode",))
        def decode_norm(config, *, eps=1e-5):
            return nn.RMSNorm(config.hidden_size, eps=eps)

        config = GPTConfig(vocab_size=19, num_layers=1, hidden_size=8, num_heads=2)
        for selection in ("registry_decode_norm", partial(decode_norm, eps=1e-4)):
            with self.subTest(selection=selection):
                model = build_gpt(config, GPTComponents(norm=selection))
                self.assertEqual(model.blocks[0].attention_norm._tierweave_component_info.modes, ("decode",))
                for factory in (None, make_parallel_invocation_factory()):
                    with self.assertRaisesRegex(ValueError, "does not support training"):
                        gpt_invocations(model, invocation_factory=factory)
        # Per-layer declarations are checked as well as global choices.
        mixed = build_gpt(config, layer_components=(GPTComponents(norm=decode_norm),))
        with self.assertRaisesRegex(ValueError, "does not support training"):
            gpt_invocations(mixed)
        plain = build_gpt(config, GPTComponents(norm=lambda config: nn.RMSNorm(config.hidden_size)))
        self.assertFalse(hasattr(plain.blocks[0].attention_norm, "_tierweave_component_info"))
        self.assertTrue(gpt_invocations(plain))

    def test_rmsnorm_factory_selection_preserves_parameter_schema_and_training(self):
        import torch
        from tierweave.training.adapters import gpt_invocations

        config = GPTConfig(vocab_size=19, num_layers=1, hidden_size=8, num_heads=2)
        for name in ("rms_norm", "torch_rms_norm"):
            model = build_gpt(config, GPTComponents(norm=name))
            self.assertEqual(model.blocks[0].attention_norm._tierweave_component_info.name, name)
            self.assertTrue(gpt_invocations(model))
            output = model(torch.ones(2, 3, dtype=torch.long))
            output.square().sum().backward()
            self.assertTrue(all(value.grad is not None for value in model.parameters()))
        self.assertEqual(get_component_info("norm", "rms_norm").parameter_schema,
                         get_component_info("norm", "torch_rms_norm").parameter_schema)


if __name__ == "__main__":
    unittest.main()
