"""Scoped construction decorators preserve model math and builder ownership."""
from dataclasses import replace
from functools import partial
import importlib.util
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

from tierweave.modeling.gpt import (
    GPTBuilder, GPTComponents, GPTConfig, build_gpt, build_sequential_gpt,
    build_transformer_block, use_components,
)


class UseComponentsMetadataTests(unittest.TestCase):
    def test_exports_validation_and_wrapping_are_lazy(self):
        source = """
            import inspect
            import sys
            class ForbiddenImports:
                def find_spec(self, fullname, path=None, target=None):
                    for prefix in ('torch', 'triton', 'flash_attn', 'scattermoe', 'liger_kernel',
                                   'tierweave.training', 'tierweave.runtime'):
                        if fullname == prefix or fullname.startswith(prefix + '.'):
                            raise AssertionError(fullname)
            sys.meta_path.insert(0, ForbiddenImports())
            from tierweave.modeling import use_components as public
            from tierweave.modeling.gpt import GPTBuilder, GPTComponents, GPTConfig, use_components
            from tierweave.modeling.gpt.components import use_components as component_public
            assert public is use_components is component_public
            def block(builder, layer_index: int = 0):
                "A custom block factory."
                return builder, layer_index
            wrapped = use_components(attention='not_registered_yet', mlp=lambda config: None)(block)
            assert inspect.signature(wrapped) == inspect.signature(block)
            assert wrapped.__name__ == block.__name__
            assert wrapped.__doc__ == block.__doc__
            assert wrapped.__wrapped__ is block
            parent = GPTBuilder(GPTConfig(vocab_size=19), GPTComponents(), block)
            scoped, index = use_components(attention='flash_attn')(block)(builder=parent, layer_index=1)
            assert scoped is not parent and index == 1
            assert scoped.components.attention == 'flash_attn'
            assert parent.components.attention == 'sdpa'
            for operation in (lambda: use_components()(None), lambda: wrapped(object())):
                try:
                    operation()
                except TypeError:
                    pass
                else:
                    raise AssertionError('Invalid factory/builder was accepted')
            for options in ({'unknown_slot': 'gelu'}, {'mlp': ''}, {'norm': None},
                            {'attention': 3}, {'head': ' linear '}):
                try:
                    use_components(**options)
                except (TypeError, ValueError):
                    pass
                else:
                    raise AssertionError(options)
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class UseComponentsConstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        previous_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

    def setUp(self):
        import torch

        self.torch = torch
        self.config = GPTConfig(vocab_size=19, max_seq_len=8, num_layers=2,
                                hidden_size=8, num_heads=2, intermediate_size=12)

    def test_model_and_block_decorators_match_explicit_configuration_exactly(self):
        torch = self.torch
        config = replace(self.config, dropout=0.2)
        choices = GPTComponents(attention="eager", norm="rms_norm", mlp="swiglu")
        tokens = torch.arange(10).reshape(2, 5) % config.vocab_size
        for scope in ("model", "block"):
            with self.subTest(scope=scope):
                torch.manual_seed(711)
                reference = (build_gpt(config, choices) if scope == "model" else
                             build_gpt(config, layer_components=(choices,) * config.num_layers))
                expected_init_rng = torch.get_rng_state().clone()
                torch.manual_seed(711)
                decorate = use_components(attention="eager", norm="rms_norm", mlp="swiglu")
                actual = (build_gpt(config, model_factory=decorate(build_sequential_gpt))
                          if scope == "model" else
                          build_gpt(config, block_factory=decorate(build_transformer_block)))
                torch.testing.assert_close(torch.get_rng_state(), expected_init_rng, rtol=0, atol=0)
                self.assertEqual(tuple(actual.state_dict()), tuple(reference.state_dict()))
                for name, value in actual.state_dict().items():
                    torch.testing.assert_close(value, reference.state_dict()[name], rtol=0, atol=0)
                torch.manual_seed(812)
                expected = reference(tokens)
                expected.square().sum().backward()
                expected_train_rng = torch.get_rng_state().clone()
                torch.manual_seed(812)
                output = actual(tokens)
                output.square().sum().backward()
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                torch.testing.assert_close(torch.get_rng_state(), expected_train_rng, rtol=0, atol=0)
                for (name, parameter), (_, expected_parameter) in zip(
                        actual.named_parameters(), reference.named_parameters()):
                    with self.subTest(parameter=name):
                        self.assertIsNotNone(parameter.grad)
                        torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=0, atol=0)

    def test_stacked_and_nested_scopes_override_explicit_fields_only(self):
        torch = self.torch
        global_choices = GPTComponents()
        layers = (GPTComponents(mlp="swiglu", norm="torch_rms_norm"), GPTComponents(attention="eager"))
        seen_models, seen_blocks = [], []

        @use_components(norm="torch_rms_norm")
        def block_factory(builder, layer_index):
            seen_blocks.append((builder.components, builder.layer_components))
            return build_transformer_block(builder, layer_index)

        @use_components(attention="eager", norm="torch_rms_norm")
        @use_components(norm="rms_norm")
        def model_factory(builder):
            seen_models.append(builder)
            return build_sequential_gpt(builder)

        model = build_gpt(self.config, global_choices, layer_components=layers,
                          model_factory=model_factory, block_factory=block_factory)
        expected_global = replace(global_choices, attention="eager", norm="rms_norm")
        expected_layers = tuple(replace(choice, attention="eager", norm="rms_norm") for choice in layers)
        self.assertEqual(model.components, expected_global)
        self.assertEqual(model.layer_components, expected_layers)
        self.assertEqual(seen_models[0].components, expected_global)
        self.assertEqual(seen_models[0].layer_components, expected_layers)
        for selected, per_layer in seen_blocks:
            self.assertEqual(selected, replace(expected_global, norm="torch_rms_norm"))
            self.assertEqual(per_layer, tuple(replace(choice, norm="torch_rms_norm") for choice in expected_layers))
        self.assertTrue(all(isinstance(block.attention_norm, torch.nn.RMSNorm) for block in model.blocks))
        self.assertEqual(model.head.norm._tierweave_component_info.name, "rms_norm")
        self.assertTrue(hasattr(model.blocks[0].mlp, "gate"))
        self.assertIsInstance(model.blocks[1].mlp.activation, torch.nn.GELU)
        # The original selections still work independently after all nested scopes.
        plain = build_gpt(self.config, global_choices, layer_components=layers)
        self.assertEqual(plain.components, global_choices)
        self.assertEqual(plain.layer_components, layers)
        self.assertEqual(plain.head.norm._tierweave_component_info.name, "rms_norm")

    def test_partial_identity_capabilities_and_training_guard_survive_scope(self):
        from tierweave.modeling.gpt.components import get_component_info, register_component
        from tierweave.training.adapters import gpt_invocations

        torch = self.torch
        marker = object()
        captured = []

        @register_component("mlp", "test_scoped_decode_only", modes=("decode",), backend="test")
        def decoder_mlp(config, *, owner):
            module = torch.nn.Linear(config.hidden_size, config.hidden_size)
            module.owner = owner
            return module

        bound = partial(decoder_mlp, owner=marker)

        @use_components(mlp=bound)
        def factory(builder):
            captured.append(builder)
            return build_sequential_gpt(builder)

        model = build_gpt(self.config, model_factory=factory)
        self.assertIs(captured[0].components.mlp, bound)
        self.assertTrue(all(choice.mlp is bound for choice in captured[0].layer_components))
        self.assertEqual(len({id(block.mlp) for block in model.blocks}), self.config.num_layers)
        info = get_component_info("mlp", bound)
        for block in model.blocks:
            self.assertIs(block.mlp.owner, marker)
            self.assertEqual(block.mlp._tierweave_component_info, info)
        with self.assertRaisesRegex(ValueError, "does not support training"):
            gpt_invocations(model)

    def test_exception_does_not_mutate_parent_builder_or_factory_resolution(self):
        torch = self.torch
        choices = GPTComponents()
        layers = (choices, GPTComponents(mlp="swiglu"))
        parent = GPTBuilder(self.config, choices, build_transformer_block, layer_components=layers)
        retained = []

        @use_components(mlp="swiglu", norm="torch_rms_norm")
        def fail(builder):
            retained.append(builder.component("mlp", layer_index=0))
            raise RuntimeError("factory failed")

        with self.assertRaisesRegex(RuntimeError, "factory failed"):
            fail(parent)
        self.assertIs(parent.components, choices)
        self.assertEqual(parent.layer_components, layers)
        self.assertIsInstance(parent.component("mlp", layer_index=0).activation, torch.nn.GELU)
        self.assertTrue(hasattr(parent.component("mlp", layer_index=1), "gate"))
        self.assertEqual(parent.component("norm")._tierweave_component_info.name, "rms_norm")
        self.assertTrue(hasattr(retained[0], "gate"))

    def test_component_and_block_freshness_is_shared_across_scoped_builders(self):
        torch = self.torch
        shared = torch.nn.Identity()
        singleton = lambda config: shared
        parent = GPTBuilder(self.config, GPTComponents(mlp=singleton), build_transformer_block)

        @use_components(mlp=singleton)
        def first(builder):
            return builder.component("mlp", layer_index=0)

        @use_components(mlp=singleton, norm="rms_norm")
        def second(builder):
            return builder.component("mlp", layer_index=1)

        self.assertIs(first(parent), shared)
        with self.assertRaisesRegex(ValueError, "fresh"):
            second(parent)
        with self.assertRaisesRegex(ValueError, "fresh"):
            parent.component("mlp")

        shared_block = torch.nn.Linear(8, 8)
        parent = GPTBuilder(self.config, GPTComponents(), lambda builder, index: shared_block)

        @use_components(norm="rms_norm")
        def first_block(builder):
            return builder.block(0)

        @use_components(attention="eager")
        def second_block(builder):
            return builder.block(1)

        self.assertIs(first_block(parent), shared_block)
        with self.assertRaisesRegex(ValueError, "fresh"):
            second_block(parent)

    def test_registry_names_are_resolved_at_construction_after_late_registration(self):
        from tierweave.modeling.gpt.components import register_component

        torch = self.torch

        @use_components(mlp="test_scoped_late_registration")
        def factory(builder):
            return build_sequential_gpt(builder)

        with self.assertRaisesRegex(ValueError, "Unknown GPT mlp"):
            build_gpt(self.config, model_factory=factory)

        @register_component("mlp", "test_scoped_late_registration")
        def late_mlp(config):
            return torch.nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        model = build_gpt(self.config, model_factory=factory)
        self.assertTrue(all(isinstance(block.mlp, torch.nn.Linear) for block in model.blocks))
        self.assertTrue(all(block.mlp._tierweave_component_info.name == "test_scoped_late_registration"
                            for block in model.blocks))


if __name__ == "__main__":
    unittest.main()
