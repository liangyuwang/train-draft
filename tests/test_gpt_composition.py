"""Open model/block assembly without changing the functional training boundary."""
from dataclasses import replace
import importlib.util
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt


class GPTCompositionMetadataTests(unittest.TestCase):
    def test_layer_choices_must_cover_the_model(self):
        config = GPTConfig(vocab_size=19, num_layers=2)
        for choices in ((), (GPTComponents(),), (GPTComponents(), object()), "invalid"):
            with self.subTest(choices=choices), self.assertRaises((TypeError, ValueError)):
                build_gpt(config, layer_components=choices)

    def test_composition_api_is_lazy(self):
        source = """
            import sys

            class ForbiddenImports:
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] == 'torch' or fullname.startswith(
                            ('tierweave.training', 'tierweave.runtime')):
                        raise AssertionError(fullname)

            sys.meta_path.insert(0, ForbiddenImports())
            from tierweave.modeling.gpt import (
                GPTBuilder, GPTComponents, GPTConfig, build_gpt,
                build_sequential_gpt, build_transformer_block,
            )
            assert callable(build_sequential_gpt) and callable(build_transformer_block)
            try:
                build_gpt(GPTConfig(vocab_size=19, num_layers=2),
                          layer_components=(GPTComponents(),))
            except (TypeError, ValueError):
                pass
            else:
                raise AssertionError('Invalid layer count was accepted')
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class GPTCompositionNumericsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        previous_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

    def setUp(self):
        import torch

        self.torch = torch
        torch.manual_seed(197)
        self.config = GPTConfig(vocab_size=19, max_seq_len=8, num_layers=2,
                                hidden_size=8, num_heads=2, intermediate_size=16)

    def test_callable_choices_keep_per_layer_and_per_model_bindings_local(self):
        from functools import partial

        torch = self.torch
        owners = (object(), object())
        constructed = []

        def linear_mlp(config, *, owner, scale):
            module = torch.nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            with torch.no_grad():
                module.weight.copy_(torch.eye(config.hidden_size) * scale)
            module.owner = owner
            constructed.append(module)
            return module

        choices = tuple(GPTComponents(mlp=partial(linear_mlp, owner=owner, scale=index + 1))
                        for index, owner in enumerate(owners))
        mixed = build_gpt(self.config, layer_components=choices)
        right = build_gpt(self.config, choices[1])
        left = build_gpt(self.config, choices[0])
        self.assertEqual(len({id(module) for module in constructed}), 6)
        for index, block in enumerate(mixed.blocks):
            self.assertIs(block.mlp.owner, owners[index])
            torch.testing.assert_close(block.mlp.weight, torch.eye(self.config.hidden_size) * (index + 1))
        for model, owner in ((left, owners[0]), (right, owners[1])):
            self.assertTrue(all(block.mlp.owner is owner for block in model.blocks))
        output = mixed(torch.randint(self.config.vocab_size, (2, 4)))
        output.square().mean().backward()
        self.assertTrue(all(block.mlp.weight.grad is not None for block in mixed.blocks))
        # No global entry or default selection was overwritten by any binding.
        default = build_gpt(self.config)
        self.assertIsInstance(default.blocks[0].mlp.activation, torch.nn.GELU)

    def test_callable_factories_still_require_fresh_modules(self):
        shared = self.torch.nn.Identity()
        with self.assertRaisesRegex(ValueError, "fresh"):
            build_gpt(self.config, GPTComponents(mlp=lambda config: shared))
        with self.assertRaisesRegex(TypeError, "nn.Module"):
            build_gpt(self.config, GPTComponents(mlp=lambda config: config))

    def test_custom_blocks_receive_layer_choices_and_keep_gradients(self):
        from collections import OrderedDict
        from tierweave.modeling.gpt import build_transformer_block

        torch = self.torch
        constructed = []
        choices = (GPTComponents(), GPTComponents(mlp="swiglu", norm="torch_rms_norm"))

        def block_factory(builder, index):
            constructed.append((index, builder.layer_components[index]))
            return torch.nn.Sequential(OrderedDict((
                ("body", build_transformer_block(builder, index)),
                ("extra", torch.nn.Linear(builder.config.hidden_size, builder.config.hidden_size, bias=False)),
            )))

        model = build_gpt(self.config, block_factory=block_factory, layer_components=choices)
        self.assertEqual(constructed, list(enumerate(choices)))
        self.assertIsInstance(model.blocks[0].body.mlp.activation, torch.nn.GELU)
        self.assertTrue(hasattr(model.blocks[1].body.mlp, "gate"))
        self.assertEqual(model.blocks[0].body.attention_norm._tierweave_component_info.name, "rms_norm")
        self.assertIsInstance(model.blocks[1].body.attention_norm, torch.nn.RMSNorm)
        self.assertEqual(model.head.norm._tierweave_component_info.name, "rms_norm")
        logits = model(torch.randint(self.config.vocab_size, (2, 4)))
        self.assertEqual(tuple(logits.shape), (2, 4, self.config.vocab_size))
        logits.square().sum().backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def make_cross_layer_model(self):
        """A shared differentiable activation is not a sequential GPT partition."""
        from collections import OrderedDict

        torch = self.torch

        def model_factory(builder):
            class CrossLayerModel(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    # Familiar attribute names must not cause the adapter to
                    # infer a sequential execution order for a custom model.
                    self.embedding = builder.component("embedding")
                    self.blocks = torch.nn.ModuleList(builder.block(index)
                                                      for index in range(builder.config.num_layers))
                    self.head = torch.nn.Sequential(OrderedDict((
                        ("norm", builder.component("norm")),
                        ("projection", builder.component("head")),
                    )))

                def forward(self, tokens):
                    memory = self.embedding(tokens)
                    hidden = self.blocks[0](memory)
                    hidden = self.blocks[1](hidden + memory)
                    return self.head(hidden)

            return CrossLayerModel()

        return build_gpt(self.config, model_factory=model_factory)

    def test_custom_model_shared_activation_trains_as_one_explicit_boundary(self):
        from tierweave.runtime import Executor, Residency, TorchBackend
        from tierweave.training import Microbatch, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine
        from tierweave.training.adapters import gpt_invocations

        torch = self.torch
        # Key-projection bias has a mathematically zero gradient under softmax;
        # AdamW can amplify backend rounding of that zero. Keep the update
        # comparison focused on the shared-activation composition.
        self.config = replace(self.config, bias=False)
        optimizer_config = OptimizerConfig(kind="adamw", lr=0.001, weight_decay=0.02)
        tokens = torch.randint(self.config.vocab_size, (2, 5))
        batch = Microbatch(tokens[:, :-1], tokens[:, 1:])

        def loss(logits, target):
            return torch.nn.functional.cross_entropy(logits.reshape(-1, self.config.vocab_size),
                                                     target.reshape(-1), reduction="sum")

        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy):
                reference = self.make_cross_layer_model()
                blueprint = self.make_cross_layer_model()
                blueprint.load_state_dict(reference.state_dict())
                calls = gpt_invocations(blueprint, activation_policy=policy)
                self.assertEqual(tuple(call.id for call in calls), ("model",))
                self.assertEqual(calls[0].block.parameter_names,
                                 {name: name for name, _ in blueprint.named_parameters()})
                store = ParameterStore("cpu", max_pinned_bytes=1 << 20)
                self.addCleanup(store.close)
                for name, parameter in blueprint.named_parameters():
                    store.register(ParameterSpec(name, residency=Residency.STREAMED,
                                                 optimizer=optimizer_config, dtype="float32"),
                                   parameter.detach().clone())
                blueprint.to("meta")
                optimizer = torch.optim.AdamW(reference.parameters(), lr=optimizer_config.lr,
                    betas=(optimizer_config.beta1, optimizer_config.beta2), eps=optimizer_config.eps,
                    weight_decay=optimizer_config.weight_decay)
                with TorchBackend("cpu", cpu_workers=2) as backend:
                    engine = TrainingEngine(store, calls, Executor(backend))
                    for _ in range(2):
                        optimizer.zero_grad(set_to_none=True)
                        expected = loss(reference(batch.input), batch.target) / batch.target.numel()
                        expected.backward()
                        expected_gradients = {name: parameter.grad.clone()
                                              for name, parameter in reference.named_parameters()}
                        optimizer.step()
                        actual = engine.train_step([batch], loss, loss_scale=1 / batch.target.numel())
                        self.assertAlmostEqual(actual.local_loss, expected.item(), places=5)
                        for name, parameter in reference.named_parameters():
                            torch.testing.assert_close(store.gradient(name), expected_gradients[name])
                            torch.testing.assert_close(store.entries[name].master, parameter,
                                                       rtol=2e-5, atol=2e-6)
                        self.assertEqual(store.pool.used_bytes, 0)

    def test_custom_partition_and_invocation_factory_keep_parameter_identity(self):
        from collections import OrderedDict
        from tierweave.training import Invocation
        from tierweave.training.adapters import FunctionalBlock, gpt_invocations

        torch = self.torch

        def model_factory(builder):
            class NamedChain(torch.nn.Sequential):
                def execution_blocks(self):
                    return tuple(self.named_children())

            return NamedChain(OrderedDict((
                ("input_stage", builder.component("embedding")),
                ("body", torch.nn.Sequential(*(builder.block(i) for i in range(builder.config.num_layers)))),
                ("output_stage", torch.nn.Sequential(builder.component("norm"), builder.component("head"))),
            )))

        model = build_gpt(self.config, model_factory=model_factory)
        observed = []

        def invocation_factory(id, module, names, *, activation_policy):
            observed.append((id, module, dict(names), activation_policy))
            return Invocation(id, FunctionalBlock(module, names, activation_policy=activation_policy),
                              activation_bytes=123)

        calls = gpt_invocations(model, activation_policy="retain", invocation_factory=invocation_factory)
        self.assertEqual(tuple(call.id for call in calls), ("input_stage", "body", "output_stage"))
        self.assertEqual(tuple(entry[0] for entry in observed), tuple(call.id for call in calls))
        self.assertTrue(all(entry[3] == "retain" for entry in observed))
        self.assertTrue(all(call.activation_bytes == 123 for call in calls))
        expected_parameters = dict(model.named_parameters())
        covered = {}
        for _, module, names, _ in observed:
            for name, parameter in module.named_parameters():
                covered[names[name]] = parameter
        self.assertEqual(set(covered), set(expected_parameters))
        self.assertTrue(all(covered[name] is parameter for name, parameter in expected_parameters.items()))
        tokens = torch.randint(self.config.vocab_size, (2, 4))
        output = tokens
        for call in calls:
            output = call.block.module(output)
        torch.testing.assert_close(output, model(tokens))

    def test_partition_rejects_omitted_overlapping_and_mismatched_modules(self):
        from tierweave.training.adapters import gpt_invocations

        torch = self.torch
        model = torch.nn.Sequential(torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)),
                                    torch.nn.Linear(8, 8))
        declarations = {
            "omitted": (("0", model[0]),),
            "overlapping": (("0", model[0]), ("0.0", model[0][0]), ("1", model[1])),
            "mismatched": (("0", model[1]), ("1", model[0])),
        }
        for label, parts in declarations.items():
            with self.subTest(partition=label), self.assertRaises(ValueError):
                model.execution_blocks = lambda: parts
                gpt_invocations(model)

    def test_invocation_hook_rejects_changed_identity_policy_and_keys(self):
        from tierweave.training import Invocation
        from tierweave.training.adapters import FunctionalBlock, gpt_invocations

        model = self.torch.nn.Linear(8, 8)
        for field in ("id", "activation_policy", "keys"):
            def invocation_factory(id, module, names, *, activation_policy):
                if field == "id":
                    id = "different"
                elif field == "activation_policy":
                    activation_policy = "retain"
                else:
                    names = {name: "changed." + key for name, key in names.items()}
                return Invocation(id, FunctionalBlock(module, names, activation_policy=activation_policy))

            with self.subTest(field=field), self.assertRaises(ValueError):
                gpt_invocations(model, invocation_factory=invocation_factory)

    def test_invocation_hook_preserves_parallel_contract_metadata(self):
        from types import SimpleNamespace
        from tierweave.core import FusedOpContract
        from tierweave.training import BlockCommunication, Invocation
        from tierweave.training.adapters import gpt_invocations

        communication = BlockCommunication(
            forward=FusedOpContract("test.module.forward.v1", "module/ep", "whole-parameters;float32"),
            backward=FusedOpContract("test.module.backward.v1", "module/ep", "whole-parameters;float32"),
            forward_resources={"test/module": 1}, backward_resources={"test/module": 1},
        )

        def invocation_factory(id, module, names, *, activation_policy):
            # Metadata-only adapter: this test does not launch a collective or
            # claim that a FunctionalBlock implements distributed completion.
            adapter = SimpleNamespace(parameter_keys=tuple(dict.fromkeys(names.values())),
                                      activation_policy=activation_policy)
            return Invocation(id, adapter, communication=communication)

        model = self.torch.nn.Linear(8, 8)
        call, = gpt_invocations(model, invocation_factory=invocation_factory)
        self.assertIs(call.communication, communication)
        self.assertIs(call.plan.communication, communication)
        self.assertEqual(call.plan.contract("forward").group, "module/ep")
        self.assertEqual(call.plan.communication.backward_resources, {"test/module": 1})

    def test_component_child_extraction_does_not_retain_discarded_modules(self):
        import gc
        import weakref

        discarded = []

        def block_factory(builder, index):
            attention = builder.component("attention", layer_index=index)
            discarded.append((weakref.ref(attention), weakref.ref(attention.qkv)))
            return attention.projection

        config = replace(self.config, num_layers=8)
        model = build_gpt(config, block_factory=block_factory)
        gc.collect()
        self.assertEqual(len(model.blocks), config.num_layers)
        self.assertTrue(all(parent() is None and qkv() is None for parent, qkv in discarded))
        logits = model(self.torch.ones(1, 3, dtype=self.torch.long))
        logits.square().sum().backward()
        self.assertTrue(all(block.weight.grad is not None for block in model.blocks))


if __name__ == "__main__":
    unittest.main()
