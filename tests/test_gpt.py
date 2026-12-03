"""Reference GPT semantics and its functional training boundary."""
from dataclasses import replace
import importlib.util
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt, register_component


ROOT = Path(__file__).resolve().parents[1]


class GPTConfigurationTests(unittest.TestCase):
    def test_bound_component_factories_resolve_without_registration_or_execution(self):
        from functools import partial
        from tierweave.core import GroupSpec
        from tierweave.modeling.gpt import build_context_parallel_attention
        from tierweave.modeling.gpt.components import resolve_components

        first, second = GroupSpec("first", "module", (0, 1)), GroupSpec("second", "module", (0, 1))
        first_handle, second_handle = object(), object()
        left = partial(build_context_parallel_attention, group=first, process_group=first_handle)
        right = partial(build_context_parallel_attention, group=second, process_group=second_handle)
        self.assertIs(resolve_components(GPTComponents(attention=left))["attention"], left)
        self.assertIs(resolve_components(GPTComponents(attention=right))["attention"], right)
        self.assertIs(left.keywords["group"], first)
        self.assertIs(right.keywords["group"], second)
        self.assertIs(left.keywords["process_group"], first_handle)
        self.assertIs(right.keywords["process_group"], second_handle)
        with self.assertRaises(ValueError):
            resolve_components(GPTComponents(attention="first"))
        for invalid in (None, 0, [], {}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                GPTComponents(mlp=invalid)

    def test_invalid_dimensions_and_numerical_options_are_rejected(self):
        for field in ("vocab_size", "max_seq_len", "num_layers", "hidden_size", "num_heads",
                      "intermediate_size"):
            for value in (0, -1, True, 1.5):
                with self.subTest(field=field, value=value), self.assertRaises((TypeError, ValueError)):
                    GPTConfig(**{"vocab_size": 19, field: value})
        for options in ({"hidden_size": 10, "num_heads": 3}, {"dropout": -0.1},
                        {"dropout": 1.0}, {"dropout": float("nan")}, {"dropout": True},
                        {"norm_eps": 0.0}, {"norm_eps": float("inf")}, {"norm_eps": False},
                        {"bias": 1}):
            with self.subTest(options=options), self.assertRaises((TypeError, ValueError)):
                GPTConfig(vocab_size=19, **options)

    def test_registration_preserves_factory_and_rejects_duplicate(self):
        def factory(config):
            return config

        decorator = register_component("mlp", "test_configuration_factory")
        self.assertIs(decorator(factory), factory)
        with self.assertRaises(ValueError):
            register_component("mlp", "test_configuration_factory")(factory)
        with self.assertRaises((TypeError, ValueError)):
            register_component("not_a_component", "test_invalid_kind")(factory)
        with self.assertRaises((TypeError, ValueError)):
            register_component("mlp", "test_non_callable")(None)

    def test_model_metadata_does_not_import_torch_or_execution_systems(self):
        source = """
            import sys

            class ForbiddenImports:
                def find_spec(self, fullname, path=None, target=None):
                    for prefix in ('torch', 'tierweave.training', 'tierweave.runtime'):
                        if fullname == prefix or fullname.startswith(prefix + '.'):
                            raise AssertionError('Model metadata imported ' + fullname)

            sys.meta_path.insert(0, ForbiddenImports())
            from functools import partial
            from tierweave.core import GroupSpec
            from tierweave.modeling.gpt import (
                GPTConfig, GPTComponents, build_gpt, register_component,
                build_context_parallel_attention, build_expert_parallel_moe,
            )
            from tierweave.modeling.gpt.components import resolve_components
            config = GPTConfig(vocab_size=19, hidden_size=8, num_heads=2)
            components = GPTComponents(attention='eager')
            assert config.vocab_size == 19 and components.attention == 'eager'

            group = GroupSpec('cp', 'module', (0, 1))
            bound = partial(build_context_parallel_attention, group=group, process_group=None)
            selected = GPTComponents(attention=bound)
            assert resolve_components(selected)['attention'] is bound
            assert callable(build_expert_parallel_moe)

            @register_component('mlp', 'isolated_test_factory')
            def factory(config):
                raise AssertionError('Registration must not execute the factory')

            try:
                build_gpt(config, components=GPTComponents(attention='unregistered_attention'))
            except ValueError:
                pass
            else:
                raise AssertionError('Unknown component was accepted')
            assert 'torch' not in sys.modules
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed; no dependencies are downloaded")
class GPTNumericsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        previous_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

    def setUp(self):
        import torch

        self.torch = torch
        torch.manual_seed(619)
        self.config = GPTConfig(vocab_size=19, max_seq_len=8, num_layers=2,
                                hidden_size=8, num_heads=2, intermediate_size=16)

    def test_default_gpt_uses_rmsnorm_at_every_normalization_boundary(self):
        torch = self.torch
        self.assertEqual(GPTComponents().norm, "rms_norm")
        model = build_gpt(self.config)
        norms = [model.head.norm]
        for block in model.blocks:
            norms.extend((block.attention_norm, block.mlp_norm))
        hidden = torch.arange(1, self.config.hidden_size + 1, dtype=torch.float32).reshape(1, 1, -1)
        expected = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + self.config.norm_eps)
        for index, norm in enumerate(norms):
            with self.subTest(boundary=index):
                self.assertEqual(norm._tierweave_component_info.name, "rms_norm")
                self.assertEqual(set(dict(norm.named_parameters())), {"weight"})
                torch.testing.assert_close(norm(hidden), expected)

    def test_future_tokens_do_not_change_prefix_logits(self):
        torch = self.torch
        model = build_gpt(self.config).eval()
        tokens = torch.randint(self.config.vocab_size, (2, 6))
        changed = tokens.clone()
        changed[:, 3:] = (changed[:, 3:] + 1) % self.config.vocab_size
        with torch.no_grad():
            logits = model(tokens)
            modified = model(changed)
            prefix = model(tokens[:, :3])
        self.assertEqual(tuple(logits.shape), (2, 6, self.config.vocab_size))
        torch.testing.assert_close(logits[:, :3], modified[:, :3])
        torch.testing.assert_close(logits[:, :3], prefix)
        self.assertFalse(torch.allclose(logits[:, 3:], modified[:, 3:]))
        self.assertEqual(list(model.named_buffers()), [])

    def test_eager_attention_matches_sdpa_forward_and_gradients(self):
        torch = self.torch
        sdpa = build_gpt(self.config, components=GPTComponents(attention="sdpa"))
        eager = build_gpt(self.config, components=GPTComponents(attention="eager"))
        eager.load_state_dict(sdpa.state_dict(), strict=True)
        tokens = torch.randint(self.config.vocab_size, (2, 5))
        left, right = sdpa(tokens), eager(tokens)
        torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-6)
        cotangent = torch.randn_like(left)
        (left * cotangent).sum().backward()
        (right * cotangent).sum().backward()
        for name, parameter in sdpa.named_parameters():
            with self.subTest(parameter=name):
                torch.testing.assert_close(parameter.grad, dict(eager.named_parameters())[name].grad,
                                           rtol=2e-4, atol=2e-5)

    def test_registered_factory_replaces_each_mlp_at_construction(self):
        torch = self.torch
        created = []

        @register_component("mlp", "test_identity_mlp")
        def identity_mlp(config):
            self.assertEqual(config, self.config)
            module = torch.nn.Identity()
            created.append(module)
            return module

        model = build_gpt(self.config, components=GPTComponents(mlp="test_identity_mlp"))
        self.assertEqual(len(created), self.config.num_layers)
        for block, module in zip(model.blocks, created):
            self.assertIs(block.mlp, module)
        model(torch.ones(1, 3, dtype=torch.long)).sum().backward()
        self.assertIsNotNone(model.embedding.token.weight.grad)

    def test_alternate_norm_and_mlp_have_finite_gradients_without_buffers(self):
        torch = self.torch
        model = build_gpt(self.config, components=GPTComponents(norm="rms_norm", mlp="swiglu"))
        logits = model(torch.randint(self.config.vocab_size, (2, 4)))
        logits.square().mean().backward()
        self.assertEqual(list(model.named_buffers()), [])
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_training_partition_preserves_parameter_keys_and_gradients(self):
        from tierweave.training.adapters import gpt_invocations

        torch = self.torch
        whole = build_gpt(self.config)
        split = build_gpt(self.config)
        split.load_state_dict(whole.state_dict())
        calls = gpt_invocations(split)
        self.assertEqual(tuple(call.id for call in calls), ("embedding", "blocks.0", "blocks.1", "head"))
        keys = [key for call in calls for key in call.block.parameter_keys]
        self.assertEqual(set(keys), set(dict(split.named_parameters())))
        self.assertEqual(len(keys), len(set(keys)))
        tokens = torch.randint(self.config.vocab_size, (2, 4))
        expected, actual = whole(tokens), tokens
        for call in calls:
            actual = call.block.module(actual)
        torch.testing.assert_close(actual, expected)
        cotangent = torch.randn_like(expected)
        (actual * cotangent).sum().backward()
        (expected * cotangent).sum().backward()
        for name, parameter in whole.named_parameters():
            torch.testing.assert_close(parameter.grad, dict(split.named_parameters())[name].grad)

    def test_training_adapter_rejects_buffers_frozen_and_cross_block_tied_parameters(self):
        from tierweave.training.adapters import gpt_invocations

        model = build_gpt(self.config)
        model.register_buffer("test_buffer", self.torch.zeros(1))
        with self.assertRaisesRegex(ValueError, "buffer-free"):
            gpt_invocations(model)

        model = build_gpt(self.config)
        model.embedding.token.weight.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "trainable"):
            gpt_invocations(model)

        model = build_gpt(self.config)
        model.head.projection.weight = model.embedding.token.weight
        with self.assertRaisesRegex(ValueError, "tied across"):
            gpt_invocations(model)

    def test_dropout_training_replays_gradients_and_preserves_outer_rng(self):
        from tierweave.runtime import Executor, Residency, TorchBackend
        from tierweave.training import Microbatch, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine
        from tierweave.training.adapters import gpt_invocations

        torch = self.torch
        config = replace(self.config, dropout=0.25)
        tokens = torch.randint(config.vocab_size, (2, 5))
        batch = Microbatch(tokens[:, :-1], tokens[:, 1:])
        loss_scale = 1 / batch.target.numel()

        def loss(logits, target):
            return torch.nn.functional.cross_entropy(logits.reshape(-1, config.vocab_size),
                                                     target.reshape(-1), reduction="sum")

        for activation_policy in ("retain", "recompute"):
            with self.subTest(activation_policy=activation_policy):
                reference = build_gpt(config)
                blueprint = build_gpt(config)
                blueprint.load_state_dict(reference.state_dict())
                store = ParameterStore("cpu", max_pinned_bytes=1 << 20)
                self.addCleanup(store.close)
                for name, parameter in blueprint.named_parameters():
                    store.register(ParameterSpec(name, residency=Residency.STREAMED,
                                                 optimizer=OptimizerConfig(kind="adamw"), dtype="float32"),
                                   parameter.detach().clone())
                calls = gpt_invocations(blueprint, activation_policy=activation_policy)
                blueprint.to("meta")
                with TorchBackend("cpu", cpu_workers=2) as backend:
                    engine = TrainingEngine(store, calls, Executor(backend))
                    torch.manual_seed(773)
                    initial_rng = torch.get_rng_state()
                    expected_loss = loss(reference(batch.input), batch.target) * loss_scale
                    expected_loss.backward()
                    expected_rng = torch.get_rng_state()
                    torch.set_rng_state(initial_rng)
                    result = engine.train_step([batch], loss, loss_scale=loss_scale)
                    self.assertAlmostEqual(result.local_loss, expected_loss.item(), places=5)
                    self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
                    for name, parameter in reference.named_parameters():
                        torch.testing.assert_close(store.gradient(name), parameter.grad,
                                                   rtol=2e-4, atol=2e-6)
                    self.assertEqual(store.pool.used_bytes, 0)

    def test_functional_training_matches_two_pytorch_adamw_updates(self):
        from tierweave.runtime import Executor, Residency, TorchBackend
        from tierweave.training import Microbatch, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine
        from tierweave.training.adapters import gpt_invocations

        torch = self.torch
        config = replace(self.config, bias=False)
        optimizer_config = OptimizerConfig(kind="adamw", lr=0.001, weight_decay=0.02)
        tokens = [torch.randint(config.vocab_size, (2, 5)) for _ in range(2)]
        batches = [Microbatch(value[:, :-1], value[:, 1:]) for value in tokens]
        loss_scale = 1 / sum(batch.target.numel() for batch in batches)

        def loss(logits, target):
            return torch.nn.functional.cross_entropy(logits.reshape(-1, config.vocab_size),
                                                     target.reshape(-1), reduction="sum")

        for activation_policy in ("retain", "recompute"):
            for residency in (Residency.RESIDENT, Residency.STREAMED):
                with self.subTest(activation_policy=activation_policy, residency=residency):
                    reference = build_gpt(config)
                    blueprint = build_gpt(config)
                    blueprint.load_state_dict(reference.state_dict())
                    store = ParameterStore("cpu", max_pinned_bytes=1 << 20)
                    self.addCleanup(store.close)
                    for name, parameter in blueprint.named_parameters():
                        store.register(ParameterSpec(name, residency=residency, optimizer=optimizer_config,
                                                     dtype="float32"), parameter.detach().clone())
                    calls = gpt_invocations(blueprint, activation_policy=activation_policy)
                    blueprint.to("meta")
                    optimizer = torch.optim.AdamW(reference.parameters(), lr=optimizer_config.lr,
                        betas=(optimizer_config.beta1, optimizer_config.beta2), eps=optimizer_config.eps,
                        weight_decay=optimizer_config.weight_decay)
                    with TorchBackend("cpu", cpu_workers=2) as backend:
                        engine = TrainingEngine(store, calls, Executor(backend))
                        for step in (1, 2):
                            optimizer.zero_grad(set_to_none=True)
                            expected_loss = 0.0
                            for batch in batches:
                                value = loss(reference(batch.input), batch.target) * loss_scale
                                expected_loss += value.detach().item()
                                value.backward()
                            optimizer.step()
                            result = engine.train_step(batches, loss, loss_scale=loss_scale)
                            self.assertEqual(result.version, step)
                            self.assertAlmostEqual(result.local_loss, expected_loss, places=5)
                            for name, parameter in reference.named_parameters():
                                torch.testing.assert_close(store.entries[name].master, parameter,
                                                           rtol=2e-5, atol=2e-6)
                            self.assertEqual(store.pool.used_bytes, 0)
                            self.assertTrue(all(entry.active_leases == 0 for entry in store.entries.values()))


if __name__ == "__main__":
    unittest.main()
