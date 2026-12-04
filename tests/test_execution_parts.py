"""Explicit execution views preserve model ownership and functional replay."""
from dataclasses import replace
from functools import partial
import importlib.util
import unittest

from tierweave.modeling.gpt import (
    ExecutionPart, GPTConfig, build_gpt, build_sequential_gpt,
)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class ExecutionPartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def setUp(self):
        import torch

        self.torch = torch
        torch.manual_seed(713)
        self.config = GPTConfig(vocab_size=19, max_seq_len=8, num_layers=2,
                                hidden_size=8, num_heads=2, intermediate_size=16)

    def split_model(self, config=None, **kwargs):
        return build_gpt(config or self.config,
                         model_factory=partial(build_sequential_gpt, split_blocks=True), **kwargs)

    def test_split_preserves_original_paths_identity_and_forward(self):
        from tierweave.training.adapters import gpt_invocations

        torch = self.torch
        reference = build_gpt(self.config)
        split = self.split_model()
        split.load_state_dict(reference.state_dict(), strict=True)
        original_parameters = dict(split.named_parameters(remove_duplicate=False))
        original_state_keys = tuple(split.state_dict())
        calls = gpt_invocations(split)
        self.assertEqual(tuple(call.id for call in calls), (
            "embedding", "blocks.0.attention", "blocks.0.ffn",
            "blocks.1.attention", "blocks.1.ffn", "head",
        ))
        self.assertEqual(tuple(split.state_dict()), original_state_keys)
        self.assertEqual(tuple(split.state_dict()), tuple(reference.state_dict()))
        covered = {}
        for call in calls:
            for name, parameter in call.block.module.named_parameters(remove_duplicate=False):
                key = call.block.parameter_names[name]
                self.assertIs(parameter, original_parameters[key])
                covered[key] = parameter
        self.assertEqual(set(covered), set(original_parameters))
        tokens = torch.randint(self.config.vocab_size, (2, 5))
        actual = tokens
        for call in calls:
            actual = call.block.module(actual)
        expected = reference(tokens)
        torch.testing.assert_close(actual, expected)
        cotangent = torch.randn_like(expected)
        (actual * cotangent).sum().backward()
        (expected * cotangent).sum().backward()
        for name, parameter in reference.named_parameters():
            torch.testing.assert_close(original_parameters[name].grad, parameter.grad)

    def test_shared_dropout_replays_training_and_eval_with_both_policies(self):
        from tierweave.runtime import Executor, Residency, TorchBackend
        from tierweave.training import Microbatch, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine
        from tierweave.training.adapters import gpt_invocations

        torch = self.torch
        config = replace(self.config, dropout=0.3)
        tokens = torch.randint(config.vocab_size, (2, 5))
        batch = Microbatch(tokens[:, :-1], tokens[:, 1:])

        def loss(logits, target):
            return torch.nn.functional.cross_entropy(logits.reshape(-1, config.vocab_size),
                                                     target.reshape(-1), reduction="sum")

        for policy in ("retain", "recompute"):
            for training in (True, False):
                with self.subTest(policy=policy, training=training):
                    reference = build_gpt(config).train(training)
                    blueprint = self.split_model(config)
                    blueprint.load_state_dict(reference.state_dict())
                    calls = gpt_invocations(blueprint, activation_policy=policy)
                    # Mode changes after adapting reach the original shared children.
                    blueprint.train(training)
                    for index, block in enumerate(blueprint.blocks):
                        for call in calls[1 + 2 * index:3 + 2 * index]:
                            self.assertIs(call.block.module.residual_dropout, block.residual_dropout)
                            self.assertEqual(call.block.module.residual_dropout.training, training)
                    store = ParameterStore("cpu", max_pinned_bytes=1 << 20)
                    self.addCleanup(store.close)
                    for name, parameter in blueprint.named_parameters():
                        store.register(ParameterSpec(name, residency=Residency.STREAMED,
                                                     optimizer=OptimizerConfig(kind="adamw"), dtype="float32"),
                                       parameter.detach().clone())
                    blueprint.to("meta")
                    with TorchBackend("cpu", cpu_workers=2) as backend:
                        engine = TrainingEngine(store, calls, Executor(backend))
                        torch.manual_seed(509)
                        initial_rng = torch.get_rng_state()
                        expected = loss(reference(batch.input), batch.target) / batch.target.numel()
                        expected.backward()
                        expected_rng = torch.get_rng_state()
                        torch.set_rng_state(initial_rng)
                        actual = engine.train_step([batch], loss, loss_scale=1 / batch.target.numel())
                        self.assertAlmostEqual(actual.local_loss, expected.item(), places=5)
                        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
                        for name, parameter in reference.named_parameters():
                            torch.testing.assert_close(store.gradient(name), parameter.grad,
                                                       rtol=2e-4, atol=2e-6)
                        self.assertEqual(store.pool.used_bytes, 0)

    def test_views_keep_dropout_metadata_and_registered_topology_guards(self):
        from tierweave.training.adapters import gpt_invocations

        for mutation in ("dropout", "topology", "forward"):
            with self.subTest(mutation=mutation):
                model = self.split_model()
                call = gpt_invocations(model)[1]
                call.block.check_execution_contracts()
                if mutation == "dropout":
                    model.blocks[0].residual_dropout.p = 0.5
                elif mutation == "topology":
                    call.block.module.norm = self.torch.nn.Identity()
                else:
                    call.block.module.forward = lambda hidden: hidden
                with self.assertRaisesRegex(RuntimeError, "changed"):
                    call.block.check_execution_contracts()

    def test_explicit_paths_reject_missing_aliases_and_wrong_original_identity(self):
        from tierweave.training.adapters import gpt_invocations

        torch = self.torch
        model = torch.nn.Linear(4, 4, bias=False)
        model.alias = model.weight
        view = torch.nn.Linear(4, 4, bias=False)
        view.weight = model.weight
        view.alias = model.weight
        for paths in ({"weight": "weight"}, {"weight": "weight", "alias": "weight"},
                      {"weight": "missing", "alias": "alias"}):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                model.execution_blocks = lambda: (ExecutionPart("view", view, paths),)
                gpt_invocations(model)
        model.execution_blocks = lambda: (
            ExecutionPart("view", view, {"weight": "weight", "alias": "alias"}),
        )
        call, = gpt_invocations(model)
        self.assertEqual(call.block.parameter_names, {"weight": "weight", "alias": "weight"})
        view.weight = torch.nn.Parameter(model.weight.detach().clone())
        with self.assertRaisesRegex(ValueError, "original model parameter paths"):
            gpt_invocations(model)

    def test_explicit_views_reject_shared_parameters_and_buffers(self):
        from tierweave.training.adapters import gpt_invocations

        torch = self.torch
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        model[1].weight = model[0].weight
        model.execution_blocks = lambda: tuple(
            ExecutionPart(str(index), module,
                          {name: f"{index}.{name}" for name, _ in module.named_parameters()})
            for index, module in enumerate(model)
        )
        with self.assertRaisesRegex(ValueError, "tied across"):
            gpt_invocations(model)

        model = self.split_model()
        model.blocks[0].residual_dropout.register_buffer("state", torch.zeros(1))
        # Even a custom adapter cannot put one mutable buffered module in two units.
        with self.assertRaisesRegex(ValueError, "overlapping"):
            gpt_invocations(model, invocation_factory=lambda *args, **kwargs: None)

    def test_view_only_collectives_still_require_parallel_adapter(self):
        from tierweave.training.adapters import gpt_invocations

        model = self.torch.nn.Linear(4, 4)
        view = self.torch.nn.Sequential(model)
        view.parallel_group = "view/group"
        model.execution_blocks = lambda: (
            ExecutionPart("view", view, {"0.weight": "weight", "0.bias": "bias"}),
        )
        with self.assertRaisesRegex(ValueError, "cannot hide collectives"):
            gpt_invocations(model)

    def test_split_requires_explicit_matching_block_declaration(self):
        from tierweave.training.adapters import gpt_invocations

        model = self.split_model(block_factory=lambda builder, index: self.torch.nn.Identity())
        with self.assertRaisesRegex(ValueError, "execution_parts"):
            gpt_invocations(model)
        for hook in ("forward", "backward"):
            with self.subTest(hook=hook):
                model = self.split_model()
                if hook == "forward":
                    model.blocks[0].register_forward_hook(lambda module, args, result: result * 2)
                else:
                    model.blocks[0].register_full_backward_hook(lambda module, inputs, outputs: None)
                with self.assertRaisesRegex(ValueError, "customized block forward"):
                    gpt_invocations(model)


if __name__ == "__main__":
    unittest.main()
