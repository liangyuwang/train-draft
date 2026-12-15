"""nanoGPT structure and independent equations, including the tied output table."""
from dataclasses import replace
import importlib.util
import math
import unittest

from examples.model.nanogpt import NanoGPTConfig, build_model
from tierweave.modeling.gpt.components.ffn import build_local_moe


class NanoGPTConfigurationTests(unittest.TestCase):
    def test_local_expert_configuration_is_checked_before_construction(self):
        config = NanoGPTConfig().to_gpt_config()
        for count, top_k in ((True, 1), (0, 1), (2, 3), (2, False)):
            with self.subTest(count=count, top_k=top_k), self.assertRaises(ValueError):
                build_local_moe(config, num_experts=count, top_k=top_k)

    def test_dimensions_and_flags_are_validated(self):
        config = NanoGPTConfig(vocab_size=19, block_size=8, n_layer=2, n_head=2, n_embd=8)
        self.assertEqual(config.to_gpt_config().intermediate_size, 32)
        for changes in ({"vocab_size": 0}, {"block_size": True}, {"n_layer": 0},
                        {"n_head": 3}, {"n_embd": 0}, {"dropout": float("nan")},
                        {"dropout": 1.0}, {"bias": 1}, {"tie_weights": 1}, {"norm_eps": 0},
                        {"num_experts": -1}, {"num_experts": True}, {"num_experts": 2, "top_k": 3}, {"top_k": 2}):
            with self.subTest(changes=changes), self.assertRaises((ValueError, TypeError)):
                replace(config, **changes)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
class NanoGPTModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def setUp(self):
        import torch
        self.torch = torch
        torch.manual_seed(101)
        self.config = NanoGPTConfig(vocab_size=19, block_size=8, n_layer=2, n_head=2, n_embd=8)

    def test_local_experts_use_the_model_routing_and_independent_weights(self):
        config = replace(self.config, num_experts=3, top_k=2)
        mlp = build_model(config).blocks[0].mlp
        local = build_local_moe(config.to_gpt_config(), num_experts=3, top_k=2)
        local.load_state_dict(mlp.state_dict())
        inputs = self.torch.randn(2, 3, config.n_embd)
        self.torch.testing.assert_close(local(inputs), mlp(inputs), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "fresh module"):
            build_local_moe(config.to_gpt_config(), num_experts=2, top_k=1,
                            expert_factory=lambda _: mlp.experts["0"])

    def reference(self, config, parameters, tokens):
        """Plain equations use separate Q/K/V slices and an explicit causal mask."""
        torch = self.torch
        import torch.nn.functional as F

        def linear(hidden, prefix):
            return F.linear(hidden, parameters[prefix + ".weight"], parameters.get(prefix + ".bias"))

        def normalize(hidden, prefix):
            value = hidden.float()
            return (value / (value.square().mean(dim=-1, keepdim=True) + config.norm_eps).sqrt()).to(hidden.dtype) * parameters[prefix + ".weight"]

        positions = torch.arange(tokens.shape[1])
        hidden = F.embedding(tokens, parameters["embedding.token.weight"]) + F.embedding(positions, parameters["embedding.position.weight"])
        batch, length, _ = hidden.shape
        for index in range(config.n_layer):
            prefix = f"blocks.{index}"
            normalized = normalize(hidden, prefix + ".attention_norm")
            q, k, v = linear(normalized, prefix + ".attention.qkv").chunk(3, dim=-1)
            q, k, v = (value.reshape(batch, length, config.n_head, config.n_embd // config.n_head).transpose(1, 2)
                       for value in (q, k, v))
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(config.n_embd // config.n_head)
            scores = scores.masked_fill(torch.ones(length, length, dtype=torch.bool).triu(1), float("-inf"))
            context = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(batch, length, config.n_embd)
            hidden = hidden + linear(context, prefix + ".attention.projection")
            normalized = normalize(hidden, prefix + ".mlp_norm")
            hidden = hidden + linear(F.gelu(linear(normalized, prefix + ".mlp.up")), prefix + ".mlp.down")
        hidden = normalize(hidden, "head.norm")
        weight = parameters["embedding.token.weight"] if config.tie_weights else parameters["head.projection.weight"]
        return F.linear(hidden, weight)

    def test_forward_and_gradients_match_independent_equations(self):
        torch = self.torch
        tokens = torch.tensor([[1, 2, 4, 3], [3, 1, 7, 2]])
        for bias in (False, True):
            for tied in (False, True):
                with self.subTest(bias=bias, tied=tied):
                    config = replace(self.config, bias=bias, tie_weights=tied)
                    model = build_model(config)
                    parameters = {name: parameter.detach().clone().requires_grad_()
                                  for name, parameter in model.named_parameters()}
                    actual = model(tokens)
                    expected = self.reference(config, parameters, tokens)
                    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
                    cotangent = torch.randn_like(actual)
                    (actual * cotangent).sum().backward()
                    (expected * cotangent).sum().backward()
                    for name, parameter in model.named_parameters():
                        torch.testing.assert_close(parameter.grad, parameters[name].grad, rtol=4e-5, atol=3e-6)

    def test_structure_aliases_and_rmsnorm_are_explicit(self):
        torch = self.torch
        model = build_model(self.config)
        self.assertIs(model.config, self.config)
        self.assertIs(model.embedding.token.weight, model.head.projection.weight)
        self.assertEqual([name for name, _ in model.execution_blocks()], ["embedding", "blocks.0", "blocks.1", "head"])
        self.assertEqual(model.blocks[0].mlp.up.out_features, 4 * self.config.n_embd)
        self.assertEqual(model.head.projection.bias, None)
        self.assertFalse(any(isinstance(module, torch.nn.LayerNorm) for module in model.modules()))
        self.assertEqual(model.blocks[0].attention_norm._tierweave_component_info.name, "rms_norm")
        # RMSNorm keeps a constant nonzero signal; LayerNorm would center it.
        constant = torch.full((2, 3, self.config.n_embd), 2.0)
        self.assertTrue(torch.all(model.head.norm(constant) > .99))
        tokens = torch.tensor([[1, 2, 3]])
        hidden = tokens
        for _, block in model.execution_blocks():
            hidden = block(hidden)
        torch.testing.assert_close(hidden, model(tokens))
        model.to("meta")
        model.tie_weights()
        self.assertIs(model.embedding.token.weight, model.head.projection.weight)

    def test_future_tokens_do_not_change_prefix_and_sequence_bounds_hold(self):
        torch = self.torch
        model = build_model(self.config).eval()
        tokens = torch.tensor([[1, 2, 3, 4, 5]])
        changed = tokens.clone()
        changed[:, 3:] = torch.tensor([7, 8])
        torch.testing.assert_close(model(tokens)[:, :3], model(changed)[:, :3], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "sequence"):
            model(torch.ones(1, self.config.block_size + 1, dtype=torch.long))

    def test_initialization_scales_residual_projections_and_keeps_norm_scales(self):
        torch = self.torch
        config = replace(self.config, vocab_size=257, n_layer=4, n_embd=128, n_head=4, bias=True)
        model = build_model(config)
        residual_std = .02 / math.sqrt(2 * config.n_layer)
        for block in model.blocks:
            for weight in (block.attention.projection.weight, block.mlp.down.weight):
                self.assertAlmostEqual(float(weight.std()), residual_std, delta=residual_std * .04)
            self.assertAlmostEqual(float(block.attention.qkv.weight.std()), .02, delta=.0008)
            torch.testing.assert_close(block.attention_norm.weight, torch.ones(config.n_embd), rtol=0, atol=0)
        self.assertAlmostEqual(float(model.embedding.token.weight.std()), .02, delta=.0008)
        for module in model.modules():
            if isinstance(module, torch.nn.Linear) and module.bias is not None:
                torch.testing.assert_close(module.bias, torch.zeros_like(module.bias), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
