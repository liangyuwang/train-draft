"""Caller-owned absolute positions preserve the common embedding computation."""
from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class EmbeddingPositionTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.modeling.gpt import GPTConfig
        from tierweave.modeling.gpt.components.embedding import learned_embedding

        self.torch = torch
        self.factory = learned_embedding
        self.config = GPTConfig(vocab_size=19, max_seq_len=8, num_layers=1,
                                hidden_size=8, num_heads=2)
        torch.manual_seed(116)

    def test_default_preserves_initialization_state_dict_dropout_and_gradients(self):
        torch, config = self.torch, replace(self.config, dropout=0.25)
        torch.manual_seed(38)
        module = self.factory(config)
        initialization_rng = torch.get_rng_state()
        torch.manual_seed(38)
        token = torch.nn.Embedding(config.vocab_size, config.hidden_size)
        position = torch.nn.Embedding(config.max_seq_len, config.hidden_size)
        dropout = torch.nn.Dropout(config.dropout)
        self.assertTrue(torch.equal(initialization_rng, torch.get_rng_state()))
        self.assertEqual(tuple(module.state_dict()), ("token.weight", "position.weight"))
        torch.testing.assert_close(module.token.weight, token.weight, rtol=0, atol=0)
        torch.testing.assert_close(module.position.weight, position.weight, rtol=0, atol=0)
        tokens = torch.tensor([[1, 2, 2, 4], [5, 1, 3, 2]])
        torch.manual_seed(72)
        actual = module(tokens)
        output_rng = torch.get_rng_state()
        torch.manual_seed(72)
        expected = dropout(token(tokens) + position(torch.arange(tokens.shape[1])))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(output_rng, torch.get_rng_state()))
        actual.square().sum().backward()
        expected.square().sum().backward()
        torch.testing.assert_close(module.token.weight.grad, token.weight.grad, rtol=0, atol=0)
        torch.testing.assert_close(module.position.weight.grad, position.weight.grad, rtol=0, atol=0)

    def test_unequal_local_slices_match_full_sequence_outputs_and_summed_gradients(self):
        from tierweave.core import get_parameter_sharding

        torch = self.torch
        full = self.factory(self.config)
        tokens = torch.tensor([[1, 2, 2, 4, 1, 3, 2], [5, 1, 3, 2, 6, 1, 6]])
        expected = full(tokens)
        dy = torch.randn_like(expected)
        expected.backward(dy)
        replicas, outputs = [], []
        with patch("torch.distributed.get_rank", side_effect=AssertionError("Unexpected group lookup")):
            for start, end in ((0, 2), (2, 7)):
                local = self.factory(self.config, position_offset=start)
                local.load_state_dict(full.state_dict())
                self.assertIsNone(get_parameter_sharding(local))
                output = local(tokens[:, start:end])
                output.backward(dy[:, start:end])
                replicas.append(local)
                outputs.append(output)
        torch.testing.assert_close(torch.cat(outputs, dim=1), expected, rtol=0, atol=0)
        for name, weight in full.named_parameters():
            combined = sum(dict(replica.named_parameters())[name].grad for replica in replicas)
            torch.testing.assert_close(combined, weight.grad)

    def test_explicit_position_ids_override_offset_and_preserve_repeated_position_gradients(self):
        torch = self.torch
        tokens = torch.tensor([[1, 2, 3], [3, 2, 1]])
        for ids in (torch.tensor([7, 2, 2], dtype=torch.int32),
                    torch.tensor([[7, 2, 2], [1, 4, 1]], dtype=torch.int64)):
            with self.subTest(shape=tuple(ids.shape), dtype=ids.dtype):
                module = self.factory(self.config, position_offset=8)
                reference = self.factory(self.config)
                reference.load_state_dict(module.state_dict())
                output = module(tokens, position_ids=ids)
                expected = reference.token(tokens) + reference.position(ids.to(torch.int64))
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                dy = torch.randn_like(output)
                output.backward(dy)
                expected.backward(dy)
                for actual, want in zip(module.parameters(), reference.parameters()):
                    torch.testing.assert_close(actual.grad, want.grad, rtol=0, atol=0)

    def test_invalid_offsets_tokens_and_position_ids_fail(self):
        torch = self.torch
        for offset in (-1, True, 1.0, "1", None):
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "nonnegative integer"):
                self.factory(self.config, position_offset=offset)
        module = self.factory(self.config, position_offset=6)
        with self.assertRaisesRegex(ValueError, "position_offset \\+ sequence"):
            module(torch.zeros((1, 3), dtype=torch.int64))
        for tokens in (torch.zeros(3, dtype=torch.int64), torch.zeros((1, 0), dtype=torch.int64),
                       torch.zeros((0, 2), dtype=torch.int64), torch.zeros((1, 9), dtype=torch.int64)):
            with self.subTest(shape=tuple(tokens.shape)), self.assertRaisesRegex(ValueError, "tokens must"):
                module(tokens)
        with self.assertRaisesRegex(TypeError, "token IDs"):
            module(torch.zeros((1, 2)))
        tokens = torch.zeros((2, 2), dtype=torch.int64)
        for ids, error, message in (
            ([0, 1], TypeError, "integer tensor"),
            (torch.tensor([0., 1.]), TypeError, "int32 or int64"),
            (torch.tensor([[0, 1]]), ValueError, "shape"),
            (torch.tensor([0, 1, 2]), ValueError, "shape"),
            (torch.empty((2,), device="meta", dtype=torch.int64), ValueError, "same device"),
        ):
            with self.subTest(ids=ids), self.assertRaisesRegex(error, message):
                module(tokens, position_ids=ids)
        for ids in (torch.tensor([-1, 0]), torch.tensor([0, self.config.max_seq_len])):
            with self.subTest(ids=ids), self.assertRaises(IndexError):
                module(tokens, position_ids=ids)

    def test_position_offset_is_guarded_by_prepared_adapter(self):
        from tierweave.training.adapters.functional import FunctionalBlock

        module = self.factory(self.config, position_offset=2)
        block = FunctionalBlock(module, {name: name for name, _ in module.named_parameters()})
        block.check_execution_contracts()
        module.position_offset = 3
        with self.assertRaisesRegex(RuntimeError, "Forward RNG attribute changed"):
            block.check_execution_contracts()


if __name__ == "__main__":
    unittest.main()
