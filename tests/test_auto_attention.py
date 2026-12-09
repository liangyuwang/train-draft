"""Automatic cached attention consumes prepared capabilities, without probing."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest import mock

from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt
from tierweave.modeling.gpt.components import auto_attention, sdpa_attention


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
class AutoAttentionTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        torch.manual_seed(149)
        self.config = GPTConfig(vocab_size=19, max_seq_len=8, num_layers=1,
                                hidden_size=8, num_heads=2, intermediate_size=16)

    def state(self, module, hidden, *, integrated=None):
        torch = self.torch
        state = SimpleNamespace(spec=module.cache_spec("attention"), dtype=hidden.dtype,
                                device=hidden.device,
                                positions=torch.arange(hidden.shape[1])[None, :].expand(hidden.shape[:2]))
        values = []

        def append(key, value):
            values[:] = key, value

        def read():
            return *values, torch.ones(hidden.shape[:2], dtype=torch.bool)

        def attention(query, key, value):
            return torch.nn.functional.scaled_dot_product_attention(
                query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
                is_causal=True).transpose(1, 2)

        state.append, state.read = mock.Mock(side_effect=append), mock.Mock(side_effect=read)
        state.attention = mock.Mock(side_effect=attention)
        if integrated is not None:
            state.supports_attention = integrated
        return state

    def test_default_training_is_identical_to_explicit_sdpa_including_rng_and_gradients(self):
        from dataclasses import replace

        torch = self.torch
        self.assertEqual(GPTComponents().attention, "auto")
        config = replace(self.config, dropout=0.2)
        model = build_gpt(config)
        baseline = build_gpt(config, GPTComponents(attention="sdpa"))
        baseline.load_state_dict(model.state_dict())
        self.assertEqual(model.blocks[0].attention.cache_backend, "auto")
        tokens = torch.randint(config.vocab_size, (2, 4))
        rng = torch.get_rng_state()
        actual = model(tokens)
        after = torch.get_rng_state()
        torch.set_rng_state(rng)
        expected = baseline(tokens)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), after, rtol=0, atol=0)
        actual.square().sum().backward()
        expected.square().sum().backward()
        for (name, left), (other, right) in zip(model.named_parameters(), baseline.named_parameters()):
            self.assertEqual(name, other)
            torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)

    def test_cached_capability_is_selected_before_append_and_fixed_sdpa_ignores_it(self):
        torch = self.torch
        module, baseline = auto_attention(self.config).eval(), sdpa_attention(self.config).eval()
        baseline.load_state_dict(module.state_dict())
        hidden = torch.randn(2, 3, self.config.hidden_size)
        with torch.no_grad():
            expected = baseline(hidden)
            for capability in (None, False, True):
                with self.subTest(capability=capability):
                    state = self.state(module, hidden, integrated=capability)
                    actual = module(hidden, positions=state.positions, cache=state)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertEqual(state.attention.call_count, int(capability is True))
                    self.assertEqual(state.append.call_count, int(capability is not True))
                    self.assertEqual(state.read.call_count, int(capability is not True))
            state = self.state(baseline, hidden, integrated=True)
            baseline(hidden, positions=state.positions, cache=state)
            state.attention.assert_not_called()
            state.append.assert_called_once()

    def test_integrated_failure_propagates_without_retry_or_extra_cache_write(self):
        torch = self.torch
        module = auto_attention(self.config).eval()
        hidden = torch.randn(1, 2, self.config.hidden_size)
        state = self.state(module, hidden, integrated=True)
        state.attention.side_effect = RuntimeError("native execution failed")
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "native execution failed"):
            module(hidden, positions=state.positions, cache=state)
        state.attention.assert_called_once()
        state.append.assert_not_called()
        state.read.assert_not_called()

    def test_paged_capability_comes_from_live_state_binding(self):
        from tierweave.inference.state.cache import PagedKVCache

        spec = auto_attention(self.config).cache_spec("attention")
        for available in (False, True):
            with self.subTest(available=available):
                backend = SimpleNamespace(prepare_cache=mock.Mock(), run=mock.Mock(), close=mock.Mock())
                cache = PagedKVCache((spec,), num_pages=2, page_size=2, max_seq_len=4,
                                     dtype=self.torch.float32, device="cpu",
                                     backends={spec.key: backend} if available else {})
                try:
                    cache.create("one")
                    reservation = cache.reserve(("one",), 1)
                    state = reservation.views("decode")[spec.key]
                    self.assertEqual(state.supports_attention, available)
                    reservation.rollback()
                    with self.assertRaises(RuntimeError):
                        _ = state.supports_attention
                finally:
                    cache.close()


if __name__ == "__main__":
    unittest.main()
