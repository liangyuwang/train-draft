"""Model computation accepts explicit state protocols, independent of inference."""
import importlib.util
from copy import deepcopy
import unittest
from unittest import mock

from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt, use_components


class DenseAttentionState:
    """An application-owned, non-paged state with no TierWeave implementation base."""

    def __init__(self, spec, positions, histories, rows):
        import torch

        self.spec, self.positions = spec, positions
        self.dtype, self.device = torch.float32, positions.device
        self.histories, self.rows = histories, rows

    def append(self, key, value):
        import torch

        for index, row in enumerate(self.rows):
            old = self.histories[row]
            self.histories[row] = ((key[index], value[index]) if old is None else
                                   tuple(torch.cat((previous, current[index]))
                                         for previous, current in zip(old, (key, value))))

    def read(self):
        import torch

        lengths = [self.histories[row][0].shape[0] for row in self.rows]
        shape = (len(self.rows), max(lengths), self.spec.num_heads, self.spec.head_dim)
        keys, values = (torch.zeros(shape, dtype=self.dtype, device=self.device) for _ in range(2))
        valid = torch.zeros(shape[:2], dtype=torch.bool, device=self.device)
        for index, row in enumerate(self.rows):
            key, value = self.histories[row]
            keys[index, :len(key)], values[index, :len(value)] = key, value
            valid[index, :len(key)] = True
        return keys, values, valid

    def attention(self, query, key, value):
        import torch
        from torch.nn import functional as F

        self.append(key, value)
        keys, values, valid = self.read()
        allowed = valid[:, None, None, :] & (torch.arange(keys.shape[1])[None, None, None, :]
                                            <= self.positions[:, None, :, None])
        return F.scaled_dot_product_attention(query.transpose(1, 2), keys.transpose(1, 2),
                                              values.transpose(1, 2), attn_mask=allowed).transpose(1, 2)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
class ModelingCacheTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        torch.manual_seed(42)
        self.config = GPTConfig(vocab_size=23, max_seq_len=12, num_layers=2, num_heads=2,
                                hidden_size=8, intermediate_size=16)

    def storage(self, model, batch_size=1):
        return {spec.key: [None] * batch_size for spec in model.cache_specs()}

    def states(self, specs, storage, lengths, count, rows=None):
        positions = self.torch.tensor(lengths)[:, None] + self.torch.arange(count)
        rows = tuple(range(len(lengths))) if rows is None else rows
        return {spec.key: DenseAttentionState(spec, positions, storage[spec.key], rows) for spec in specs}

    def test_nonpaged_external_state_matches_chunked_prefill_and_decode(self):
        tokens = self.torch.randint(self.config.vocab_size, (1, 8))
        for attention in ("sdpa", "eager"):
            with self.subTest(attention=attention), self.torch.no_grad():
                model = build_gpt(self.config, GPTComponents(attention=attention)).eval()
                full, specs, storage = model(tokens), model.cache_specs(), self.storage(model)
                outputs = []
                for start, count in ((0, 3), (3, 2), (5, 1), (6, 1), (7, 1)):
                    states = self.states(specs, storage, (start,), count)
                    state = next(iter(states.values()))
                    self.assertFalse(any(hasattr(state, name) for name in ("batch", "workspace", "validate")))
                    outputs.append(model(tokens[:, start:start + count], positions=state.positions, cache=states))
                self.torch.testing.assert_close(self.torch.cat(outputs, dim=1), full, rtol=2e-5, atol=2e-6)
                fresh = self.states(specs, self.storage(model), (0,), tokens.shape[1])
                self.torch.testing.assert_close(model(tokens, positions=next(iter(fresh.values())).positions,
                                                      cache=fresh), full, rtol=2e-5, atol=2e-6)

    def test_batch_with_different_history_lengths(self):
        tokens = self.torch.randint(self.config.vocab_size, (2, 6))
        for attention in ("sdpa", "eager"):
            with self.subTest(attention=attention), self.torch.no_grad():
                model = build_gpt(self.config, GPTComponents(attention=attention)).eval()
                storage, specs, lengths = self.storage(model, 2), model.cache_specs(), (2, 4)
                for row, count in enumerate(lengths):
                    states = self.states(specs, storage, (0,), count, rows=(row,))
                    model(tokens[row:row + 1, :count], positions=next(iter(states.values())).positions, cache=states)
                states = self.states(specs, storage, lengths, 1)
                next_tokens = self.torch.stack([tokens[row, length:length + 1] for row, length in enumerate(lengths)])
                actual = model(next_tokens, positions=next(iter(states.values())).positions, cache=states)
                expected = self.torch.cat([model(tokens[row:row + 1, :length + 1])[:, -1:]
                                           for row, length in enumerate(lengths)])
                self.torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)

    def test_cached_calls_require_eval_no_grad_and_matching_explicit_positions(self):
        model = build_gpt(self.config)
        states = self.states(model.cache_specs(), self.storage(model), (0,), 2)
        positions = next(iter(states.values())).positions
        tokens = self.torch.ones((1, 2), dtype=self.torch.long)
        with self.torch.no_grad(), self.assertRaisesRegex(RuntimeError, "eval"):
            model(tokens, positions=positions, cache=states)
        model.eval()
        with self.assertRaisesRegex(RuntimeError, "no_grad"):
            model(tokens, positions=positions, cache=states)
        with self.torch.no_grad():
            with self.assertRaisesRegex(ValueError, "explicit positions"):
                model(tokens, cache=states)
            with self.assertRaisesRegex(ValueError, "positions"):
                model(tokens, positions=positions + 1, cache=states)
            with self.assertRaisesRegex(ValueError, "exactly"):
                model(tokens, positions=positions, cache={})
            model(tokens, positions=positions.clone(), cache=states)

    def test_warm_static_calls_do_not_rebuild_state_schema(self):
        from tierweave.modeling.gpt.components.attention import softmax

        model = build_gpt(self.config).eval()
        specs, storage = model.cache_specs(), self.storage(model)
        tokens = self.torch.tensor([[1, 2, 3]])
        with self.torch.no_grad():
            states = self.states(specs, storage, (0,), 2)
            model(tokens[:, :2], positions=next(iter(states.values())).positions, cache=states)
            states = self.states(specs, storage, (2,), 1)
            with mock.patch.object(model, "_collect_cache_specs", side_effect=AssertionError("schema discovery")), \
                    mock.patch.object(softmax, "KVCacheSpec", side_effect=AssertionError("schema construction")):
                actual = model(tokens[:, 2:], positions=next(iter(states.values())).positions, cache=states)
            self.torch.testing.assert_close(actual, model(tokens)[:, -1:], rtol=2e-5, atol=2e-6)
        model.blocks[0].cache_key = "different"
        with self.assertRaisesRegex(RuntimeError, "declaration changed"):
            model.cache_specs()

    def test_dynamic_custom_declarations_retain_validation(self):
        from tierweave.modeling.gpt.components.attention.softmax import sdpa_attention

        calls = []

        def factory(config):
            module = sdpa_attention(config)
            module.cache_spec_static = False
            original = module.cache_spec

            def dynamic(key):
                calls.append(key)
                return original(key)

            module.cache_spec = dynamic
            return module

        model = build_gpt(self.config, GPTComponents(attention=factory)).eval()
        specs, storage = model.cache_specs(), self.storage(model)
        states = self.states(specs, storage, (0,), 2)
        before = len(calls)
        with self.torch.no_grad():
            model(self.torch.tensor([[1, 2]]), positions=next(iter(states.values())).positions, cache=states)
        self.assertGreater(len(calls), before)

    def test_static_declarations_reject_methods_bound_to_another_instance(self):
        model = build_gpt(self.config).eval()
        block = model.blocks[0]
        for owner, name in ((block, "cache_specs"), (block.attention, "cache_spec")):
            with self.subTest(name=name), mock.patch.object(owner, name, getattr(deepcopy(owner), name)):
                with self.assertRaisesRegex(RuntimeError, "Static block cache"):
                    model.cache_specs()

    def test_deepcopy_preserves_static_guards_without_parameter_aliases(self):
        model = build_gpt(self.config).eval()
        copied = deepcopy(model)
        names = tuple(name for name, _ in copied.named_parameters(remove_duplicate=False))
        self.assertFalse(any("_cache_" in name for name in names))
        self.assertEqual(names, tuple(name for name, _ in model.named_parameters(remove_duplicate=False)))
        tokens = self.torch.tensor([[1, 2, 3]])
        states = self.states(copied.cache_specs(), self.storage(copied), (0,), 3)
        with self.torch.no_grad():
            actual = copied(tokens, positions=next(iter(states.values())).positions, cache=states)
            self.torch.testing.assert_close(actual, model(tokens), rtol=2e-5, atol=2e-6)

    def test_train_only_composition_and_explicit_positions_without_cache(self):
        from tierweave.modeling.gpt.model import build_sequential_gpt

        model = build_gpt(self.config, GPTComponents(attention="gated_delta"))
        with self.assertRaisesRegex(ValueError, "explicit KV"):
            model.cache_specs()
        model(self.torch.ones((1, 2), dtype=self.torch.long)).sum().backward()
        model = build_gpt(self.config, model_factory=use_components(attention="eager")(build_sequential_gpt)).eval()
        tokens = self.torch.ones((1, 3), dtype=self.torch.long)
        with self.torch.no_grad():
            self.torch.testing.assert_close(model(tokens, positions=self.torch.arange(3)), model(tokens), rtol=0, atol=0)

    def test_kernel_component_consumes_explicit_capability_without_loading_backend(self):
        model = build_gpt(self.config, GPTComponents(attention="flashinfer")).eval()
        reference = build_gpt(self.config).eval()
        reference.load_state_dict(model.state_dict())
        self.assertEqual(model.blocks[0].attention.cache_backend, "flashinfer")
        tokens = self.torch.tensor([[1, 2, 3]])
        states = self.states(model.cache_specs(), self.storage(model), (0,), 3)
        with self.torch.no_grad():
            actual = model(tokens, positions=next(iter(states.values())).positions, cache=states)
            self.torch.testing.assert_close(actual, reference(tokens), rtol=2e-5, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
