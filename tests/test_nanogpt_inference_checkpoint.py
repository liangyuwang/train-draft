"""Synthetic RMSNorm checkpoint import and independent GPT equations."""
from copy import deepcopy
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

from examples.model.nanogpt import NanoGPTConfig, build_model
from examples.model.nanogpt.checkpoint import read_checkpoint


def reference_logits(checkpoint, tokens):
    """FP32 original-recipe logits for every position, without importing model code.

    Address synthetic source tensors directly, independently of the importer's
    parameter-name mapping.
    """
    import torch
    import torch.nn.functional as F

    arguments = checkpoint["model_args"]
    weights = {name.removeprefix("_orig_mod."): tensor for name, tensor in checkpoint["model"].items()}

    def linear(hidden, name):
        return F.linear(hidden, weights[name + ".weight"], weights.get(name + ".bias"))

    def norm(hidden, name):
        return hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + 1e-5) * weights[name + ".weight"]

    with torch.no_grad():
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = F.embedding(tokens, weights["transformer.wte.weight"]) + F.embedding(
            positions, weights["transformer.wpe.weight"])
        batch, length, width = hidden.shape
        for index in range(arguments["n_layer"]):
            prefix = f"transformer.h.{index}."
            q, k, v = linear(norm(hidden, prefix + "ln_1"), prefix + "attn.c_attn").split(width, dim=-1)
            q, k, v = (value.reshape(batch, length, arguments["n_head"], width // arguments["n_head"]).transpose(1, 2)
                       for value in (q, k, v))
            attended = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
            hidden = hidden + linear(attended.transpose(1, 2).contiguous().view(batch, length, width),
                                     prefix + "attn.c_proj")
            hidden = hidden + linear(F.gelu(linear(norm(hidden, prefix + "ln_2"), prefix + "mlp.c_fc")),
                                     prefix + "mlp.c_proj")
        return linear(norm(hidden, "transformer.ln_f"), "lm_head")


def _checkpoint(torch, *, bias=False, compiled=True):
    """Build a small source-format checkpoint without using TierWeave's model."""
    args = dict(n_layer=2, n_head=2, n_embd=8, block_size=16,
                bias=bias, vocab_size=19, dropout=0.2)
    state = {
        "transformer.wte.weight": torch.randn(19, 8) * .02,
        "transformer.wpe.weight": torch.randn(16, 8) * .02,
        "transformer.ln_f.weight": torch.ones(8),
    }
    state["lm_head.weight"] = state["transformer.wte.weight"]
    for index in range(2):
        prefix = f"transformer.h.{index}."
        state[prefix + "ln_1.weight"] = torch.ones(8)
        state[prefix + "ln_2.weight"] = torch.ones(8)
        for name, shape in (("attn.c_attn", (24, 8)), ("attn.c_proj", (8, 8)),
                            ("mlp.c_fc", (32, 8)), ("mlp.c_proj", (8, 32))):
            state[prefix + name + ".weight"] = torch.randn(shape) * .02
            if bias:
                state[prefix + name + ".bias"] = torch.randn(shape[0]) * .01
    return {"model": {(('_orig_mod.' if compiled else '') + key): tensor for key, tensor in state.items()},
            "model_args": args}


class _NotAWeightCheckpoint:
    pass


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class NanoGPTInferenceCheckpointTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "model.pt"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(91)
            self.checkpoint = _checkpoint(torch)

    def read(self, checkpoint, **kwargs):
        self.torch.save(checkpoint, self.path)
        return read_checkpoint(self.path, **kwargs)

    def test_shared_json_model_configuration_matches_embedded_metadata(self):
        expected = NanoGPTConfig(**self.checkpoint["model_args"])
        path = Path(self.directory.name) / "model.json"
        path.write_text(json.dumps(asdict(expected)))
        loaded = NanoGPTConfig.from_json(path)
        config, values = self.read(self.checkpoint, model_config=loaded)
        embedded_config, embedded_values = read_checkpoint(self.path)
        self.assertEqual(config, expected)
        self.assertEqual(config, embedded_config)
        self.assertEqual(values.keys(), embedded_values.keys())
        for name in values:
            self.torch.testing.assert_close(values[name], embedded_values[name], rtol=0, atol=0)

    def test_canonical_moe_weights_require_consistent_explicit_geometry(self):
        config = NanoGPTConfig(vocab_size=13, block_size=4, n_layer=1, n_head=2, n_embd=8,
                               tie_weights=False, num_experts=4, top_k=2)
        weights = {name: p.detach() for name, p in build_model(config).named_parameters()}
        saved, loaded = self.read(weights, model_config=config)
        self.assertEqual(saved, config)
        self.assertEqual(loaded.keys(), weights.keys())
        for name, value in weights.items():
            self.torch.testing.assert_close(loaded[name], value, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "Canonical checkpoint keys"):
            self.read(weights, model_config=replace(config, tie_weights=True))
        key = "blocks.0.mlp.experts.1.down.weight"
        with self.assertRaisesRegex(ValueError, "Invalid canonical weight"):
            self.read({**weights, key: weights[key][:1]}, model_config=config)

    def test_explicit_configuration_mismatch_precedes_parameter_conversion(self):
        expected = NanoGPTConfig(**self.checkpoint["model_args"])
        # All of these can leave tensor shapes unchanged while changing the
        # computation or alias contract. Config validation must precede mapping.
        for name, value in (("n_head", 1), ("norm_eps", 1e-6), ("tie_weights", False), ("dropout", 0.0)):
            with self.subTest(field=name):
                checkpoint = {**self.checkpoint, "model": {}}
                with self.assertRaisesRegex(ValueError, f"configuration differs.*{name}"):
                    self.read(checkpoint, model_config=replace(expected, **{name: value}))

    def test_inference_clis_reject_config_conflicts_before_constructing_model(self):
        from examples.inference import generate, serve

        self.torch.save(self.checkpoint, self.path)
        config_path = Path(self.directory.name) / "model.json"
        config = NanoGPTConfig(**self.checkpoint["model_args"], norm_eps=1e-6)
        config_path.write_text(json.dumps(asdict(config)))
        for entry in (generate, serve):
            with self.subTest(entry=entry.__name__), \
                    patch("sys.argv", [entry.__name__, "--checkpoint", str(self.path),
                                       "--model-config", str(config_path)]), \
                    patch("examples.inference.parallel.build_model") as generate_model, \
                    patch("examples.model.nanogpt.build_model") as shared_model:
                with self.assertRaisesRegex(ValueError, "configuration differs.*norm_eps"):
                    entry.main()
                generate_model.assert_not_called()
                shared_model.assert_not_called()

    def test_logits_match_original_key_equations_with_optional_bias_and_compile_prefix(self):
        from examples.inference.generate import make_engine

        torch = self.torch
        tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 2, 1]])
        for bias in (False, True):
            for compiled in (False, True):
                with self.subTest(bias=bias, compiled=compiled):
                    checkpoint = _checkpoint(torch, bias=bias, compiled=compiled)
                    before = torch.random.get_rng_state()
                    config, values = self.read(checkpoint)
                    torch.testing.assert_close(torch.random.get_rng_state(), before, rtol=0, atol=0)
                    model = build_model(config).eval()
                    self.assertFalse(any(module.training for module in model.modules()))
                    self.assertIs(model.embedding.token.weight, model.head.projection.weight)
                    self.assertEqual(values.keys(), dict(model.named_parameters()).keys())
                    self.assertNotIn("head.projection.weight", values)
                    with make_engine(model, weight_values=values) as engine:
                        for name in ("a", "b"):
                            engine.create(name)
                        actual = engine.prefill(("a", "b"), tokens)
                    torch.testing.assert_close(actual, reference_logits(checkpoint, tokens), rtol=2e-5, atol=2e-6)

    def test_imported_model_cached_chunks_and_decode_match_reference_with_trimmed_vocabulary(self):
        from examples.inference.generate import make_engine

        torch = self.torch
        config, values = self.read(self.checkpoint)
        model = build_model(config).eval()
        original = model.embedding.token.weight
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        source_before = {name: value.clone() for name, value in self.checkpoint["model"].items()}
        values_before = {name: value.clone() for name, value in values.items()}
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3, 2, 1]])
        expected = reference_logits(self.checkpoint, tokens)[..., :11]
        with make_engine(model, weight_values=values, page_size=2, num_pages=16,
                         max_batch_size=2, output_vocab_size=11) as engine:
            for name in ("a", "b"):
                engine.create(name)
            outputs = [engine.prefill(("a", "b"), tokens[:, :3]),
                       engine.prefill(("a", "b"), tokens[:, 3:7])]
            outputs.extend(engine.decode(("a", "b"), tokens[:, index:index + 1]) for index in (7, 8))
            actual = torch.cat(outputs, dim=1)
            self.assertEqual(tuple(actual.shape), (2, 9, 11))
            self.assertEqual(engine.limits.vocab_size, 11)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
            self.assertEqual([engine.cached_length(name) for name in ("a", "b")], [9, 9])
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                engine.decode(("a",), torch.tensor([[11]]))
            self.assertEqual(engine.cached_length("a"), 9)
        self.assertIs(model.embedding.token.weight, original)
        self.assertIs(model.head.projection.weight, original)
        for name, value in model.named_parameters():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        for name, value in self.checkpoint["model"].items():
            torch.testing.assert_close(value, source_before[name], rtol=0, atol=0)
        for name, value in values.items():
            torch.testing.assert_close(value, values_before[name], rtol=0, atol=0)

    def test_compile_prefix_collision_is_rejected(self):
        checkpoint = deepcopy(self.checkpoint)
        checkpoint["model"]["transformer.wte.weight"] = checkpoint["model"]["_orig_mod.transformer.wte.weight"]
        with self.assertRaisesRegex(ValueError, "collision"):
            self.read(checkpoint)

    def test_missing_unknown_and_layernorm_bias_keys_are_rejected(self):
        for mutation in ("missing", "unknown", "layernorm"):
            with self.subTest(mutation=mutation):
                checkpoint = deepcopy(self.checkpoint)
                state = checkpoint["model"]
                if mutation == "missing":
                    del state["_orig_mod.transformer.ln_f.weight"]
                elif mutation == "unknown":
                    state["_orig_mod.other.weight"] = state.pop("_orig_mod.transformer.ln_f.weight")
                else:
                    state["_orig_mod.transformer.h.0.ln_1.bias"] = self.torch.zeros(8)
                with self.assertRaisesRegex(ValueError, "keys"):
                    self.read(checkpoint)

    def test_shape_dtype_and_tied_weight_mismatch_are_rejected(self):
        for mutation in ("shape", "dtype", "tied"):
            with self.subTest(mutation=mutation):
                checkpoint = deepcopy(self.checkpoint)
                state = checkpoint["model"]
                if mutation == "shape":
                    state["_orig_mod.transformer.h.0.attn.c_attn.weight"] = self.torch.zeros(8, 24)
                elif mutation == "dtype":
                    state["_orig_mod.transformer.h.0.attn.c_attn.weight"] = state[
                        "_orig_mod.transformer.h.0.attn.c_attn.weight"].half()
                else:
                    state["_orig_mod.lm_head.weight"] = state["_orig_mod.lm_head.weight"] + .1
                with self.assertRaisesRegex(ValueError, "float32|tied-weight"):
                    self.read(checkpoint)

    def test_incomplete_or_unsupported_checkpoint_configuration_is_rejected(self):
        for mutation in ("missing_root", "unknown_root", "missing_arg", "unknown_arg", "geometry"):
            with self.subTest(mutation=mutation):
                checkpoint = deepcopy(self.checkpoint)
                if mutation == "missing_root":
                    del checkpoint["model_args"]
                elif mutation == "unknown_root":
                    checkpoint["optimizer"] = {}
                elif mutation == "missing_arg":
                    del checkpoint["model_args"]["n_head"]
                elif mutation == "unknown_arg":
                    checkpoint["model_args"]["norm_kind"] = "layernorm"
                else:
                    checkpoint["model_args"]["n_embd"] = 9
                with self.assertRaises(ValueError):
                    self.read(checkpoint)

    def test_unsafe_pickle_objects_have_no_unrestricted_loading_fallback(self):
        with self.assertRaises(pickle.UnpicklingError):
            self.read(_NotAWeightCheckpoint())


if __name__ == "__main__":
    unittest.main()
