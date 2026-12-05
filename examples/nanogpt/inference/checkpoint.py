"""Read RMSNorm nanoGPT checkpoint geometry and canonical computation weights.

The input contains only ``model`` and ``model_args``. It uses learned positions,
RMSNorm with epsilon 1e-5, exact GELU, optional linear biases and tied embeddings.
This is not a general loader for LayerNorm-based nanoGPT checkpoints: untagged
weights cannot identify normalization mathematics, so callers must know the
checkpoint's recipe. No downloaded model code or unrestricted pickle is executed.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from os import PathLike
from typing import Any

from ..model import NanoGPTConfig


def read_checkpoint(path: str | PathLike[str], *,
                    model_config: NanoGPTConfig | None = None) -> tuple[NanoGPTConfig, dict[str, Any]]:
    """Return validated geometry and unique CPU FP32 parameters for a WeightStore.

    A single torch.compile ``_orig_mod.`` prefix is removed from source names;
    collisions are rejected before conversion. The tied output head is represented
    only by ``embedding.token.weight``. No model is constructed or mutated here;
    template construction, WeightStore loading and tokenization belong to callers.
    An explicit model configuration must match every checkpoint configuration
    field; it never overrides the checkpoint's computation or tensor geometry.
    """
    if model_config is not None and not isinstance(model_config, NanoGPTConfig):
        raise TypeError("model_config must be a NanoGPTConfig")
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping) or set(checkpoint) != {"model", "model_args"}:
        raise ValueError("Checkpoint must contain exactly model and model_args")
    arguments, original = checkpoint["model_args"], checkpoint["model"]
    required = {"n_layer", "n_head", "n_embd", "block_size", "bias", "vocab_size", "dropout"}
    if not isinstance(arguments, Mapping) or set(arguments) != required:
        raise ValueError("model_args must declare the complete RMSNorm nanoGPT geometry and dropout")
    config = NanoGPTConfig(**arguments, tie_weights=True, norm_eps=1e-5)
    if model_config is not None:
        mismatched = [field.name for field in fields(config)
                      if getattr(model_config, field.name) != getattr(config, field.name)]
        if mismatched:
            raise ValueError(f"Model configuration differs from checkpoint: {', '.join(mismatched)}")
    if not isinstance(original, Mapping):
        raise TypeError("Checkpoint model must be a mapping of parameter names to tensors")
    weights = {}
    for name, tensor in original.items():
        if type(name) is not str:
            raise TypeError("Checkpoint parameter names must be strings")
        key = name.removeprefix("_orig_mod.")
        if key in weights:
            raise ValueError(f"Checkpoint parameter name collision after prefix removal: {key}")
        weights[key] = tensor
    # Bound metadata-driven mapping construction by actual checkpoint membership.
    if len(weights) != 4 + config.n_layer * (6 + 4 * int(config.bias)):
        raise ValueError("Checkpoint keys do not match the RMSNorm nanoGPT recipe")

    width = config.n_embd
    mapping = {
        "transformer.wte.weight": ("embedding.token.weight", (config.vocab_size, width)),
        "transformer.wpe.weight": ("embedding.position.weight", (config.block_size, width)),
        "transformer.ln_f.weight": ("head.norm.weight", (width,)),
        "lm_head.weight": ("head.projection.weight", (config.vocab_size, width)),
    }
    for index in range(config.n_layer):
        for source, target, shape in (
            ("ln_1", "attention_norm", (width,)),
            ("attn.c_attn", "attention.qkv", (3 * width, width)),
            ("attn.c_proj", "attention.projection", (width, width)),
            ("ln_2", "mlp_norm", (width,)),
            ("mlp.c_fc", "mlp.up", (4 * width, width)),
            ("mlp.c_proj", "mlp.down", (width, 4 * width)),
        ):
            source, target = f"transformer.h.{index}.{source}", f"blocks.{index}.{target}"
            mapping[source + ".weight"] = (target + ".weight", shape)
            if config.bias and len(shape) == 2:
                mapping[source + ".bias"] = (target + ".bias", (shape[0],))
    if weights.keys() != mapping.keys():
        missing, unexpected = sorted(mapping.keys() - weights.keys()), sorted(weights.keys() - mapping.keys())
        raise ValueError(f"Checkpoint keys differ from the RMSNorm recipe: missing={missing}, unexpected={unexpected}")
    for source, (_, shape) in mapping.items():
        tensor = weights[source]
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                or tensor.device.type != "cpu" or tensor.dtype != torch.float32 or tuple(tensor.shape) != shape):
            raise ValueError(f"Checkpoint parameter {source!r} must be a CPU float32 tensor of shape {shape}")
    if not torch.equal(weights["transformer.wte.weight"], weights["lm_head.weight"]):
        raise ValueError("Checkpoint token embedding and output head disagree despite the tied-weight recipe")
    return config, {target: weights[source] for source, (target, _) in mapping.items()
                    if source != "lm_head.weight"}


__all__ = ("read_checkpoint",)
