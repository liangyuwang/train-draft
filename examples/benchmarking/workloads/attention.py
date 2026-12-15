"""Compare complete local causal attention training with canonical QKV and output projections."""
from __future__ import annotations

from functools import partial

from ._component import activation_shape, local_module_case, operation_candidates
from tierweave.benchmarking import BenchmarkCase
from tierweave.modeling.gpt import GPTConfig
from tierweave.modeling.gpt.components.attention.softmax import CAUSAL_SOFTMAX_OPERATION


def attention_training_candidates() -> tuple[str, ...]:
    """Discover registered causal softmax implementations declaring the operation."""
    return operation_candidates("attention", CAUSAL_SOFTMAX_OPERATION)


def attention_state_shapes(config: GPTConfig) -> dict[str, tuple[int, ...]]:
    width = config.hidden_size
    shapes = {}
    for projection, outputs in (("qkv", 3 * width), ("projection", width)):
        shapes[f"{projection}.weight"] = (outputs, width)
        if config.bias:
            shapes[f"{projection}.bias"] = (outputs,)
    return shapes


def attention_formula(hidden, weights, *, num_heads):
    """Uncached, dropout-free causal attention with explicit FP32 scores."""
    import torch
    from torch.nn.functional import linear

    projected = linear(hidden, weights["qkv.weight"], weights.get("qkv.bias"))
    q, k, v = (part.unflatten(-1, (num_heads, -1)).transpose(1, 2)
               for part in projected.chunk(3, dim=-1))
    scores = (q.float() @ k.float().transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    length = hidden.shape[1]
    future = torch.ones((length, length), device=scores.device, dtype=torch.bool).triu(1)
    probabilities = scores.masked_fill(future, -float("inf")).softmax(-1)
    attended = (probabilities.to(v.dtype) @ v).transpose(1, 2).flatten(2)
    return linear(attended, weights["projection.weight"], weights.get("projection.bias"))


def attention_training_case(*, shape: tuple[int, int, int] = (2, 8, 64), num_heads: int = 4,
                            bias: bool = True, dtype: str = "float32", device: str = "cpu",
                            seed: int = 2026, rtol: float | None = None,
                            atol: float | None = None) -> BenchmarkCase:
    """Compare output and gradients of one full, unpadded causal sequence per batch row.

    Every candidate receives the same hidden input, cotangent, and QKV and output
    projections. The fixed training configuration uses zero dropout and no KV cache.
    """
    shape = activation_shape(shape)
    _, length, width = shape
    config = GPTConfig(vocab_size=1, max_seq_len=length, num_layers=1, hidden_size=width,
                       num_heads=num_heads, bias=bias, dropout=0.0)
    return local_module_case(
        formula=partial(attention_formula, num_heads=num_heads),
        kind="attention", operation=CAUSAL_SOFTMAX_OPERATION, reference="eager",
        config=config, shape=shape, dtype=dtype, device=device, mode="training",
        seed=seed, rtol=rtol, atol=atol, parameter_schema="attention.qkv_projection.v1",
        parameter_layout_recipe="attention.qkv_projection.direct.v1",
        state_shapes=attention_state_shapes(config), weight_scale=width ** -0.5,
        conditions={"num_heads": num_heads, "bias": bias, "dropout": config.dropout,
                    "causal": True, "cache": False},
        timing_scope="completed local full-sequence causal attention forward and backward",
    )


__all__ = ("attention_training_case", "attention_training_candidates")
