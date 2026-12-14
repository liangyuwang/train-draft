"""Compare complete local causal attention training with canonical QKV and output projections."""
from __future__ import annotations

from .....benchmarking.runner import BenchmarkCase
from ...config import GPTConfig
from .._benchmark import activation_shape, local_module_case, operation_candidates
from .softmax import CAUSAL_SOFTMAX_OPERATION


def attention_training_candidates() -> tuple[str, ...]:
    """Discover registered causal softmax implementations declaring the operation."""
    return operation_candidates("attention", CAUSAL_SOFTMAX_OPERATION)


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
    state_shapes = {}
    for projection, outputs in (("qkv", 3 * width), ("projection", width)):
        state_shapes[f"{projection}.weight"] = (outputs, width)
        if bias:
            state_shapes[f"{projection}.bias"] = (outputs,)
    return local_module_case(
        kind="attention", operation=CAUSAL_SOFTMAX_OPERATION, reference="eager",
        config=config, shape=shape, dtype=dtype, device=device, mode="training",
        seed=seed, rtol=rtol, atol=atol, parameter_schema="attention.qkv_projection.v1",
        parameter_layout_recipe="attention.qkv_projection.direct.v1",
        state_shapes=state_shapes, weight_scale=width ** -0.5,
        conditions={"num_heads": num_heads, "bias": bias, "dropout": config.dropout,
                    "causal": True, "cache": False},
        timing_scope="completed local full-sequence causal attention forward and backward",
    )


__all__ = ("attention_training_case", "attention_training_candidates")
