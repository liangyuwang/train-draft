"""Compare causal attention backends inside a complete local GPT training block."""
from __future__ import annotations

from functools import partial

from tierweave.benchmarking import BenchmarkCase
from tierweave.benchmarking.modules import activation_shape, local_contract, local_module_case
from tierweave.modeling import gpt
from tierweave.modeling.gpt import GPTConfig, bind_component_contract, get_component_info, use_components
from tierweave.modeling.gpt.components.attention.softmax import (
    CAUSAL_SOFTMAX_OPERATION, attention_formula, attention_macs, attention_state_shapes, check_attention_candidate,
)
from tierweave.modeling.gpt.components.declarations import matmul_metrics
from tierweave.modeling.gpt.components.ffn.dense import dense_formula, dense_macs, dense_state_shapes
from tierweave.modeling.gpt.components.norm.rms import rms_norm_formula


def transformer_block_case(*, shape: tuple[int, int, int] = (2, 8, 64), num_heads: int = 4,
                           intermediate_size: int | None = None, activation: str = "gelu", bias: bool = True,
                           dtype: str = "float32", device: str = "cpu", seed: int = 2026,
                           rtol: float | None = None, atol: float | None = None) -> BenchmarkCase:
    """Measure one pre-norm block with fixed RMSNorm, dense FFN and both residual additions."""
    shape = activation_shape(shape)
    _, length, width = shape
    config = GPTConfig(vocab_size=1, max_seq_len=length, num_layers=1, hidden_size=width,
                       num_heads=num_heads, intermediate_size=intermediate_size, bias=bias, dropout=0.0)
    attention = attention_state_shapes(config)
    mlp = dense_state_shapes(config, activation)
    shapes = {"attention_norm.weight": (width,), "mlp_norm.weight": (width,),
              **{f"attention.{key}": size for key, size in attention.items()},
              **{f"mlp.{key}": size for key, size in mlp.items()}}

    def weight_scale(key):
        # Keep RMSNorm scales order one and scale projections by their input width.
        if key.endswith("_norm.weight"):
            return 1.0
        return (config.intermediate_size if key.startswith("mlp.down.") else width) ** -0.5

    @use_components(mlp=activation, norm="rms_norm")
    def build_module(builder):
        block = builder.block(0)
        norm_contract = local_contract(get_component_info("norm", "rms_norm"), "training", dtype)
        mlp_contract = local_contract(get_component_info("mlp", activation), "training", dtype)
        for norm in (block.attention_norm, block.mlp_norm):
            bind_component_contract(norm, norm_contract.name)
        bind_component_contract(block.mlp, mlp_contract.name)
        return block, block.attention

    def formula(hidden, weights):
        normalized = rms_norm_formula(hidden, weights["attention_norm.weight"], config.norm_eps)
        attended = attention_formula(normalized, {key: weights[f"attention.{key}"] for key in attention},
                                     num_heads=num_heads)
        residual = hidden + attended
        normalized = rms_norm_formula(residual, weights["mlp_norm.weight"], config.norm_eps)
        return residual + dense_formula(normalized, {key: weights[f"mlp.{key}"] for key in mlp}, activation)

    return local_module_case(
        gpt,
        case_name="transformer_block.training", variable="attention", build_module=build_module,
        check_candidate=partial(check_attention_candidate, config=config),
        kind="attention", operation=CAUSAL_SOFTMAX_OPERATION, reference="eager",
        config=config, shape=shape, dtype=dtype, device=device, mode="training",
        seed=seed, rtol=rtol, atol=atol, parameter_schema="attention.qkv_projection.v1",
        parameter_layout_recipe="attention.qkv_projection.direct.v1",
        state_shapes=shapes, weight_scale=weight_scale, formula=formula,
        conditions={"num_heads": num_heads, "bias": bias, "dropout": config.dropout, "causal": True,
                    "cache": False, "norm": "rms_norm", "norm_eps": config.norm_eps,
                    "activation": activation, "intermediate_size": config.intermediate_size},
        metrics=matmul_metrics(shape, attention_macs(shape) + dense_macs(shape, config.intermediate_size, activation),
                               "causal attention and dense FFN", mode="training"),
        timing_scope="completed local pre-norm transformer block forward and backward",
    )


__all__ = ("transformer_block_case",)
