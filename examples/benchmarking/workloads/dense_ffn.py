"""Compare local dense feed-forward implementations with matching activation and projections."""
from __future__ import annotations

from ._component import activation_shape, local_module_case, operation_candidates
from tierweave.benchmarking import BenchmarkCase
from tierweave.modeling.gpt import GPTConfig
from tierweave.modeling.gpt.components.ffn.dense import GELU_FFN_OPERATION, SWIGLU_FFN_OPERATION


def _operation(activation: str) -> str:
    if activation == "gelu":
        return GELU_FFN_OPERATION
    if activation == "swiglu":
        return SWIGLU_FFN_OPERATION
    raise ValueError("activation must be gelu or swiglu")


def dense_ffn_candidates(activation: str = "gelu") -> tuple[str, ...]:
    """Discover implementations of one dense FFN operation."""
    return operation_candidates("mlp", _operation(activation))


def dense_state_shapes(config: GPTConfig, activation: str) -> dict[str, tuple[int, ...]]:
    """Return canonical projection shapes relative to the MLP module."""
    gated = _operation(activation) == SWIGLU_FFN_OPERATION
    width, intermediate = config.hidden_size, config.intermediate_size
    projections = {"up": (intermediate, width)}
    if gated:
        projections["gate"] = (intermediate, width)
    projections["down"] = (width, intermediate)
    shapes = {}
    for name, shape in projections.items():
        shapes[f"{name}.weight"] = shape
        if config.bias:
            shapes[f"{name}.bias"] = (shape[0],)
    return shapes


def dense_formula(hidden, weights, activation: str):
    """Differentiate explicit affine maps and activation equations on CPU."""
    import torch

    def project(value, name):
        matrix = weights[f"{name}.weight"].T
        bias = weights.get(f"{name}.bias")
        if bias is None:
            return value @ matrix
        # Keep one rounding boundary for the biased projection.
        return torch.addmm(bias, value.flatten(0, -2), matrix).unflatten(0, value.shape[:-1])

    up = project(hidden, "up")
    gated = _operation(activation) == SWIGLU_FFN_OPERATION
    value = project(hidden, "gate") if gated else up
    # Evaluate each activation in at least FP32 before rounding its output.
    x = value if value.dtype == torch.float64 else value.float()
    if gated:
        activated = (x * x.sigmoid()).to(up.dtype) * up
    else:
        activated = (0.5 * x * (1 + (x * (2 ** -0.5)).erf())).to(up.dtype)
    return project(activated, "down")


def dense_functional(torch, hidden, weights, activation: str):
    """Evaluate one dense FFN or MoE expert with functional PyTorch projections."""
    F = torch.nn.functional
    up = F.linear(hidden, weights["up.weight"], weights.get("up.bias"))
    if activation == "swiglu":
        gate = F.linear(hidden, weights["gate.weight"], weights.get("gate.bias"))
        activated = F.silu(gate) * up
    else:
        activated = F.gelu(up)
    return F.linear(activated, weights["down.weight"], weights.get("down.bias"))


def dense_ffn_case(*, shape: tuple[int, int, int] = (2, 8, 64), activation: str = "gelu",
                   intermediate_size: int | None = None, bias: bool = True, dtype: str = "float32",
                   mode: str = "training", device: str = "cpu", seed: int = 2026,
                   rtol: float | None = None, atol: float | None = None) -> BenchmarkCase:
    """Compare registered modules against functional PyTorch using the same operands."""
    shape = activation_shape(shape)
    _, length, width = shape
    config = GPTConfig(vocab_size=1, max_seq_len=length, num_layers=1, num_heads=1, hidden_size=width,
                       intermediate_size=intermediate_size, bias=bias)
    operation = _operation(activation)
    gated = operation == SWIGLU_FFN_OPERATION

    def weight_scale(key):
        return (config.intermediate_size if key.startswith("down.") else width) ** -0.5

    def functional(torch, hidden, weights):
        return dense_functional(torch, hidden, weights, activation)

    return local_module_case(
        kind="mlp", operation=operation, reference="functional", functional=functional,
        formula=lambda hidden, weights: dense_formula(hidden, weights, activation),
        config=config, shape=shape, dtype=dtype, device=device, mode=mode, seed=seed, rtol=rtol, atol=atol,
        parameter_schema="swiglu.gate_up_down.v1" if gated else "gelu.up_down.v1",
        parameter_layout_recipe=f"ffn.{activation}.direct.v1",
        state_shapes=dense_state_shapes(config, activation), weight_scale=weight_scale,
        conditions={"activation": activation, "intermediate_size": config.intermediate_size, "bias": bias},
        timing_scope="completed local dense FFN " + ("forward and backward" if mode == "training" else "forward"),
    )


__all__ = ("dense_ffn_case", "dense_ffn_candidates")
