"""Compare local unshared, bias-free vocabulary projections."""
from __future__ import annotations

from ._component import activation_shape, local_module_case, operation_candidates
from tierweave.benchmarking import BenchmarkCase
from tierweave.modeling.gpt import GPTConfig
from tierweave.modeling.gpt.components.head.linear import LINEAR_HEAD_OPERATION


def lm_head_candidates() -> tuple[str, ...]:
    """Discover direct floating-point projections from hidden states to logits."""
    return operation_candidates("head", LINEAR_HEAD_OPERATION)


def lm_head_case(*, shape: tuple[int, int, int] = (2, 8, 64), vocab_size: int = 128,
                 dtype: str = "float32", mode: str = "training", device: str = "cpu",
                 seed: int = 2026, rtol: float | None = None, atol: float | None = None) -> BenchmarkCase:
    """Compare full vocabulary logits and, in training, input and head weight gradients."""
    shape = activation_shape(shape)
    batch, length, width = shape
    config = GPTConfig(vocab_size=vocab_size, max_seq_len=length, hidden_size=width, num_heads=1, bias=False)

    def functional(torch, hidden, weights):
        return torch.matmul(hidden, weights["weight"].T)

    def formula(hidden, weights):
        from torch.nn.functional import linear

        return linear(hidden, weights["weight"])

    return local_module_case(
        kind="head", operation=LINEAR_HEAD_OPERATION, reference="functional",
        functional=functional, formula=formula, config=config, shape=shape, output_shape=(batch, length, vocab_size),
        dtype=dtype, device=device, mode=mode, seed=seed, rtol=rtol, atol=atol,
        parameter_schema="head.linear_weight.v1", parameter_layout_recipe="head.linear.direct.v1",
        state_shapes={"weight": (vocab_size, width)}, weight_scale=width ** -0.5,
        conditions={"vocab_size": vocab_size, "bias": False},
        timing_scope="completed local vocabulary projection "
                     + ("forward and backward" if mode == "training" else "forward"),
    )


__all__ = ("lm_head_case", "lm_head_candidates")
