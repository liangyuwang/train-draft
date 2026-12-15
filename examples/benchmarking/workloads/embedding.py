"""Compare local token and absolute-position embeddings with zero dropout."""
from __future__ import annotations

from ._component import activation_shape, local_module_case, operation_candidates
from tierweave.benchmarking import BenchmarkCase
from tierweave.modeling.gpt import GPTConfig
from tierweave.modeling.gpt.components.embedding.learned import LEARNED_EMBEDDING_OPERATION


def embedding_candidates() -> tuple[str, ...]:
    """Discover implementations of the learned token plus position lookup."""
    return operation_candidates("embedding", LEARNED_EMBEDDING_OPERATION)


def embedding_case(*, shape: tuple[int, int, int] = (2, 8, 64), vocab_size: int = 128,
                   index_dtype: str = "int64", dtype: str = "float32", mode: str = "training",
                   device: str = "cpu", seed: int = 2026, rtol: float | None = None,
                   atol: float | None = None) -> BenchmarkCase:
    """Compare [batch, sequence, hidden] outputs and both table gradients in training.

    Integer token IDs have no gradient. Each sequence starts at position zero.
    """
    shape = activation_shape(shape)
    _, length, width = shape
    config = GPTConfig(vocab_size=vocab_size, max_seq_len=length, hidden_size=width, num_heads=1, dropout=0.0)
    if index_dtype not in ("int32", "int64"):
        raise ValueError("index_dtype must be int32 or int64")
    if index_dtype == "int32" and vocab_size > 2**31:
        raise ValueError("vocab_size exceeds the int32 token index range")

    def functional(torch, tokens, weights):
        return weights["token.weight"][tokens] + weights["position.weight"][:tokens.shape[1]]

    def formula(tokens, weights):
        import torch
        from torch.nn.functional import embedding

        positions = torch.arange(length, device=tokens.device)
        return embedding(tokens, weights["token.weight"]) + embedding(positions, weights["position.weight"])

    return local_module_case(
        kind="embedding", operation=LEARNED_EMBEDDING_OPERATION, reference="functional",
        functional=functional, formula=formula, config=config, shape=shape, index_dtype=index_dtype,
        dtype=dtype, device=device, mode=mode, seed=seed, rtol=rtol, atol=atol,
        parameter_schema="embedding.token_position.v1", parameter_layout_recipe="embedding.token_position.direct.v1",
        state_shapes={"token.weight": (vocab_size, width), "position.weight": (length, width)},
        conditions={"vocab_size": vocab_size, "index_dtype": index_dtype, "position_offset": 0,
                    "dropout": config.dropout},
        timing_scope="completed local token and position embedding "
                     + ("forward and backward" if mode == "training" else "forward"),
    )


__all__ = ("embedding_case", "embedding_candidates")
