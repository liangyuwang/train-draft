"""Select generation and token-scoring outputs on the model's execution device."""
from __future__ import annotations

from typing import Any

from ..contracts import GenerationRows, ScoreSelection


def _last_rows(logits: Any, indices: tuple[int, ...]) -> Any:
    import torch

    if not indices:
        return None
    last = logits.detach()[:, -1, :]
    if indices[-1] - indices[0] + 1 == len(indices):
        return last.narrow(0, indices[0], len(indices))
    return last.index_select(0, torch.tensor(indices, dtype=torch.long, device=last.device))


def generation_output(logits: Any, rows: GenerationRows, shape: tuple[int, int, int]) -> tuple[Any, Any]:
    """Produce IDs for greedy rows and original scores for CPU sampling rows.

    A negative ID marks a nonfinite row. The scheduler reports it only if it
    would have sampled that request, preserving cancellation and commit order.
    """
    import torch

    if not isinstance(logits, torch.Tensor) or logits.shape != shape:
        raise ValueError("Generation requires model logits shaped [batch, query_length, vocabulary]")
    greedy = _last_rows(logits, rows.greedy)
    ids = None
    if greedy is not None:
        # FP16 and BF16 values compare exactly as in the FP32 CPU sampler.
        if greedy.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            greedy = greedy.float()
        ids = greedy.argmax(dim=-1).masked_fill_(~torch.isfinite(greedy).all(dim=-1), -1)
    return ids, _last_rows(logits, rows.sample)


def score_output_specs(selection: ScoreSelection, vocab_size: int, logits_dtype: Any):
    """Shapes and native dtypes for the values and optional token IDs."""
    import torch

    values, ids = selection.output_shapes(vocab_size)
    dtype = logits_dtype if selection.mode == "logits" else torch.float32
    return (values, dtype), None if ids is None else (ids, torch.int64)


def selected_output(logits: Any, selection: GenerationRows | ScoreSelection,
                    shape: tuple[int, int, int]) -> tuple[Any, Any]:
    """Compute only the requested payload after the model has produced its logits."""
    import torch

    if isinstance(selection, GenerationRows):
        return generation_output(logits, selection, shape)
    if not isinstance(logits, torch.Tensor) or logits.shape != shape or not logits.is_floating_point():
        raise ValueError("Scoring requires floating model logits shaped [batch, query_length, vocabulary]")
    coordinates = torch.tensor(selection.positions, dtype=torch.long, device=logits.device).reshape(-1, 2)
    rows = logits.detach()[coordinates[:, 0], coordinates[:, 1]]
    mode = selection.mode
    if mode == "logits":
        return rows, None
    # Advanced indexing owns this copy; scaling leaves the adapter output untouched.
    scaled = rows.float()
    if selection.temperature < 1:
        # A large positive logit divided by a small T could overflow before
        # log_softmax subtracts the row maximum. Center first for sharpening.
        scaled.sub_(scaled.amax(-1, keepdim=True))
    if selection.temperature != 1:
        scaled.div_(float(selection.temperature))
    log_probs = scaled.log_softmax(-1)
    if mode == "top_k":
        return log_probs.topk(selection.top_k, dim=-1)
    ids = torch.tensor(selection.token_ids, dtype=torch.long, device=logits.device)
    return log_probs.gather(1, ids[:, None]).squeeze(1), None
