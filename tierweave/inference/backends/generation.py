"""Compact the last-position output of a cached model on its execution device."""
from __future__ import annotations

from typing import Any

from ..contracts import GenerationRows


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
