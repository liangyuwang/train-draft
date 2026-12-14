"""Group-sampled nanoGPT responses for a verifiable last-token copying task."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from examples.inference.parallel import replica_adapter
from examples.inference.sampling import sample_responses
from examples.model.nanogpt import NanoGPTConfig
from examples.parallel import ParallelConfig
from tierweave.core.communication import GroupSpec
from tierweave.inference import InferenceEngine, TorchModelAdapter
from tierweave.orchestration.weight_handoff import PublishedWeights

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class Rollout:
    """CPU tensors grouped by prompt. Every response token is a sampled action."""

    version: int
    prompts: torch.Tensor        # [prompts, prompt_length]
    responses: torch.Tensor      # [prompts, group_size, response_length]
    old_log_probs: torch.Tensor  # same shape as responses
    rewards: torch.Tensor        # [prompts, group_size]
    rollout_tp_size: int = 1


def rollout_adapter(config: NanoGPTConfig, *, group: GroupSpec | None = None,
                    process_group: Any = None) -> TorchModelAdapter:
    """Build a full-vocabulary nanoGPT replica with optional TP attention and MLP."""
    if (group is None) != (process_group is None):
        raise ValueError("TP requires a GroupSpec and its matching process group")
    ranks = (0,) if group is None else group.ranks
    return replica_adapter(config, ParallelConfig(tp=len(ranks)), ranks=ranks, process_group=process_group)


def copy_rewards(prompts: torch.Tensor, responses: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Score each answer token by its circular distance from the last prompt token.

    Copying the target earns 1, its furthest possible neighbor earns 0. Every
    target has the same distance distribution under uniform random answers.
    """
    distance = (responses - prompts[:, -1, None, None]).abs()
    circular_distance = distance.minimum(vocab_size - distance)
    return 1 - circular_distance.float().mean(dim=-1) / (vocab_size // 2)


def _batches(num_prompts, group_size, max_rows, shared, private, page_limit):
    """Admit contiguous responses, paying for a shared prefix once per prompt in the batch."""
    total = num_prompts * group_size
    row = 0
    while row < total:
        first = row // group_size
        stop = min(row + max_rows, total)
        counts, pages = [], 0
        while row < stop:
            remaining = min(group_size - row % group_size, stop - row)
            count = remaining
            if page_limit is not None:
                available = page_limit - pages - shared
                if available < private:
                    break
                if private:
                    count = min(remaining, available // private)
            counts.append(count)
            pages += shared + count * private
            row += count
            if count < remaining:
                break
        if not counts:
            raise ValueError("Rollout KV pages must fit a complete response")
        yield slice(first, first + len(counts)), counts, pages


def sample_rollout(adapter: TorchModelAdapter, published: PublishedWeights, *, num_prompts: int,
                   group_size: int, prompt_length: int, response_length: int, seed: int,
                   runtime=None, tp_size=None) -> Rollout | None:
    """Generate one response group per prompt. The replica leader returns the rollout.

    Use a fresh adapter for each version. TP peers supply identical seeds to
    generate the same prompts. Only their leader draws actions and records log
    probabilities. Use distinct seeds across independent replicas and iterations.
    """
    import torch

    if any(type(n) is not int or n < 1 for n in (num_prompts, group_size, prompt_length, response_length)):
        raise ValueError("Rollout dimensions must be positive integers")
    if group_size < 2 or adapter.limits.vocab_size < 2:
        raise ValueError("Group size and vocabulary size must both be at least two")
    context_length = prompt_length + response_length - 1
    if context_length > adapter.limits.max_seq_len:
        raise ValueError("Prompt and response exceed the model context length")

    vocab_size = adapter.limits.vocab_size
    rng = torch.Generator(device="cpu").manual_seed(seed)
    prompts = torch.randint(vocab_size, (num_prompts, prompt_length), generator=rng)
    runtime = runtime or {}
    page_size = runtime.get("page_size", min(context_length, 16))
    pages_per_row = (context_length + page_size - 1) // page_size
    max_rows = runtime.get("max_batch_size", num_prompts * group_size)
    page_limit = runtime.get("num_pages")
    # Only the partial tail and subsequent decode pages can diverge. With one
    # sampled token there is no decode append, so its entire prompt is shared.
    shared = prompt_length // page_size if response_length > 1 else pages_per_row

    def batches():
        return _batches(num_prompts, group_size, max_rows, shared, pages_per_row - shared, page_limit)

    batch_size = peak_pages = 0
    for _, counts, pages in batches():
        batch_size = max(batch_size, sum(counts))
        peak_pages = max(peak_pages, pages)
    num_pages = peak_pages if page_limit is None else page_limit
    chunk = min(prompt_length, runtime.get("prefill_chunk_size", prompt_length))
    parallel = adapter.parallel
    actions, old_log_probs = [], []
    with InferenceEngine(adapter, weights=published.store, model_version=published.version,
                         device=published.store.device, max_batch_size=batch_size,
                         max_batch_tokens=batch_size * chunk,
                         page_size=page_size, num_pages=num_pages) as engine:
        for selection, counts, _ in batches():
            sampled = sample_responses(engine, prompts[selection], response_length, 1., rng,
                                       prefill_chunk_size=chunk, samples_per_prompt=counts)
            if sampled is not None:
                tokens, behavior = sampled
                actions.append(tokens[:, prompt_length:])
                old_log_probs.append(behavior)
    if parallel is not None and parallel.rank != 0:
        return None
    shape = (num_prompts, group_size, response_length)
    responses = torch.cat(actions, dim=0).reshape(shape)
    behavior = torch.cat(old_log_probs, dim=0).reshape(shape)
    return Rollout(published.version, prompts, responses, behavior, copy_rewards(prompts, responses, vocab_size),
                   rollout_tp_size=tp_size or (1 if parallel is None else parallel.group.size))
