"""Group-sampled nanoGPT responses for a verifiable last-token copying task."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from examples.inference.parallel import replica_adapter
from examples.model.nanogpt import NanoGPTConfig
from examples.parallel import ParallelConfig
from tierweave.core.communication import GroupSpec
from tierweave.inference import GenerationRows, InferenceEngine, TorchModelAdapter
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


def sample_rollout(adapter: TorchModelAdapter, published: PublishedWeights, *, num_prompts: int,
                   group_size: int, prompt_length: int, response_length: int, seed: int,
                   runtime=None, tp_size=None) -> Rollout | None:
    """Generate one response group per prompt. The replica leader returns the rollout.

    Use a fresh adapter for each version. TP peers supply identical seeds to
    generate the same prompts. Only their leader draws actions and records log
    probabilities. Use distinct seeds across independent replicas and iterations.
    """
    import torch
    import torch.distributed as dist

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
    prompt_rows = prompts.repeat_interleave(group_size, dim=0)
    runtime = runtime or {}
    page_size = runtime.get("page_size", min(context_length, 16))
    pages_per_row = (context_length + page_size - 1) // page_size
    batch_size = min(len(prompt_rows), runtime.get("max_batch_size", len(prompt_rows)))
    num_pages = runtime.get("num_pages", batch_size * pages_per_row)
    batch_size = min(batch_size, num_pages // pages_per_row)
    if not batch_size:
        raise ValueError("Rollout KV pages must fit a complete response")
    chunk = min(prompt_length, runtime.get("prefill_chunk_size", prompt_length))
    parallel = adapter.parallel
    wire_device = (published.store.device if parallel is not None and dist.get_backend(parallel.process_group) == "nccl"
                   else torch.device("cpu"))

    actions, old_log_probs = [], []
    with InferenceEngine(adapter, weights=published.store, model_version=published.version,
                         device=published.store.device, max_batch_size=batch_size,
                         max_batch_tokens=batch_size * chunk,
                         page_size=page_size, num_pages=num_pages) as engine:
        for start in range(0, len(prompt_rows), batch_size):
            tokens = prompt_rows[start:start + batch_size]
            rows = GenerationRows(sample=tuple(range(len(tokens))))
            ids = tuple(f"rollout-{start + i}" for i in range(len(tokens)))
            for sequence_id in ids:
                engine.create(sequence_id)
            while tokens.shape[1] > chunk:
                engine.generation_step(ids, tokens[:, :chunk], phase="prefill", rows=GenerationRows())
                tokens = tokens[:, chunk:]
            group_actions, group_log_probs = [], []
            for step in range(response_length):
                _, scores = engine.generation_step(ids, tokens, phase="decode" if step else "prefill", rows=rows)
                tokens = torch.empty((len(ids), 1), dtype=torch.long)
                if scores is not None:
                    if torch.isfinite(scores).all():
                        log_probs = scores.float().log_softmax(-1)
                        torch.multinomial(log_probs.exp(), 1, generator=rng, out=tokens)
                        group_actions.append(tokens)
                        group_log_probs.append(log_probs.gather(-1, tokens))
                    else:
                        tokens.fill_(-1)
                if parallel is not None:
                    wire = tokens.to(wire_device)
                    dist.broadcast(wire, src=parallel.group.ranks[0], group=parallel.process_group)
                    tokens = wire.cpu()
                if (tokens < 0).any():
                    raise ValueError("Cannot sample a rollout from nonfinite scores")
            if group_actions:
                actions.append(torch.cat(group_actions, dim=-1))
                old_log_probs.append(torch.cat(group_log_probs, dim=-1))
            for sequence_id in ids:
                engine.release(sequence_id)
    if parallel is not None and parallel.rank != 0:
        return None
    shape = (num_prompts, group_size, response_length)
    responses = torch.cat(actions, dim=0).reshape(shape)
    behavior = torch.cat(old_log_probs, dim=0).reshape(shape)
    return Rollout(published.version, prompts, responses, behavior, copy_rewards(prompts, responses, vocab_size),
                   rollout_tp_size=tp_size or (1 if parallel is None else parallel.group.size))
