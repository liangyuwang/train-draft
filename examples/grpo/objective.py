"""Outcome-supervised GRPO for equal-length nanoGPT responses."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def group_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """Standardize completion rewards independently within each prompt."""
    import torch

    if rewards.ndim != 2:
        raise ValueError("Expected rewards [prompts, completions]")
    values = rewards.detach().float()
    std, mean = torch.std_mean(values, dim=1, correction=0, keepdim=True)
    return (values - mean) / (std + 1e-8)


def action_logprobs(logits: torch.Tensor, action_ids: torch.Tensor) -> torch.Tensor:
    """Score sampled response tokens against their aligned causal logits."""
    if logits.ndim != 3 or logits.shape[:2] != action_ids.shape:
        raise ValueError("Expected logits [batch, response_length, vocab] aligned with response tokens")
    return logits.float().log_softmax(-1).gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)


@dataclass(frozen=True)
class GRPOTarget:
    action_ids: torch.Tensor
    old_logprobs: torch.Tensor
    advantages: torch.Tensor
    reference_logprobs: torch.Tensor

    def __post_init__(self):
        shape = self.action_ids.shape
        if (len(shape) != 2 or self.old_logprobs.shape != shape or self.reference_logprobs.shape != shape
                or self.advantages.shape != shape[:1]):
            raise ValueError("Expected aligned response tokens and log-probabilities [B,T], and advantages [B]")


def grpo_loss_sum(logits: torch.Tensor, target: GRPOTarget, *, clip_eps: float = .2, kl_beta: float = 0.,
                  capture: Callable[[dict[str, torch.Tensor]], None] | None = None) -> torch.Tensor:
    """Sum per-response token means. The trainer divides by the global number of responses."""
    import torch

    logp = action_logprobs(logits, target.action_ids)
    log_ratio = logp - target.old_logprobs.detach()
    advantage = target.advantages.detach().unsqueeze(1)
    # The clipped surrogate caps favorable moves, with opposite tails for opposite advantages.
    lower, upper = math.log1p(-clip_eps), math.log1p(clip_eps)
    clipped = torch.where(advantage >= 0, log_ratio.clamp(max=upper), log_ratio.clamp(min=lower))
    loss = -advantage * clipped.exp()
    delta = target.reference_logprobs.detach() - logp
    kl = (torch.expm1(delta) - delta).clamp_min(0)
    if kl_beta:
        loss = loss + kl_beta * kl
    if capture is not None:
        with torch.no_grad():
            capture({"ratio_max_deviation": torch.expm1(log_ratio).abs().max(),
                     "clip_fraction": ((log_ratio < lower) | (log_ratio > upper)).float().mean(),
                     "reference_kl": kl.mean()})
    return loss.mean(dim=1).sum()
