"""Score student actions with a teacher and train on the sampled per-prefix reverse KL."""
from __future__ import annotations

from functools import partial

import torch
import torch.distributed as dist

from examples.inference.sampling import log_probs
from examples.training.distribution import action_slices, completion_rows, sequence_partition
from tierweave.inference import ScoreSelection
from tierweave.training import Microbatch


def teacher_log_probs(engine, tokens, prompt_length, temperature):
    """Return the sampled actions' log-probabilities on the teacher replica leader."""
    batch, total = tokens.shape
    positions = tuple((row, position) for row in range(batch)
                      for position in range(prompt_length - 1, total - 1))
    actions = tuple(tokens[:, prompt_length:].reshape(-1).tolist())
    selection = ScoreSelection(positions, token_ids=actions, temperature=temperature)
    result = engine.score_full(tokens[:, :-1].contiguous(), selection=selection)
    return None if result is None else result.values.reshape(batch, total - prompt_length)


def sampled_loss_sum(logits, target, *, positions, temperature):
    """A fixed-prefix policy-gradient surrogate for KL(student || teacher)."""
    actions, advantage = target
    if actions.shape[1] == 0:
        # A prompt-only CP/SP interval still participates in the backward collectives.
        return logits[:, :0].sum()
    distribution = log_probs(logits[:, positions], temperature)
    student_logp = distribution.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    return -(advantage.detach() * student_logp).sum()


def update_student(session, tokens, behavior, teacher, temperature, *, microbatches=1, control_group=None,
                   lr=None, controls=None):
    """Update once from a global batch and return the committed version and global mean loss."""
    if lr is not None:
        if controls is not None:
            raise ValueError("Provide either lr or controls for a student update")
        controls = {"optimizer.lr": lr}
    rank, parallel = session.store.rank, session.parallel
    total, response_length = behavior.shape
    prompt_length = tokens.shape[1] - response_length
    rows = completion_rows(total, parallel, rank)
    logits_slice, actions_slice = action_slices(prompt_length, response_length, *sequence_partition(parallel, rank))
    local_tokens = tokens[rows].to(session.store.device)
    actions = local_tokens[:, prompt_length:][:, actions_slice]
    advantage = (teacher[rows, actions_slice] - behavior[rows, actions_slice]).to(session.store.device)
    batches = []
    for indices in torch.arange(len(local_tokens), device=local_tokens.device).tensor_split(microbatches):
        inputs = local_tokens[indices, :-1].contiguous()
        local_input, local_labels = session.local_batch(inputs, inputs)
        target = (actions[indices], advantage[indices]) if local_labels is not None else None
        batches.append(Microbatch(local_input, target))
    objective = partial(sampled_loss_sum, positions=logits_slice, temperature=temperature)
    result = session.engine.train_step(batches, objective if session.loss_fn is not None else None,
            loss_scale=1 / behavior.numel(), control_group=control_group, controls=controls)
    loss = torch.tensor(result.local_loss if rank % session.loss_replication == 0 else 0., dtype=torch.float64)
    if control_group is not None:
        dist.all_reduce(loss, group=control_group)
    return result.version, loss.item()
