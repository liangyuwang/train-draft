"""Score response-token partitions and update the actor on frozen rollout batches."""
from __future__ import annotations

from examples.training.distribution import sequence_partition
from tierweave.training import Microbatch
from .objective import GRPOTarget, action_logprobs, group_advantages, grpo_loss_sum


def frozen_reference(session):
    """Keep an immutable copy of this trainer's local shard at its configured residency."""
    import torch

    with session.store.weights.export_weights(session.store.entries, session.engine.version) as weights:
        reference = {key: value.detach().clone() for key, value in weights.items()}

    def run_block(block, hidden):
        values = {name: reference[key].to(session.store.device) for name, key in block.parameter_names.items()}
        return torch.func.functional_call(block.module, values, (hidden,), strict=True)

    def forward(tokens):
        if session.pipeline_layout is not None:
            from examples.training.pipeline import pipeline_forward
            return pipeline_forward(session, tokens, run_block)
        for call in session.calls:
            tokens = run_block(call.block, tokens)
        return tokens
    return forward


def _completion_rows(total, parallel, rank):
    """TP, CP and all pipeline stages in one DP replica consume the same responses."""
    replica = rank // (parallel.pp * parallel.cp * parallel.tp)
    base, extra = divmod(total, parallel.dp)
    start = replica * base + min(replica, extra)
    return slice(start, start + base + (replica < extra))


def _action_slices(prompt_length, response_length, degree, index):
    """Intersect this rank's causal-logit positions with the response action interval."""
    first_action = prompt_length - 1
    width = (first_action + response_length) // degree
    origin = index * width
    local_start = min(width, max(0, first_action - origin))
    count = width - local_start
    action_start = max(0, origin - first_action)
    return slice(local_start, width), slice(action_start, action_start + count)


def policy_steps(trainer, prompts, responses, old_log_probs, rewards):
    import torch
    import torch.distributed as dist
    from examples.training.config import learning_rate

    session, args = trainer.session, trainer.args
    count, groups, length = responses.shape
    total = count * groups
    parallel = session.parallel
    rank = session.store.rank
    rows = _completion_rows(total, parallel, rank)
    advantages = group_advantages(rewards).flatten()[rows].to(session.store.device)
    actions = responses.reshape(total, length)[rows].to(session.store.device)
    behavior = old_log_probs.reshape(total, length)[rows].to(session.store.device)
    tokens = torch.cat((prompts.repeat_interleave(groups, dim=0)[rows].to(actions.device), actions), dim=1)
    inputs = tokens[:, :-1].contiguous()
    degree, sequence_index = sequence_partition(parallel, rank)
    logits_slice, actions_slice = _action_slices(prompts.shape[1], length, degree, sequence_index)
    batches = []
    microbatches = trainer.placement.training.microbatches
    for indices in torch.arange(len(actions), device=actions.device).tensor_split(microbatches):
        complete = inputs[indices]
        # local_batch selects first/last pipeline stages and sequence-local input
        # positions. Its second result indicates which rank owns the objective.
        local_input, local_labels = session.local_batch(complete, complete)
        with torch.no_grad():
            logits = trainer.reference(local_input)
        target = None
        if local_labels is not None:
            selected = actions[indices, actions_slice]
            reference = action_logprobs(logits[:, logits_slice], selected)
            target = GRPOTarget(selected, behavior[indices, actions_slice], advantages[indices], reference)
        del logits
        batches.append(Microbatch(local_input, target))

    observations = []

    def objective(logits, target):
        size = target.action_ids.shape[1]
        if size == 0:
            return logits[:, :0].sum()

        def capture(metrics):
            observations.append((target.action_ids.numel() / (total * length), metrics))

        local = grpo_loss_sum(logits[:, logits_slice], target, clip_eps=args.clip_eps,
                              kl_beta=args.kl_beta, capture=capture)
        return local * (size / length)

    updates = []
    for _ in range(args.policy_epochs):
        observations.clear()
        lr = learning_rate(trainer.placement.training, trainer.version)
        result = session.engine.train_step(batches, objective if session.loss_fn is not None else None,
                loss_scale=1 / total, control_group=trainer.control, controls={"optimizer.lr": lr})
        aggregates = torch.tensor([result.local_loss, 0., 0.], dtype=torch.float64)
        deviation = torch.zeros((), dtype=torch.float64)
        for fraction, metrics in observations:
            aggregates[1] += fraction * metrics["reference_kl"].item()
            aggregates[2] += fraction * metrics["clip_fraction"].item()
            deviation = torch.maximum(deviation, metrics["ratio_max_deviation"].detach().cpu().double())
        if trainer.control is not None:
            # TP lanes score identical local actions unless sequence-parallel.
            if rank % session.loss_replication:
                aggregates.zero_()
            dist.all_reduce(aggregates, group=trainer.control)
            dist.all_reduce(deviation, op=dist.ReduceOp.MAX, group=trainer.control)
        updates.append(dict(version=result.version, loss=aggregates[0].item(), reference_kl=aggregates[1].item(),
                            clip_fraction=aggregates[2].item(), ratio_max_deviation=deviation.item()))
    return updates
