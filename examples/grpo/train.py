"""Online group-relative policy optimization for nanoGPT on a token copying task.

torchrun --standalone --nproc-per-node=2 -m examples.grpo.train
Rank 0 trains. All remaining ranks run one rollout model, tensor-parallel when
there is more than one rollout rank. Run from the repository root.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from functools import partial
import json
import math
import os
from pathlib import Path

from tierweave.core import GroupSpec
from tierweave.inference import weight_target
from tierweave.orchestration import weight_handoff
from tierweave.training import Microbatch, weight_source

from examples.model.nanogpt import NanoGPTConfig, build_model
from examples.training.config import TrainConfig
from examples.training.session import make_session
from .objective import GRPOTarget, action_logprobs, group_advantages, grpo_loss_sum
from .rollout import Rollout, rollout_adapter, sample_rollout


DEFAULT_MODEL_CONFIG = NanoGPTConfig(vocab_size=8, block_size=16, n_layer=1, n_head=2, n_embd=32)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path,
                        help="Override the built-in copying-task model with a nanoGPT model JSON")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--residency", choices=("resident", "streamed"), default="resident",
                        help="Placement of the trainer's compute weights")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--policy-epochs", type=int, default=2, help="AdamW steps on each frozen rollout batch")
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8, help="Independent responses sampled per prompt")
    parser.add_argument("--prompt-length", type=int, default=3)
    parser.add_argument("--response-length", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-weights", type=Path, help="Write final canonical CPU compute weights for load_weights")
    args = parser.parse_args(argv)
    if min(args.rounds, args.policy_epochs, args.num_prompts, args.prompt_length, args.response_length) < 1:
        parser.error("Round, epoch, prompt and length counts must be positive")
    if args.group_size < 2 or args.seed < 0:
        parser.error("Group size must be at least two and seed must be nonnegative")
    if not (0 <= args.clip_eps < 1 and math.isfinite(args.kl_beta) and args.kl_beta >= 0
            and math.isfinite(args.learning_rate) and args.learning_rate > 0):
        parser.error("Expected clip-eps in [0, 1), nonnegative finite kl-beta and positive finite learning-rate")
    return args


def frozen_reference(session, config):
    """Snapshot the initial compute weights once, including the shared embedding/head."""
    import torch

    with torch.device("meta"):
        reference = build_model(config)
    reference.to_empty(device=session.store.device)
    reference.tie_weights()
    reference.eval().requires_grad_(False)
    with session.store.weights.export_weights(session.store.entries, session.engine.version) as weights:
        for name, parameter in reference.named_parameters():
            parameter.copy_(weights[name])
    return reference


def update_policy(session, reference, rollout: Rollout, args):
    import torch

    if rollout.version != session.engine.version:
        raise ValueError(f"Received rollout v{rollout.version} for policy v{session.engine.version}")
    prompts, groups, length = rollout.responses.shape
    responses = rollout.responses.reshape(prompts * groups, length).to(session.store.device)
    tokens = torch.cat((rollout.prompts.repeat_interleave(groups, dim=0).to(responses.device), responses), dim=1)
    inputs = tokens[:, :-1].contiguous()
    # The final prompt logit predicts the first response token. Every sampled
    # completion has fixed length, so the final 'length' logits are its actions.
    with torch.no_grad():
        reference_logp = action_logprobs(reference(inputs)[:, -length:], responses)
    target = GRPOTarget(responses, rollout.old_log_probs.reshape_as(responses).to(responses.device),
                        group_advantages(rollout.rewards).flatten().to(responses.device), reference_logp)
    batch = Microbatch(inputs, target)
    metrics = {}

    def objective(logits, target):
        return grpo_loss_sum(logits[:, -length:], target, clip_eps=args.clip_eps, kl_beta=args.kl_beta,
                             capture=metrics.update)

    updates = []
    for _ in range(args.policy_epochs):
        result = session.engine.train_step([batch], objective, loss_scale=1 / responses.shape[0])
        updates.append(dict(version=result.version, loss=result.local_loss,
                            **{key: value.item() for key, value in metrics.items()}))
    return updates


def collect_rollout(adapter_factory, published, args, seed, control):
    import torch.distributed as dist

    local = None
    if published is not None:
        local = sample_rollout(adapter_factory(), published, num_prompts=args.num_prompts, group_size=args.group_size,
                               prompt_length=args.prompt_length, response_length=args.response_length, seed=seed)
    # Only the rollout leader returns trajectories. This small CPU batch travels
    # over Gloo, independent of the process group used to transfer weights.
    parts = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
    dist.gather_object(local, parts, dst=0, group=control)
    return parts[1] if parts is not None else None


def rollout_metrics(batch):
    correct = batch.responses == batch.prompts[:, -1, None, None]
    return {"mean_reward": batch.rewards.mean().item(), "copy_accuracy": correct.float().mean().item()}


def run(args, config, device):
    import torch.distributed as dist

    rank, world = dist.get_rank(), dist.get_world_size()
    if world < 2 or config.n_head % (world - 1):
        raise ValueError("Use one trainer and a positive rollout rank count dividing n_head")
    if config.dropout or config.vocab_size < 2 or args.prompt_length + args.response_length - 1 > config.block_size:
        raise ValueError("Use dropout=0, at least two vocabulary tokens and enough context for a rollout")
    control = dist.new_group(backend="gloo") if device.type == "cuda" else dist.group.WORLD
    rollout_ranks = tuple(range(1, world))
    group = GroupSpec("rollout", "tp", rollout_ranks) if len(rollout_ranks) > 1 else None
    handle = dist.new_group(ranks=list(rollout_ranks)) if group else None
    adapter_factory = partial(rollout_adapter, config, group=group, process_group=handle)
    with ExitStack() as stack:
        if rank == 0:
            training = TrainConfig(seed=args.seed, residency=args.residency, learning_rate=args.learning_rate,
                                   min_lr=0, lr_schedule="constant",
                                   weight_decay=0, activation_policy="retain")
            session = stack.enter_context(make_session(config, training, device=device))
            reference = frozen_reference(session, config)
            endpoint = lambda: weight_source(session.engine)
        else:
            endpoint = lambda: weight_target(adapter_factory(), device=device, target_participant=rank)
        link = weight_handoff.bind(group=dist.group.WORLD, control_group=control, endpoint=endpoint)

        for round_index in range(args.rounds + 1):
            if rank == 0:
                link.publish(version=session.engine.version)
                published = None
            else:
                published = link.receive()

            if round_index in (0, args.rounds):
                evaluation = collect_rollout(adapter_factory, published, args, args.seed, control)
                if rank == 0:
                    print(json.dumps(dict(event="evaluation", version=evaluation.version,
                                          rollout_tp_size=evaluation.rollout_tp_size,
                                          **rollout_metrics(evaluation))), flush=True)
            if round_index < args.rounds:
                rollout = collect_rollout(adapter_factory, published, args, args.seed + 1 + round_index, control)
                if rank == 0:
                    updates = update_policy(session, reference, rollout, args)
                    print(json.dumps(dict(event="round", round=round_index + 1, behavior_version=rollout.version,
                                          updates=updates, **rollout_metrics(rollout))), flush=True)
            del published

        if rank == 0 and args.save_weights:
            args.save_weights.parent.mkdir(parents=True, exist_ok=True)
            with session.store.weights.export_weights(session.store.entries, session.engine.version) as weights:
                torch.save({name: value.cpu() for name, value in weights.items()}, args.save_weights)


def main():
    args = parse_args()
    import torch
    import torch.distributed as dist

    config = DEFAULT_MODEL_CONFIG if args.model_config is None else NanoGPTConfig.from_json(args.model_config)
    if int(os.environ.get("WORLD_SIZE", "1")) < 2:
        raise SystemExit("Launch with torchrun --standalone --nproc-per-node=2 -m examples.grpo.train")
    device = torch.device(args.device)
    if device.type == "cuda":
        from tierweave.runtime import prepare_nccl_environment

        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        prepare_nccl_environment()
    else:
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        run(args, config, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
