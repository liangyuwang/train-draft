"""Online group-relative policy optimization for nanoGPT on a token copying task.

torchrun --standalone --nproc-per-node=2 -m examples.grpo.train
Rank 0 trains. The other ranks run independent rollout replicas, each with
optional tensor parallelism. Choose sync, semi-async or async scheduling.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path

from tierweave.training import Microbatch

from examples.model.nanogpt import NanoGPTConfig, build_model
from examples.training.config import TrainConfig
from examples.training.session import make_session
from .objective import GRPOTarget, action_logprobs, group_advantages, grpo_loss_sum
from .async_schedule import run_async
from .phased import run_phased
from .rollout import Rollout
from .workers import RolloutPool, bind_replicas, serve_replica


DEFAULT_MODEL_CONFIG = NanoGPTConfig(vocab_size=8, block_size=16, n_layer=1, n_head=2, n_embd=32)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path,
                        help="Override the built-in copying-task model with a nanoGPT model JSON")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--residency", choices=("resident", "streamed"), default="resident",
                        help="Placement of the trainer's compute weights")
    parser.add_argument("--mode", choices=("sync", "semi-async", "async"), default="sync")
    parser.add_argument("--rollout-tp-size", type=int,
                        help="Ranks per rollout replica (default: all ranks except the trainer)")
    parser.add_argument("--max-staleness", type=int,
                        help="Maximum optimizer steps since sampling at batch admission (default: policy-epochs)")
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
    if args.rollout_tp_size is not None and args.rollout_tp_size < 1:
        parser.error("rollout-tp-size must be positive")
    if args.max_staleness is None:
        args.max_staleness = args.policy_epochs
    if args.max_staleness < 0:
        parser.error("max-staleness must be nonnegative")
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


def policy_steps(session, reference, prompts, responses, old_log_probs, rewards, args):
    import torch

    count, groups, length = responses.shape
    responses = responses.reshape(count * groups, length).to(session.store.device)
    tokens = torch.cat((prompts.repeat_interleave(groups, dim=0).to(responses.device), responses), dim=1)
    inputs = tokens[:, :-1].contiguous()
    # The final prompt logit predicts the first response token. Every sampled
    # completion has fixed length, so the final 'length' logits are its actions.
    with torch.no_grad():
        reference_logp = action_logprobs(reference(inputs)[:, -length:], responses)
    target = GRPOTarget(responses, old_log_probs.reshape_as(responses).to(responses.device),
                        group_advantages(rewards).flatten().to(responses.device), reference_logp)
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


def rollout_metrics(prompts, responses, rewards):
    correct = responses == prompts[:, -1, None, None]
    return {"mean_reward": rewards.mean().item(), "copy_accuracy": correct.float().mean().item()}


class Trainer:
    def __init__(self, session, reference, args):
        self.session, self.reference, self.args = session, reference, args
        self.round = 0

    @property
    def version(self):
        return self.session.engine.version

    def update(self, rollouts, *, replica=None):
        """Admit whole prompt groups once, before reusing their actions for policy epochs."""
        import torch

        if isinstance(rollouts, Rollout):
            rollouts = [rollouts]
        versions = [batch.version for batch in rollouts for _ in range(len(batch.prompts))]
        start = self.version
        if len(versions) != self.args.num_prompts:
            raise ValueError("A training batch must contain exactly num-prompts complete groups")
        lag = start - min(versions)
        if max(versions) > start or lag > self.args.max_staleness or (self.args.mode == "sync" and lag):
            raise ValueError(f"Inadmissible rollout versions {versions} for trainer v{start}")
        prompts = torch.cat([batch.prompts for batch in rollouts])
        responses = torch.cat([batch.responses for batch in rollouts])
        old_log_probs = torch.cat([batch.old_log_probs for batch in rollouts])
        rewards = torch.cat([batch.rewards for batch in rollouts])
        updates = policy_steps(self.session, self.reference, prompts, responses, old_log_probs, rewards, self.args)
        self.round += 1
        print(json.dumps(dict(event="round", mode=self.args.mode, round=self.round, replica=replica,
                              trainer_version=start, behavior_version=min(versions), behavior_versions=versions,
                              policy_lag=lag, updates=updates, **rollout_metrics(prompts, responses, rewards))),
              flush=True)


def evaluate(pool, args):
    # The same replica and seed are used for the initial and final policy.
    pool.submit(0, seed=args.seed, num_prompts=args.num_prompts)
    _, batch = pool.receive(0)
    print(json.dumps(dict(event="evaluation", mode=args.mode, version=batch.version,
                          rollout_tp_size=batch.rollout_tp_size, rollout_replicas=pool.size,
                          **rollout_metrics(batch.prompts, batch.responses, batch.rewards))), flush=True)


def run(args, config, device):
    import torch
    import torch.distributed as dist

    rank, rollout_ranks = dist.get_rank(), dist.get_world_size() - 1
    tp_size = args.rollout_tp_size if args.rollout_tp_size is not None else rollout_ranks
    if not rollout_ranks or rollout_ranks % tp_size or config.n_head % tp_size:
        raise ValueError("rollout-tp-size must divide both the rollout rank count and n_head")
    if config.dropout or config.vocab_size < 2 or args.prompt_length + args.response_length - 1 > config.block_size:
        raise ValueError("Use dropout=0, at least two vocabulary tokens and enough context for a rollout")
    with ExitStack() as stack:
        session = None
        if rank == 0:
            training = TrainConfig(seed=args.seed, residency=args.residency, learning_rate=args.learning_rate,
                                   min_lr=0, lr_schedule="constant", weight_decay=0, activation_policy="retain")
            session = stack.enter_context(make_session(config, training, device=device))
        replicas, messages = bind_replicas(config, device, tp_size, session.engine if session else None)
        if rank != 0:
            serve_replica(replicas[0], messages, args)
            return

        trainer = Trainer(session, frozen_reference(session, config), args)
        pool = RolloutPool(replicas, messages, trainer, args)
        for replica in range(pool.size):
            pool.refresh(replica)
        evaluate(pool, args)
        schedule = run_async if args.mode == "async" else run_phased
        schedule(pool, trainer, args)
        if pool.versions[0] != trainer.version:
            pool.refresh(0)
        evaluate(pool, args)
        pool.stop()

        if args.save_weights:
            args.save_weights.parent.mkdir(parents=True, exist_ok=True)
            with session.store.weights.export_weights(session.store.entries, trainer.version) as weights:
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
