"""Online group-relative policy optimization for nanoGPT on a token copying task.

torchrun --standalone --nproc-per-node=2 -m examples.grpo.train
Configure training and rollout rank sets with --config. Disjoint roles support
sync, semi-async and async scheduling. Colocated roles alternate synchronously.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path

from examples.model.nanogpt import NanoGPTConfig
from examples.outputs import check_export_args
from examples.parallel import load_role_sections
from examples.placement import local_phase, training_groups
from examples.training.config import TrainConfig
from examples.training.session import make_session
from examples.weight_handoff import Snapshot, bind_replicas, prepare_weight_export

from .policy import frozen_reference, policy_steps
from .async_schedule import run_async
from .phased import run_phased
from .rollout import Rollout
from .placement import agree_placement
from .workers import RolloutPool, serve_replica


DEFAULT_MODEL_CONFIG = NanoGPTConfig(vocab_size=8, block_size=16, n_layer=1, n_head=2, n_embd=32)


def parse_args(argv=None):
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--config", type=Path, help="JSON containing training, inference and grpo role sections")
    path = selector.parse_known_args(argv)[0].config
    sections = load_role_sections(path, "grpo") if path else {}
    settings, train_values, inference = (sections.get(role, {}) for role in ("grpo", "training", "inference"))
    parser = argparse.ArgumentParser(description=__doc__, parents=[selector])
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
    parser.add_argument("--policy-epochs", type=int, default=2, help="Optimizer steps on each frozen rollout batch")
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8, help="Independent responses sampled per prompt")
    parser.add_argument("--prompt-length", type=int, default=3)
    parser.add_argument("--response-length", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-weights", type=Path, help="Write final canonical CPU compute weights for load_weights")
    allowed = {a.dest for a in parser._actions} - {"help", "config"}
    if set(settings) - allowed - {"placement"}:
        parser.error(f"Unknown GRPO fields: {sorted(set(settings) - allowed - {'placement'})}")
    runtime_options = ("page_size", "num_pages", "max_batch_size", "prefill_chunk_size")
    unknown = inference.keys() - {"dtype", "parallel", "device", "threads", *runtime_options}
    if unknown:
        parser.error(f"Unsupported GRPO rollout settings: {sorted(unknown)}")
    for name in (*runtime_options, "threads"):
        if name in inference and (type(inference[name]) is not int or inference[name] < 1):
            parser.error(f"inference.{name} must be a positive integer")
    shared = {key: train_values[key] for key in ("seed", "residency", "learning_rate") if key in train_values}
    parser.set_defaults(**{"device": inference.get("device", "cpu"), **shared, **settings})
    args = parser.parse_args(argv)
    check_export_args(parser, args.save_weights, (args.config, args.model_config))
    args.rollout_runtime = {k: inference[k] for k in runtime_options if k in inference}
    args.threads = inference.get("threads", int(os.environ.get("OMP_NUM_THREADS", "1")))
    for key in ("rounds", "policy_epochs", "num_prompts", "group_size", "prompt_length", "response_length",
                "seed", "rollout_tp_size", "max_staleness"):
        value = getattr(args, key)
        if value is None and key in ("rollout_tp_size", "max_staleness"):
            continue
        if type(value) is not int:
            parser.error(f"grpo.{key} must be an integer")
    for key in ("clip_eps", "kl_beta", "learning_rate"):
        if type(getattr(args, key)) not in (int, float):
            parser.error(f"grpo.{key} must be numeric")
    args.placement = settings.get("placement")
    args.training = TrainConfig(**{**dict(min_lr=0, lr_schedule="constant", weight_decay=0, activation_policy="retain", microbatches=1),
                                  **train_values, "seed": args.seed, "residency": args.residency,
                                  "learning_rate": args.learning_rate})
    args.inference_parallel = inference.get("parallel")
    args.inference_dtype = inference.get("dtype", args.training.dtype)
    if args.inference_dtype not in ("float32", "float16", "bfloat16"):
        parser.error("Inference dtype must be float32, float16 or bfloat16")
    if args.device not in ("cpu", "cuda"):
        parser.error("GRPO device must be cpu or cuda")
    if args.mode not in ("sync", "semi-async", "async"):
        parser.error("mode must be sync, semi-async or async")
    if min(args.rounds, args.policy_epochs, args.num_prompts, args.prompt_length, args.response_length) < 1:
        parser.error("Round, epoch, prompt and length counts must be positive")
    if args.group_size < 2 or args.seed < 0:
        parser.error("Group size must be at least two and seed must be nonnegative")
    if not (0 <= args.clip_eps < 1 and math.isfinite(args.kl_beta) and args.kl_beta >= 0):
        parser.error("Expected clip-eps in [0, 1) and nonnegative finite kl-beta")
    if args.learning_rate == 0 and not any(group.learning_rate > 0 for group in args.training.lr_groups.values()):
        parser.error("GRPO requires a positive learning rate for the main schedule or a named group")
    if args.rollout_tp_size is not None and args.rollout_tp_size < 1:
        parser.error("rollout-tp-size must be positive")
    if args.max_staleness is None:
        args.max_staleness = args.policy_epochs
    if args.max_staleness < 0:
        parser.error("max-staleness must be nonnegative")
    return args


def rollout_metrics(prompts, responses, rewards):
    correct = responses == prompts[:, -1, None, None]
    return {"mean_reward": rewards.mean().item(), "copy_accuracy": correct.float().mean().item()}


class Trainer:
    def __init__(self, session, args, placement, rank, control):
        self.session, self.reference, self.args = session, frozen_reference(session), args
        self.placement, self.rank, self.control = placement, rank, control
        self.primary = rank == placement.trainers[0]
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
        updates = policy_steps(self, prompts, responses, old_log_probs, rewards)
        self.round += 1
        if not self.primary:
            return
        print(json.dumps(dict(event="round", mode=self.args.mode, round=self.round, replica=replica,
                              trainer_version=start, behavior_version=min(versions), behavior_versions=versions,
                              policy_lag=lag, updates=updates, **rollout_metrics(prompts, responses, rewards))),
              flush=True)


def evaluate(pool, args):
    # The same replica and seed are used for the initial and final policy.
    pool.submit(0, seed=args.seed, num_prompts=args.num_prompts)
    _, batch = pool.receive(0)
    if pool.trainer.primary:
        report_evaluation(batch, args, pool.size)


def report_evaluation(batch, args, replica_count):
    print(json.dumps(dict(event="evaluation", mode=args.mode, version=batch.version,
                          rollout_tp_size=batch.rollout_tp_size, rollout_replicas=replica_count,
                          **rollout_metrics(batch.prompts, batch.responses, batch.rewards))), flush=True)


def run(args, config, device):
    import torch.distributed as dist
    from tierweave.training import weight_source
    from .colocated import run_colocated

    rank = dist.get_rank()
    world = dist.group.WORLD if dist.get_backend() == "gloo" else dist.new_group(backend="gloo")
    placement = agree_placement(args, config, device, world)
    if args.save_weights:
        inputs = prepare_weight_export(args.save_weights, (args.config, args.model_config),
                                       placement.trainers[0], world)
    args.rollout_parallel = placement.inference
    if device.type == "cuda":
        import torch
        from tierweave.runtime import prepare_nccl_environment
        torch.cuda.set_device(device)
        prepare_nccl_environment()
    communicator, control = training_groups(placement, device)
    with ExitStack() as stack:
        if communicator is not None:
            stack.callback(communicator.groups.close)
        session = source = None
        setup_error = None
        if rank in placement.trainers:
            try:
                batch_size = args.num_prompts * args.group_size // placement.training.parallel.dp
                microbatch_size = batch_size // placement.training.microbatches
                session = stack.enter_context(make_session(config, placement.training, device=device,
                    rank=placement.trainers.index(rank), world_size=len(placement.trainers),
                    communicator=communicator, control_group=control,
                    batch_shape=(microbatch_size, args.prompt_length + args.response_length - 1)))
                source = weight_source(session.engine, participant=rank, parameter_shards=session.parameter_shards)
            except Exception as cause:
                setup_error = f"{type(cause).__name__}: {cause}"
        errors = [None] * dist.get_world_size(world)
        dist.all_gather_object(errors, setup_error, group=world)
        if any(errors):
            details = ", ".join(f"rank {rank}: {error}" for rank, error in enumerate(errors) if error)
            raise RuntimeError(f"GRPO trainer setup failed: {details}")
        replicas = bind_replicas(config, device, placement, source)
        if session is None:
            serve_replica(replicas[0], world, args)
        else:
            trainer = Trainer(session, args, placement, rank, control)
            snapshot = Snapshot(source, control) if placement.colocated or args.save_weights else None
            if placement.colocated:
                index = next(i for i, ranks in enumerate(placement.replicas) if rank in ranks)
                run_colocated(trainer, placement, index, replicas[0].adapter, snapshot, config, report_evaluation)
            else:
                pool = RolloutPool(replicas, world, trainer, args)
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
            # Rollout-only ranks join after stop, outside the trainer group.
            with local_phase("Export actor weights", dist.get_world_size(world), control_group=world):
                if session is not None:
                    snapshot.save(trainer.version, args.save_weights, placement.trainers[0], inputs=inputs)


def main():
    args = parse_args()
    import torch
    import torch.distributed as dist

    config = DEFAULT_MODEL_CONFIG if args.model_config is None else NanoGPTConfig.from_json(args.model_config)
    if "RANK" not in os.environ:
        raise SystemExit("Launch with torchrun --standalone --nproc-per-node=N -m examples.grpo.train")
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.set_num_threads(args.threads)
    dist.init_process_group("gloo")
    try:
        run(args, config, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
