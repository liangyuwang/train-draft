"""Resolve rank ownership and build role groups collectively before the first update."""
from dataclasses import dataclass, replace

from examples.inference.parallel import replica_width, validate_inference_parallel
from examples.parallel import ParallelConfig
from examples.training.config import TrainConfig
from examples.training.distribution import sequence_partition, training_topology


@dataclass(frozen=True)
class Placement:
    trainers: tuple[int, ...]
    replicas: tuple[tuple[int, ...], ...]
    training: TrainConfig
    inference: ParallelConfig
    inference_dtype: str
    colocated: bool


def _ranks(values, world):
    if not isinstance(values, list) or not values or any(type(r) is not int or not 0 <= r < world for r in values):
        raise ValueError("Role ranks must be a nonempty list of valid global ranks")
    if sorted(set(values)) != values:
        raise ValueError("Role ranks must be unique and in ascending global order")
    return tuple(values)


def resolve(args, model, world):
    settings = args.placement
    if settings is None:
        trainers, rollout = (0,), tuple(range(1, world))
        if not rollout:
            raise ValueError("Single-process GRPO requires explicit colocated placement")
    else:
        if not isinstance(settings, dict) or settings.keys() != {"trainer_ranks", "rollout_ranks"}:
            raise ValueError("placement requires trainer_ranks and rollout_ranks")
        trainers, rollout = (_ranks(settings[k], world) for k in ("trainer_ranks", "rollout_ranks"))
    colocated = trainers == rollout
    if set(trainers) & set(rollout) and not colocated:
        raise ValueError("Partially overlapping trainer and rollout ranks are unsupported")
    if set(trainers) | set(rollout) != set(range(world)):
        raise ValueError("Placement must assign every world rank")
    if colocated and args.mode != "sync":
        raise ValueError("Colocated execution requires sync scheduling")
    if len(trainers) > 1 and trainers != tuple(range(len(trainers))):
        raise ValueError("Distributed training requires a contiguous trainer prefix starting at rank zero")

    training = args.training
    actor = training.parallel or ParallelConfig(dp=len(trainers))
    training_topology(actor)
    if actor.ep > 1 and (not model.num_experts or model.num_experts % actor.ep):
        raise ValueError("Training EP requires a uniformly partitionable MoE model")
    if len(trainers) != actor.dp * actor.tp * actor.cp * actor.pp or model.n_head % actor.tp:
        raise ValueError("Trainer ranks must match dp * tp * cp * pp and attention heads must divide across TP")
    degree, _ = sequence_partition(actor, 0)
    if (args.prompt_length + args.response_length - 1) % degree:
        raise ValueError("The causal input length must divide evenly across trainer sequence ranks")
    samples = args.num_prompts * args.group_size
    if samples < actor.dp * training.microbatches:
        raise ValueError("Each trainer DP replica needs a response per microbatch")
    if actor.pp > 1:
        if model.n_layer < actor.pp * actor.virtual_chunks:
            raise ValueError("Pipeline training requires one model layer per physical and virtual stage")
        if model.tie_weights:
            raise ValueError("Pipeline training requires an untied embedding and head")
        if samples % (actor.dp * training.microbatches):
            raise ValueError("Pipeline training requires equal-sized microbatches on every DP replica")
    if actor.virtual_chunks > 1 and (actor.pp < 2 or training.microbatches % actor.pp):
        raise ValueError("Interleaved pipeline training requires pp > 1 and microbatches divisible by pp")
    if args.inference_parallel is None:
        tp = args.rollout_tp_size or len(rollout)
        if len(rollout) % tp:
            raise ValueError("rollout-tp-size must divide the rollout rank count")
        inference = ParallelConfig(tp=tp, dp=len(rollout) // tp)
    else:
        inference = ParallelConfig.from_dict(args.inference_parallel)
        if args.rollout_tp_size is not None and args.rollout_tp_size != inference.tp:
            raise ValueError("rollout-tp-size conflicts with inference.parallel.tp")
    validate_inference_parallel(inference, model)
    width = replica_width(inference)
    if width * inference.dp != len(rollout):
        raise ValueError("Rollout ranks must match inference.dp times the replica width")
    replicas = tuple(rollout[i:i + width] for i in range(0, len(rollout), width))
    return Placement(trainers, replicas, replace(training, parallel=actor), inference, args.inference_dtype, colocated)


def agree_placement(args, model, device, group):
    """Validate on all ranks before rank-dependent subgroup creation or data collectives."""
    import torch.distributed as dist

    placement = error = signature = None
    try:
        placement = resolve(args, model, dist.get_world_size())
        length = args.prompt_length + args.response_length - 1
        if model.dropout or model.vocab_size < 2 or length > model.block_size:
            raise ValueError("Use dropout=0, at least two vocabulary tokens and enough context for a rollout")
        if "num_pages" in args.rollout_runtime:
            capacity = args.rollout_runtime["num_pages"] * args.rollout_runtime.get("page_size", min(length, 16))
            if capacity < length:
                raise ValueError("Rollout KV pages must fit a complete response")
        # Paths and GPU ordinals may differ across hosts. The resolved model,
        # role layouts, schedule and decision to gather an export must agree.
        schedule = {key: value for key, value in vars(args).items()
                    if key not in ("config", "model_config", "save_weights", "rollout_parallel")}
        signature = (model, placement, device.type, schedule, bool(args.save_weights))
    except (ValueError, TypeError) as cause:
        error = str(cause)
    reports = [None] * dist.get_world_size(group)
    dist.all_gather_object(reports, (error, signature), group=group)
    failures = [f"rank {rank}: {message}" for rank, (message, _) in enumerate(reports) if message is not None]
    if failures:
        raise ValueError("Invalid GRPO configuration: " + "; ".join(failures))
    if any(item != reports[0][1] for _, item in reports):
        raise ValueError("GRPO model, role placement, and schedule must agree on all ranks")
    return placement


def training_groups(placement, device):
    """Every world rank participates in subgroup creation, including rollout-only ranks."""
    import torch.distributed as dist
    from tierweave.runtime import Communicator, ProcessGroups

    ranks = placement.trainers
    if len(ranks) == 1:
        return None, None
    topology = training_topology(placement.training.parallel)
    backend = "nccl" if device.type == "cuda" else "gloo"
    parent = dist.new_group(list(ranks), backend=backend)
    control = parent if backend == "gloo" else dist.new_group(list(ranks), backend="gloo")
    communicator = None
    if dist.get_rank() in ranks:
        communicator = Communicator(ProcessGroups.create(topology, backend=backend, parent_group=parent))
    return communicator, control
