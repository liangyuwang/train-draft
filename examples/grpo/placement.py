"""Resolve rank ownership and build role groups collectively before the first update."""
from examples.placement import StudentPlacement, colocated_student, inference_replicas, rank_list, training_layout
from examples.parallel import ParallelConfig


def resolve(args, model, world):
    settings = args.placement
    if settings is None:
        trainers, rollout = (0,), tuple(range(1, world))
        if not rollout:
            raise ValueError("Single-process GRPO requires explicit colocated placement")
    else:
        if not isinstance(settings, dict) or settings.keys() != {"trainer_ranks", "rollout_ranks"}:
            raise ValueError("placement requires trainer_ranks and rollout_ranks")
        trainers, rollout = (rank_list(settings[k], world) for k in ("trainer_ranks", "rollout_ranks"))
    colocated = colocated_student(trainers, rollout)
    if set(trainers) | set(rollout) != set(range(world)):
        raise ValueError("Placement must assign every world rank")
    if colocated and args.mode != "sync":
        raise ValueError("Colocated execution requires sync scheduling")
    training = training_layout(args.training, model, trainers,
                               input_length=args.prompt_length + args.response_length - 1,
                               samples=args.num_prompts * args.group_size)
    if args.inference_parallel is None:
        tp = args.rollout_tp_size or len(rollout)
        if len(rollout) % tp:
            raise ValueError("rollout-tp-size must divide the rollout rank count")
        inference = ParallelConfig(tp=tp, dp=len(rollout) // tp)
    else:
        inference = ParallelConfig.from_dict(args.inference_parallel)
        if args.rollout_tp_size is not None and args.rollout_tp_size != inference.tp:
            raise ValueError("rollout-tp-size conflicts with inference.parallel.tp")
    replicas = inference_replicas(inference, model, rollout)
    return StudentPlacement(trainers, replicas, training, inference, args.inference_dtype, colocated)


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
