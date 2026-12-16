"""A complete nanoGPT update across an explicit, caller-owned participant group.

Each rank independently runs the unsharded PyTorch baseline on the full
global batch. The candidate partitions the same batch and uses real training
plans. Time the second update after priming a new session on the first batch.
The two-rank manifest can be overridden when dp * tp * cp matches the group.
EP partitions independent token lanes. optimizer_shard_size=0 uses the
session's default full replica group.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict, replace
from math import prod
import random

from examples.model.nanogpt import NanoGPTConfig, build_model
from examples.parallel import ParallelConfig
from examples.training.config import TrainConfig
from examples.training.distribution import sequence_partition, training_topology
from examples.training.session import causal_loss_sum, make_session, optimizer_configs
from ._metrics import gpt_metrics
from tierweave.benchmarking import AccuracyCheck, compare_tensors
from tierweave.benchmarking.groups import group_case
from tierweave.benchmarking.backends.torch import validate_device
from tierweave.core.comparison import Trial

from .training_step import _training_bytes


_WORKLOAD = "training.nanogpt.parallel"
_DEFAULTS = dict(global_batch_size=4, sequence_length=8, microbatches=1, vocab_size=17,
                 num_layers=1, num_heads=2, hidden_size=8, num_experts=0, top_k=1,
                 dp=2, tp=1, cp=1, ep=1, sequence_parallel=False, optimizer_shard_size=0)
_ATOL = {"loss": 3e-6, "weight": 3e-6, "master": 3e-6, "first_moment": 1e-7, "second_moment": 1e-10}
_RTOL = 2e-4


def _compare(expected, actual):
    # Select complete logical coordinates on CPU. This keeps extra full-model
    # collectives out of the measured step, including for empty owner ranks.
    for key, atol in _ATOL.items():
        value = expected[key]
        if "weight_indices" in actual and key != "loss":
            indices = actual[f"{key}_indices"]
            expected_count = actual["coverage"][0 if key == "weight" else 1].item()
            if indices.numel() != expected_count or indices.unique().numel() != expected_count:
                yield AccuracyCheck(key, False, "complete, unique field coordinates",
                                    {"expected": expected_count, "actual": indices.numel()})
                continue
            value = value.index_select(0, indices)
        yield compare_tensors(key, value, actual[key], rtol=_RTOL, atol=atol)


def _flat(torch, values, target):
    return (torch.cat([value.detach().to(target).reshape(-1) for value in values])
            if values else torch.empty(0, device=target, dtype=torch.float32))


def _dense_trial(torch, target, model_config, config, steps, *, independent=False):
    """Unsharded, tied model with per-parameter decay and dense global batches."""
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.default_generator.manual_seed(config.seed)
        model = build_model(model_config, attention="eager" if independent else "sdpa")
    model.to(target).train()
    model.tie_weights()
    initial = {key: value.detach().clone() for key, value in model.named_parameters()}
    parameters = dict(model.named_parameters())
    policies = optimizer_configs(model, config)
    batches = tuple(tuple((x.to(target), y.to(target)) for x, y in step) for step in steps)
    optimizer = None
    moments = {}

    def advance(index):
        model.zero_grad(set_to_none=True)
        total = torch.zeros((), dtype=torch.float32, device=target)
        with torch.enable_grad():
            for x, y in batches[index]:
                logits = model(x)
                if independent:
                    loss = torch.nn.functional.nll_loss(logits.log_softmax(-1).transpose(1, 2), y, reduction="sum")
                else:
                    loss = causal_loss_sum(logits, y)
                scaled = loss / (y.numel() * config.microbatches)
                scaled.backward()
                total += scaled.detach()
        for value in parameters.values():
            if value.grad is None:  # An idle expert contributes a zero gradient.
                value.grad = torch.zeros_like(value)
        torch.nn.utils.clip_grad_norm_(parameters.values(), config.grad_clip)
        if independent:
            with torch.no_grad():
                for key, value in parameters.items():
                    p = policies[key]
                    first, second = moments[key]
                    first.mul_(p.beta1).add_(value.grad, alpha=1 - p.beta1)
                    second.mul_(p.beta2).addcmul_(value.grad, value.grad, value=1 - p.beta2)
                    mean = first / (1 - p.beta1 ** (index + 1))
                    variance = second / (1 - p.beta2 ** (index + 1))
                    value.mul_(1 - p.lr * p.weight_decay).addcdiv_(mean, variance.sqrt() + p.eps, value=-p.lr)
        else:
            optimizer.step()
        return total

    def reset():
        nonlocal optimizer
        with torch.no_grad():
            for key, value in parameters.items():
                value.copy_(initial[key])
        if independent:
            for key, value in parameters.items():
                moments[key] = torch.zeros_like(value), torch.zeros_like(value)
        else:
            optimizer = torch.optim.AdamW(
                [{"params": [p], "weight_decay": policies[k].weight_decay} for k, p in parameters.items()],
                lr=config.learning_rate, betas=(config.beta1, config.beta2), foreach=False, fused=False)
        advance(0)

    def observe(loss):
        if not independent:
            for key, value in parameters.items():
                state = optimizer.state[value]
                moments[key] = state["exp_avg"], state["exp_avg_sq"]
        weights = _flat(torch, parameters.values(), target)
        return {"loss": loss, "weight": weights, "master": weights,
                "first_moment": _flat(torch, [pair[0] for pair in moments.values()], target),
                "second_moment": _flat(torch, [pair[1] for pair in moments.values()], target)}

    def resource_bytes(results):
        # A single set of parameters serves as compute and master weights.
        return {"observed": {f"tensor.{key}": results[key].nbytes
                             for key in ("master", "first_moment", "second_moment")}}

    return Trial(lambda: advance(1), reset=reset, observe=observe, resource_bytes=resource_bytes)


def _owner_intervals(store, shards, offsets, rank):
    """Derive expected coverage independently of the tensors being observed."""
    plan = store.layout_plan
    groups = {g.name: g.ranks for g in plan.groups}
    local = [p for p in plan.placements if rank in groups[p.group]]
    if set(store.entries) != {p.key for p in local} or store.entries.keys() != shards.keys():
        raise ValueError("Incomplete local parameter coverage")
    sliced = store.sliced_plan
    if sliced is None:
        return {p.key: (0, prod(p.shape)) for p in local if p.owner_for(rank) == rank}

    # Reconstruct each stage's independent rank cuts from the base buckets.
    # Only valid elements advance this rank's shared master/state offsets.
    total = sum(stop - start for start, stop in offsets.values())
    if (sum(prod(p.shape) for p in plan.placements) != total
            or any(shards[p.key].local_shape != p.shape for p in local)
            or any(s.key not in offsets or prod(s.global_shape) != offsets[s.key][1] - offsets[s.key][0]
                   for s in shards.values())
            or (len(local) == len(plan.placements) and set(offsets) != {s.key for s in shards.values()})):
        raise ValueError("Incomplete sliced model coverage")
    segments = {}
    for bucket in plan.buckets:
        if rank in groups[bucket.group]:
            segments.setdefault((bucket.stage, bucket.group), []).extend(bucket.regions)
    expected, transfers, base = [], [], 0
    for (stage, group), regions in segments.items():
        ranks = groups[group]
        size = sum(r.numel for r in regions)
        width = (size + len(ranks) - 1) // len(ranks)
        transfers.append((stage, group, ranks, width))
        left = ranks.index(rank) * width
        cursor = 0
        for region in regions:
            start, stop = max(left, cursor), min(left + width, cursor + region.numel)
            if start < stop:
                expected.append((region.key, start - cursor, stop - cursor, base + start - left))
            cursor += region.numel
        base += max(0, min(size - left, width))
    observed = [(part.key, part.start, part.stop, part.offset) for part in sliced.slices(rank)]
    if observed != expected or transfers != [(t.stage, t.group, t.ranks, t.width) for t in sliced.for_rank(rank)]:
        raise ValueError("Incorrect optimizer slice coverage")
    return {key: (start, stop) for key, start, stop, _ in expected}


def _published(torch, session, offsets, target, rank, result):
    loss, version = result
    store = session.store
    if version != 2 or session.engine.version != version:
        raise ValueError("Expected one prime and one measured update")
    store.weights.require_drained()
    store.weights.require_version(version)
    intervals = _owner_intervals(store, session.parameter_shards, offsets, rank)
    fields = {name: [] for name in _ATOL if name != "loss"}
    coordinates = {name: [] for name in fields}
    with store.weights.export_weights(store.entries, version) as published:
        for key, entry in store.entries.items():
            region = session.parameter_shards[key]
            start, end = offsets[region.key]
            indices = torch.arange(start, end, device=target).reshape(region.global_shape)
            if region.is_sharded:
                indices = torch.cat([indices.narrow(region.axis, a, b - a) for a, b in region.ranges], dim=region.axis)
            if published[key].shape != indices.shape:
                raise ValueError(f"Incorrect publication shape for {key}")
            coordinates["weight"].append(indices)
            fields["weight"].append(published[key])
            owner = key in intervals
            states = {"first_moment", "second_moment"} if owner else set()
            if owner != (entry.master is not None) or entry.optimizer_state.keys() != states:
                raise ValueError(f"Incorrect AdamW ownership for {key}")
            if owner:
                if entry.optimizer_step != version or entry.master_version != version:
                    raise ValueError(f"Incomplete optimizer update for {key}")
                if store.sliced_plan is not None:
                    start, stop = intervals[key]
                    indices = indices.flatten()[start:stop]
                for name in ("master", "first_moment", "second_moment"):
                    value = entry.master if name == "master" else entry.optimizer_state[name]
                    if value.shape != indices.shape or value.dtype != torch.float32:
                        raise ValueError(f"Incorrect {name} shape or dtype for {key}")
                    fields[name].append(value)
                    coordinates[name].append(indices)
        values = {key: _flat(torch, tensors, target) for key, tensors in fields.items()}
    coverage = (sum(prod(shard.local_shape) for shard in session.parameter_shards.values()),
                sum(stop - start for start, stop in intervals.values()))
    return {"loss": loss, **values, "coverage": torch.tensor(coverage, device=target),
            **{f"{name}_indices": _flat(torch, parts, target).long() for name, parts in coordinates.items()}}


def _parallel_trial(torch, target, model_config, config, steps, group, rank, size):
    import torch.distributed as dist
    from tierweave.runtime import Communicator, ProcessGroups
    from tierweave.training import Microbatch

    parallel = config.parallel
    replica = rank // (parallel.tp * parallel.cp)
    start = replica * config.batch_size
    scale = 1 / (config.batch_size * parallel.dp * config.microbatches * model_config.block_size)
    # Only global coordinates survive setup. The measured session constructs
    # and shards its own independently seeded model.
    offsets = {}
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        position = 0
        for key, value in build_model(model_config).named_parameters():
            offsets[key] = position, position + value.numel()
            position += value.numel()

    resources, current = ExitStack(), ExitStack()
    communicator = session = measured = None

    def open_groups():
        nonlocal communicator
        groups = ProcessGroups.create(training_topology(parallel), backend=dist.get_backend(group),
                                      parent_group=None if group is dist.group.WORLD else group)
        resources.callback(groups.close)
        resources.callback(current.close)
        communicator = Communicator(groups)

    def batches(index):
        def local(value):
            return value.narrow(0, start, config.batch_size).to(target)

        return tuple(Microbatch(*session.local_batch(local(x), local(y))) for x, y in steps[index])

    def update(data):
        return session.engine.train_step(data, causal_loss_sum, loss_scale=scale, control_group=group)

    def reset():
        nonlocal session, measured
        current.close()
        # The session owns its engine version and calls both random.seed and
        # torch.manual_seed. Restore the host and accelerator RNGs on failure too.
        state = random.getstate()
        try:
            devices = range(torch.cuda.device_count()) if torch.cuda.is_initialized() else []
            with torch.random.fork_rng(devices=devices), torch.device("cpu"):
                session = current.enter_context(make_session(
                    model_config, config, device=target, rank=rank, world_size=size,
                    communicator=communicator, control_group=group))
        finally:
            random.setstate(state)
        update(batches(0))
        measured = batches(1)

    def run():
        result = update(measured)
        loss = torch.tensor(result.local_loss / session.loss_replication, dtype=torch.float32, device=target)
        dist.all_reduce(loss, group=group)
        return loss, result.version

    def observe(result):
        return _published(torch, session, offsets, target, rank, result)

    return Trial(run, start=open_groups, reset=reset, observe=observe, close=resources.close,
                 resource_bytes=lambda _: _training_bytes(session.store))


def parallel_training_case(*, device="cpu", seed=2026, process_group=None, **settings):
    """Compare one complete FP32 nanoGPT training step on identical global tokens."""
    validate_device(device)
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Expected seed in [0, 2**63)")
    if any(key not in _DEFAULTS or type(value) is not type(_DEFAULTS[key]) for key, value in settings.items()):
        raise ValueError(f"Expected training settings matching {_DEFAULTS}")
    options = {**_DEFAULTS, **settings}
    parallel = ParallelConfig(**{key: options[key] for key in ("dp", "tp", "cp", "ep", "sequence_parallel")})
    world = parallel.dp * parallel.tp * parallel.cp
    if world < 2:
        raise ValueError("Expected a distributed training layout")
    model = NanoGPTConfig(vocab_size=options["vocab_size"], block_size=options["sequence_length"],
                          n_layer=options["num_layers"], n_head=options["num_heads"], n_embd=options["hidden_size"],
                          num_experts=options["num_experts"], top_k=options["top_k"])
    if model.n_head % parallel.tp or model.block_size % sequence_partition(parallel, 0)[0]:
        raise ValueError("Training heads and tokens must divide evenly across their parallel axes")
    if parallel.ep > 1 and (world % parallel.ep or not model.num_experts or model.num_experts % parallel.ep
                            or (parallel.tp > 1 and not parallel.sequence_parallel)):
        raise ValueError("Training EP requires equal expert partitions and independent token lanes")
    shard = options["optimizer_shard_size"]
    copies = world, world // parallel.tp, world // parallel.ep
    if not 0 <= shard <= world or (shard and any(s > shard and s % shard for s in copies)):
        raise ValueError("optimizer_shard_size must partition each applicable replica group")
    batch, micro = options["global_batch_size"], options["microbatches"]
    if min(batch, micro) < 1 or batch % (parallel.dp * micro):
        raise ValueError("Global batch must be divisible by DP times microbatches")
    config = TrainConfig(parallel=parallel, batch_size=batch // (parallel.dp * micro), microbatches=micro,
                         seed=seed, optimizer_shard_size=shard or None, grad_clip=.1, learning_rate=.001)

    def prepare(name, group, target, rank, size, precision, seed):
        import torch
        import torch.distributed as dist

        if world != size or tuple(dist.get_process_group_ranks(group)) != tuple(range(world)):
            return f"Training layout requires participants with global ranks 0..{world - 1}"
        if torch.get_default_dtype() != torch.float32:
            return "Training requires FP32 model initialization"
        generator = torch.Generator(device="cpu").manual_seed(seed + 1)
        tokens = torch.randint(model.vocab_size, (2, micro, batch // micro, model.block_size + 1),
                               generator=generator, device="cpu")
        steps = tuple(tuple((x[:, :-1].contiguous(), x[:, 1:].contiguous()) for x in token) for token in tokens)
        if name == "tierweave":
            return _parallel_trial(torch, target, model, config, steps, group, rank, size)
        trial = _dense_trial(torch, target, model, config, steps)
        if name != "reference":
            return trial

        def formula():
            check = _dense_trial(torch, target, model, config, steps, independent=True)
            check.reset()
            return check.observe(check.run())

        return replace(trial, formula=formula)

    conditions = {**options, "model": asdict(model), "dtype": "float32", "measured_step": 2,
                  "lr": config.learning_rate, "grad_clip": config.grad_clip, "field_atol": _ATOL}
    case = group_case(operation=_WORKLOAD, baseline="torch_adamw", candidates=("tierweave",),
                      seed=seed, device=device, reference_dtype="float32", performance_baseline="torch_adamw",
                      process_group=process_group, conditions=conditions, prepare=prepare,
                      metrics=gpt_metrics(model.to_gpt_config(), batch, mode="training",
                                          num_experts=model.num_experts, top_k=model.top_k),
                      timing_scope="second nanoGPT forward, backward, clipping and AdamW step with global mean loss",
                      rtol=_RTOL, atol=_ATOL["weight"])
    return replace(case, compare_reference=lambda ref, obs: _compare(ref[1], obs[0]),
                   compare=lambda ref, obs: _compare(ref[0], obs))


def register_parallel_training(registry):
    def build(point, *, seed, device):
        return parallel_training_case(seed=seed, device=device, **point.definition.parameters)

    def validate(point):
        spec = point.definition
        if spec.variable is not None or spec.baseline != "torch_adamw":
            raise ValueError("Parallel training requires a named torch_adamw baseline")
        if set(spec.parameters) - _DEFAULTS.keys():
            raise ValueError("Unexpected parallel training parameter")
        build(point, seed=0, device="cpu")

    registry.register(_WORKLOAD, build, validate=validate, candidates=("tierweave",), distributed=True,
                      optional_parameters={key: type(value) for key, value in _DEFAULTS.items()})
