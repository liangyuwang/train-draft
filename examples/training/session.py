"""NanoGPT's adapter, optimizer policy and drained evaluation over TierWeave.

make_session binds the model's declared blocks once, preserving tied weights,
and initializes the training engine and store. tierweave.training.checkpointing
owns persistence.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import replace
from types import SimpleNamespace

from .config import TrainConfig, optimizer_controls
from .optimizer import model_optimizer_policy


def causal_loss_sum(logits, targets):
    import torch.nn.functional as functional

    return functional.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction="sum")


def bind_blocks(model, activation_policy, *, compile_options=None, keys=None, parallel=False,
                split_blocks=False, duplicate_keys=()):
    """Bind the model's declared calls, including a tied embedding/head."""
    from tierweave.training.adapters import make_parallel_invocation_factory
    from tierweave.training.adapters.contracts import Invocation
    from tierweave.training.adapters.functional import FunctionalBlock
    from .distribution import CanonicalGradientBlock

    canonical = keys or {id(parameter): name for name, parameter in model.named_parameters()}
    factory = make_parallel_invocation_factory() if parallel else None
    calls = []
    for path, module in model.execution_blocks():
        parts = ([(f"{path}.{part.id}", part.module) for part in module.execution_parts()]
                 if split_blocks and path.startswith("blocks.") else [(path, module)])
        for name, part in parts:
            mapping = {key: canonical[id(value)] for key, value in part.named_parameters(remove_duplicate=False)}
            options = dict(activation_policy=activation_policy, compile_options=compile_options)
            call = (factory(name, part, mapping, **options) if factory else
                    Invocation(name, FunctionalBlock(part, mapping, **options)))
            duplicates = set(mapping.values()).intersection(duplicate_keys)
            if duplicates:
                call = replace(call, block=CanonicalGradientBlock(call.block, duplicates))
            calls.append(call)
    return tuple(calls)


def optimizer_configs(model, config: TrainConfig):
    """Return the dense reference's settings from the same logical recipe as training."""
    policy = model_optimizer_policy(model, config)
    return {name: item.optimizer for name, item in policy.assignments.items()}


def progress_state(progress, *, tokens_per_step):
    """The recipe's deterministic schedule and global data-progress contract."""
    from tierweave.training.checkpointing import MappingState

    if type(tokens_per_step) is not int or tokens_per_step < 1:
        raise ValueError("tokens_per_step must be a positive integer")

    def validate_step(step, state):
        if (not isinstance(state, dict) or set(state) != {"step", "consumed_tokens"}
                or any(type(value) is not int or value < 0 for value in state.values())
                or state["step"] != step or state["consumed_tokens"] != step * tokens_per_step):
            raise ValueError("nanoGPT progress must match the checkpoint step and global token count")

    return MappingState(progress, step_validator=validate_step)


@contextmanager
def make_session(model_config, config: TrainConfig, *, device="cpu", rank=0, world_size=1,
                 communicator=None, control_group=None, checkpoint_manager=None, resume=None,
                 compatibility=None, state_providers=None, batch_shape=None,
                 weight_partition="replicated", communication_temporary_bytes=None):
    """Bind local training blocks. batch_shape fixes the global token length and per-DP microbatch size.

    Sharded weights require device fields, an explicit scratch budget and a
    communicator with AG/RS implementations for every parameter replica group.
    """
    import random
    import torch
    from tierweave.runtime import Executor, Residency, TorchBackend
    from tierweave.training import EngineConfig, ParameterLayoutSpec, ParameterSpec, ParameterStore, TrainingEngine
    from tierweave.training import StepBehavior, StepField
    from tierweave.training.adapters import collect_parameter_layouts
    from tierweave.training.optimizers import get_optimizer
    from tierweave.training.optimizers.distributed import OptimizerParameterShard
    from tierweave.training.planning import plan_bucket_layout
    from tierweave.training.checkpointing import ParameterStoreState

    if resume is not None and checkpoint_manager is None:
        raise ValueError("Resume requires a CheckpointManager")
    if state_providers is not None and "store" in state_providers:
        raise ValueError("The nanoGPT session owns the store checkpoint provider")

    from .distribution import (build_local_model, cpu_gradient_topology, local_token_batch,
                               optimizer_partitions, plan_communicator, resolve_parallel, sequence_partition,
                               training_topology)
    parallel = resolve_parallel(config, world_size)
    distributed_blocks = max(parallel.tp, parallel.cp, parallel.ep) > 1
    topology = training_topology(parallel)
    pipelined = parallel.pp > 1 or parallel.virtual_chunks > 1
    sharded = weight_partition == "sharded"
    if (distributed_blocks or pipelined) and communicator is None:
        raise ValueError("Model-parallel training requires a communicator")
    if world_size > 1 and control_group is None and communicator is not None:
        parent = communicator.groups.parent_group
        if parent is not None and str(torch.distributed.get_backend(parent)).lower() == "gloo":
            control_group = parent
    if batch_shape is None:
        batch_shape = (config.batch_size, model_config.block_size)
    if (len(batch_shape) != 2 or any(type(n) is not int or n < 1 for n in batch_shape)
            or batch_shape[1] > model_config.block_size):
        raise ValueError("batch_shape must be a positive (batch, sequence) within model context")
    model, keys, shards, replicas, optimizer_policy = build_local_model(
        model_config, config, parallel, rank, communicator, batch_shape[1], control_group=control_group,
        weight_partition=weight_partition, communication_temporary_bytes=communication_temporary_bytes)
    capacities = {}
    if sharded:
        if type(communication_temporary_bytes) is not int or communication_temporary_bytes <= 0:
            raise ValueError("Sharded weights require positive communication_temporary_bytes")
        capacities["communication_temporary_bytes"] = communication_temporary_bytes
    elif communication_temporary_bytes is not None:
        raise ValueError("communication_temporary_bytes requires sharded weights")
    duplicates = (tuple(k for k, region in shards.items() if not region.is_sharded)
                  if parallel.tp > 1 and not parallel.sequence_parallel and rank % parallel.tp else ())
    split_blocks = sum(degree > 1 for degree in (parallel.tp, parallel.cp, parallel.ep)) > 1
    calls = bind_blocks(model, config.activation_policy, keys=keys, parallel=distributed_blocks,
                        duplicate_keys=duplicates, split_blocks=split_blocks,
                        compile_options={"backend": config.compile_backend} if config.compile_blocks else None)
    block_names = {name for name, _ in model.execution_blocks()}
    if set(config.block_offload) - block_names:
        raise ValueError("block_offload references an unknown execution block")
    policy = {}
    for block, module in model.execution_blocks():
        for key in (keys[id(parameter)] for parameter in module.parameters()):
            placement = config.placement(key, block=block)
            if policy.setdefault(key, placement) != placement:
                raise ValueError("Tied parameter uses require identical offload placement")
    pipeline_layout = None
    locations = {}
    if pipelined:
        from .pipeline import stage_layout
        pipeline_layout = stage_layout(model_config, config, topology, calls)
        stages = pipeline_layout.invocation_stages(rank)
        calls = tuple(call for call in calls if call.id in stages)
        locations = {key: stages[call.id] for call in calls for key in call.block.parameter_keys}
        shards = {key: shards[key] for key in locations}
        replicas = {key: replicas[key] for key in locations}
        policy = {key: policy[key] for key in locations}
    initial = {keys[id(value)]: value.detach() for value in model.parameters() if keys[id(value)] in shards}
    assignments = optimizer_policy.assignments
    optimizers = {key: assignments[region.key].optimizer for key, region in shards.items()}
    specs = {key: ParameterSpec(key, dtype=config.dtype, optimizer=optimizers[key], **{
        **placement, "residency": Residency(placement["residency"])}) for key, placement in policy.items()}
    ready = {}
    for index, call in enumerate(calls):
        for key in call.block.parameter_keys:
            ready[key] = max(ready.get(key, 0), len(calls) - index - 1)
    descriptions = tuple(ParameterLayoutSpec(key, tuple(value.shape), locations.get(key, 0), replicas[key],
        dtype=config.dtype, ready_order=ready[key], **policy[key],
        state_names=get_optimizer(optimizers[key]).plan(tuple(value.shape), optimizers[key]).state_names)
        for key, value in initial.items())
    bindings = []
    for key, shard in shards.items():
        item = assignments[shard.key]
        if item.unit_layout is None and not (shard.is_sharded and item.optimizer.kind == "muon"):
            continue
        group = topology.registry.resolve(f"tp/{rank // parallel.tp}" if parallel.tp > 1 else replicas[key])
        bindings.append(OptimizerParameterShard(shard.key, key, rank, group, shard))
    layouts = collect_parameter_layouts(calls)
    packet = (descriptions, layouts, bindings, tuple(call.sharded_plan if sharded else call.plan for call in calls))
    # The decision depends only on global declarations. An individual stage
    # or expert lane can legitimately contribute no managed bindings.
    if world_size > 1 and (pipelined or distributed_blocks or any(a.unit_layout for a in assignments.values())):
        import torch.distributed as dist
        packets = [None] * world_size
        dist.all_gather_object(packets, packet, group=control_group)
    else:
        packets = [packet]

    def merge_records(records, identity):
        result = {}
        for record in records:
            key = identity(record)
            if result.setdefault(key, record) != record:
                raise ValueError(f"Conflicting training metadata for {key}")
        return tuple(result.values())
    descriptions = merge_records((v for p in packets for v in p[0]), lambda item: item.key)
    layouts = merge_records((v for p in packets for v in p[1]), lambda item: item.name)
    if distributed_blocks:
        descriptions = tuple(sorted(descriptions, key=lambda item: item.key))
    bindings = tuple(binding for p in packets for binding in p[2])
    managed = {binding.logical_key: assignments[binding.logical_key] for binding in bindings}
    replica_groups = tuple(topology.registry.resolve(name) for name in sorted({it.group for it in descriptions}))
    rank_stages = pipeline_layout.rank_stages if pipelined else dict.fromkeys(range(world_size), 0)
    plan = plan_bucket_layout(descriptions, topology.groups(), rank_stages=rank_stages,
        bucket_target_bytes=config.bucket_target_bytes, parameter_layouts=layouts,
        optimizer_shard_groups=optimizer_partitions(replica_groups, config.optimizer_shard_size),
        topology=cpu_gradient_topology(descriptions, world_size),
        optimizer_parameter_shards=bindings,
        optimizer_configs={k: item.optimizer for k, item in managed.items()},
        optimizer_unit_layouts={k: item.unit_layout for k, item in managed.items() if item.unit_layout is not None},
        optimizer_group_bytes=config.optimizer_group_bytes)
    with ExitStack() as stack:
        communicator = stack.enter_context(plan_communicator(plan, communicator))
        store = ParameterStore.from_plan(plan, specs, initial, device=device, rank=rank,
            communicator=communicator, max_pinned_bytes=config.max_pinned_mib << 20,
            optimizer_partition="sliced" if sharded else "bucket", weight_partition=weight_partition,
            optimizer_matrix_batch_bytes=config.optimizer_matrix_batch_bytes,
            optimizer_compile_options={"backend": config.optimizer_compile_backend} if config.compile_optimizer else None)
        stack.callback(store.close)
        checkpoint_states = {"store": ParameterStoreState(store, parameter_shards=shards),
                **({} if state_providers is None else state_providers)}
        model.to("meta")
        model.tie_weights()
        if pipelined:
            model = torch.nn.ModuleList([call.block.module for call in calls])
        del initial
        # Finish all initialization before restoring RNG. The engine then takes
        # its initial training version from the restored, committed store.
        torch.manual_seed(config.seed + rank)
        random.seed(config.seed + rank)
        resume_info = (checkpoint_manager.load(resume, states=checkpoint_states,
            expected_compatibility={} if compatibility is None else compatibility)
            if resume is not None else None)
        from tierweave.training.adapters import parallel_fused_implementations
        from tierweave.training import PipelineConfig
        from tierweave.core import SchedulingPolicy
        from tierweave.core import TensorSpec
        loss_fn = causal_loss_sum
        engine_options = dict(parameter_groups=replicas, parameter_order=plan.parameter_order)
        if pipelined or distributed_blocks:
            boundaries = ()
            if pipelined:
                pipeline_layout = replace(pipeline_layout, topology=communicator.groups.parallel)
                sequence_degree, _ = sequence_partition(parallel, rank)
                shape = (batch_shape[0], batch_shape[1] // sequence_degree, model_config.n_embd)
                boundaries = (TensorSpec(shape, config.dtype),) * (pipeline_layout.logical_stages - 1)
                if topology.stage_of(rank) != parallel.pp - 1:
                    loss_fn = None
            engine_options = dict(pipeline=PipelineConfig(boundaries, plan.placements, layout=pipeline_layout))
            if distributed_blocks:
                engine_options.update(block_plans={i: p[3] for i, p in enumerate(packets)},
                                      scheduling=SchedulingPolicy(capacities))
        def local_batch(tokens, targets):
            if pipelined and tuple(tokens.shape) != batch_shape:
                raise ValueError("Microbatch shape differs from the pipeline boundary")
            if (parallel.sequence_parallel or parallel.cp > 1) and tokens.shape[1] != batch_shape[1]:
                raise ValueError("Sequence-partitioned batches must match the configured global context length")
            tokens, targets = local_token_batch(tokens, targets, parallel, rank)
            if pipelined:
                stage = topology.stage_of(rank)
                return tokens if stage == 0 else None, targets if stage == parallel.pp - 1 else None
            return tokens, targets

        with TorchBackend(device, fused_implementations=parallel_fused_implementations() if distributed_blocks else ()) as backend:
            engine = TrainingEngine(store, calls, Executor(backend, capacities=capacities),
                config=EngineConfig(check_finite=True, max_grad_norm=config.grad_clip or None),
                communicator=communicator, **engine_options,
                behavior=StepBehavior(runtime={k: StepField("float", v) for k, v in optimizer_controls(config).items()}))
            yield SimpleNamespace(model=model, calls=calls, store=store, engine=engine, backend=backend,
                                  optimizer_policy=optimizer_policy,
                                  checkpoint_states=checkpoint_states, resume_info=resume_info, parameter_shards=shards,
                                  pipeline_layout=pipeline_layout, loss_fn=loss_fn, loss_replication=parallel.tp if not parallel.sequence_parallel else 1,
                                  local_batch=local_batch, parallel=parallel)



def propagate_error(error, *, world_size=1, control_group=None, operation="Operation"):
    """Keep dense-DP workers on one branch before the next collective."""
    if world_size == 1:
        if error is not None:
            raise error
        return
    import torch.distributed as dist

    failures = [None] * world_size
    dist.all_gather_object(failures, None if error is None else f"{type(error).__name__}: {error}", group=control_group)
    if any(failures):
        details = "; ".join(f"rank {rank}: {failure}" for rank, failure in enumerate(failures) if failure)
        raise RuntimeError(f"{operation} failed: {details}") from error


def evaluate(session, dataset, config, generator, *, rank=0, world_size=1, control_group=None):
    """No-grad evaluation, one declared block at a time, without storage updates."""
    import torch
    import torch.distributed as dist

    if getattr(session, "pipeline_layout", None) is not None:
        from .pipeline import evaluate_pipeline
        return evaluate_pipeline(session, dataset, config, generator, control_group=control_group)
    flags = [(module, module.training) for module in session.model.modules()]
    totals, failure = [], None
    try:
        session.store.weights.require_drained()
        session.model.eval()
        with torch.no_grad():
            for split in ("train", "val"):
                loss = 0.
                for _ in range(config.eval_batches):
                    tokens, targets = dataset.batch(split, config.batch_size, generator)
                    tokens, targets = session.local_batch(tokens, targets)
                    hidden = tokens.to(session.store.device)
                    for call in session.calls:
                        with session.store.weights.export_weights(call.block.parameter_keys, session.engine.version) as weights:
                            bound = {name: weights[key].to(session.store.device) for name, key in call.block.parameter_names.items()}
                            hidden = torch.func.functional_call(call.block.module, bound, (hidden,), strict=True)
                    loss += float(causal_loss_sum(hidden, targets.to(session.store.device)))
                totals.append(loss)
    except Exception as error:
        failure = error
    finally:
        for module, training in flags:
            module.training = training
    propagate_error(failure, world_size=world_size, control_group=control_group, operation="Evaluation")
    values = torch.tensor(totals, dtype=torch.float64)
    if world_size > 1:
        dist.all_reduce(values, group=control_group)
    denominator = session.parallel.dp * session.loss_replication * config.eval_batches * config.batch_size * dataset.block_size
    return {split: float(value) / denominator for split, value in zip(("train", "val"), values)}


__all__ = ["causal_loss_sum", "bind_blocks", "optimizer_configs", "progress_state", "make_session", "evaluate", "propagate_error"]
