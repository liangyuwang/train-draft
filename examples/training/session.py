"""NanoGPT's adapter, optimizer policy and drained evaluation over TierWeave.

make_session binds the model's declared blocks once, preserving tied weights,
and initializes the training engine and store. tierweave.training.checkpointing
owns persistence.
"""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

from examples.model.nanogpt import build_model
from .config import TrainConfig


def causal_loss_sum(logits, targets):
    import torch.nn.functional as functional

    return functional.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction="sum")


def bind_blocks(model, activation_policy, *, compile_options=None):
    """Explicit example adapter: shared embedding/head accumulate into one key."""
    from tierweave.training.adapters.contracts import Invocation
    from tierweave.training.adapters.functional import FunctionalBlock

    canonical = {id(parameter): name for name, parameter in model.named_parameters()}
    calls = []
    for path, module in model.execution_blocks():
        names = {name: canonical[id(parameter)] for name, parameter in module.named_parameters(remove_duplicate=False)}
        calls.append(Invocation(path, FunctionalBlock(module, names, activation_policy=activation_policy,
                                                     compile_options=compile_options)))
    return tuple(calls)


def optimizer_configs(model, config: TrainConfig):
    from tierweave.training.optimizers import RuntimeOptimizerConfig

    # Embeddings (including the tied output table), untied heads, RMS scales and
    # biases use AdamW. Only internal attention/FFN matrices select Muon.
    return {name: RuntimeOptimizerConfig(
        kind="muon" if config.optimizer == "muon" and name.startswith("blocks.") and value.ndim == 2 else "adamw",
        lr=config.learning_rate, weight_decay=config.weight_decay if value.ndim >= 2 else 0.,
        beta1=config.beta1, beta2=config.beta2, bindings={"lr": "optimizer.lr"},
    ) for name, value in model.named_parameters()}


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
                 communicator=None, checkpoint_manager=None, resume=None,
                 compatibility=None, state_providers=None):
    import random
    import torch
    from tierweave.core import GroupSpec
    from tierweave.core.parameter_sharding import ParameterShard
    from tierweave.runtime import Executor, Residency, TorchBackend
    from tierweave.training import EngineConfig, ParameterLayoutSpec, ParameterSpec, ParameterStore, TrainingEngine
    from tierweave.training import StepBehavior, StepField
    from tierweave.training.adapters import collect_parameter_layouts
    from tierweave.training.optimizers import OptimizerUnitLayout, get_optimizer
    from tierweave.training.optimizers.distributed import OptimizerParameterShard
    from tierweave.training.planning import plan_bucket_layout
    from tierweave.training.checkpointing import ParameterStoreState

    if resume is not None and checkpoint_manager is None:
        raise ValueError("Resume requires a CheckpointManager")
    if state_providers is not None and "store" in state_providers:
        raise ValueError("The nanoGPT session owns the store checkpoint provider")

    # Every DP rank starts from identical FP32 values; dropout RNG is reseeded
    # independently after setup, while batch RNG lives in separate generators.
    torch.manual_seed(config.seed)
    model = build_model(model_config, attention=config.attention)
    calls = bind_blocks(model, config.activation_policy,
                        compile_options={"backend": config.compile_backend} if config.compile_blocks else None)
    initial = {name: parameter.detach() for name, parameter in model.named_parameters()}
    optimizers = optimizer_configs(model, config)
    replica = GroupSpec("dp", "replica", tuple(range(world_size)))
    unit_layouts = {}
    if config.optimizer == "muon" and config.muon_unit == "head":
        for index in range(model_config.n_layer):
            for suffix, axis in (("qkv", 0), ("projection", 1)):
                unit_layouts[f"blocks.{index}.attention.{suffix}.weight"] = OptimizerUnitLayout(
                    axis, model_config.n_embd // model_config.n_head)
    bindings = tuple(OptimizerParameterShard(key, key, member, replica,
                     ParameterShard(key, tuple(initial[key].shape)))
                     for key in unit_layouts for member in replica.ranks)
    specs = {key: ParameterSpec(key, dtype=config.dtype, residency=Residency(config.residency), optimizer=optimizer,
                                gradient_reduction_device=config.gradient_reduction_device)
             for key, optimizer in optimizers.items()}
    # The shared table is ready only after its earliest forward use has retired.
    ready = {}
    for index, call in enumerate(calls):
        for key in call.block.parameter_keys:
            ready[key] = max(ready.get(key, 0), len(calls) - index - 1)
    descriptions = [ParameterLayoutSpec(key, tuple(value.shape), 0, replica.name,
        dtype=config.dtype, residency=config.residency, ready_order=ready[key],
        gradient_reduction_device=config.gradient_reduction_device,
        state_names=get_optimizer(optimizers[key]).plan(tuple(value.shape), optimizers[key]).state_names)
        for key, value in initial.items()]
    plan = plan_bucket_layout(descriptions, (replica,), rank_stages=dict.fromkeys(replica.ranks, 0),
        bucket_target_bytes=config.bucket_target_bytes, parameter_layouts=collect_parameter_layouts(calls),
        optimizer_parameter_shards=bindings, optimizer_configs={key: optimizers[key] for key in unit_layouts},
        optimizer_unit_layouts=unit_layouts, optimizer_group_bytes=config.optimizer_group_bytes)
    store = ParameterStore.from_plan(plan, specs, initial, device=device, rank=rank,
        communicator=communicator, max_pinned_bytes=config.max_pinned_mib << 20,
        optimizer_matrix_batch_bytes=config.optimizer_matrix_batch_bytes,
        optimizer_compile_options={"backend": config.optimizer_compile_backend} if config.compile_optimizer else None)
    try:
        checkpoint_states = {"store": ParameterStoreState(store, parameter_shards={
            key: ParameterShard(key, tuple(value.shape)) for key, value in initial.items()}),
            **({} if state_providers is None else state_providers)}
        model.to("meta")
        model.tie_weights()
        del initial
        # Finish all initialization before restoring RNG. The engine then takes
        # its initial training version from the restored, committed store.
        torch.manual_seed(config.seed + rank)
        random.seed(config.seed + rank)
        resume_info = (checkpoint_manager.load(resume, states=checkpoint_states,
            expected_compatibility={} if compatibility is None else compatibility)
            if resume is not None else None)
        with TorchBackend(device) as backend:
            engine = TrainingEngine(store, calls, Executor(backend),
                config=EngineConfig(check_finite=True, max_grad_norm=config.grad_clip or None),
                communicator=communicator, parameter_groups={key: replica.name for key in store.entries},
                parameter_order=plan.parameter_order,
                behavior=StepBehavior(runtime={"optimizer.lr": StepField("float", config.learning_rate)}))
            yield SimpleNamespace(model=model, calls=calls, store=store, engine=engine, backend=backend,
                                  checkpoint_states=checkpoint_states, resume_info=resume_info)
    finally:
        store.close()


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
                    hidden = tokens.to(session.store.device)
                    for call in session.calls:
                        weights = {name: session.store.entries[key].backing.to(session.store.device)
                                   for name, key in call.block.parameter_names.items()}
                        hidden = torch.func.functional_call(call.block.module, weights, (hidden,), strict=True)
                        del weights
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
    denominator = world_size * config.eval_batches * config.batch_size * dataset.block_size
    return {split: float(value) / denominator for split, value in zip(("train", "val"), values)}


__all__ = ["causal_loss_sum", "bind_blocks", "optimizer_configs", "progress_state", "make_session", "evaluate", "propagate_error"]
