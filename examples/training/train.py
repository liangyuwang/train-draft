"""Train the RMSNorm nanoGPT recipe with TierWeave, with declared model and data parallelism.

examples.model.nanogpt defines the model. config.py validates training settings,
session.py builds the engine, and data.py samples tokens.
tierweave.training.checkpointing persists runs.
Use --help for overrides. Nothing downloads data or installs dependencies.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields
import json
import math
import os
from pathlib import Path
from time import perf_counter

from examples.model.nanogpt import NanoGPTConfig
from examples.parallel import ParallelConfig, load_role_config
from .config import TrainConfig, learning_rate, resume_contract
from .distribution import resolve_parallel, training_topology


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "model" / "nanogpt" / "configs" / "smoke.json",
                        help="Shared model configuration JSON")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("configs") / "smoke.json",
                        help="Training configuration JSON")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--data-dir", type=Path, help="Prepared uint16 train.bin/val.bin directory; omitted uses synthetic data")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/nanogpt"),
                        help="Use a new run directory unless resuming its latest checkpoint")
    parser.add_argument("--resume", type=Path,
                        help="Run or checkpoint step directory. Use a new --out-dir for older steps")
    defaults = TrainConfig()
    structured = {"parallel", "offload", "block_offload", "optimizer_shard_size"}
    for name in ("dp", "tp", "pp", "cp", "ep", "virtual_chunks"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=int)
    parser.add_argument("--sequence-parallel", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--offload", nargs="*", choices=("master_weight", "weight", "grad", "optim_state"))
    parser.add_argument("--optimizer-shard-size", type=int)
    for field in fields(TrainConfig):
        if field.name in structured:
            continue
        value = getattr(defaults, field.name)
        argument = "--" + field.name.replace("_", "-")
        if type(value) is bool:
            parser.add_argument(argument, action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument(argument, type=type(value), default=None)
    for name in ("vocab_size", "block_size", "n_layer", "n_head", "n_embd", "num_experts", "top_k"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--bias", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--tie-weights", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args(argv)
    try:
        training = {field.name: getattr(args, field.name) for field in fields(TrainConfig)
                    if field.name not in {"parallel", "block_offload"} and getattr(args, field.name) is not None}
        options = {f.name: getattr(args, f.name) for f in fields(ParallelConfig) if getattr(args, f.name) is not None}
        file_settings = load_role_config(args.config, "training")
        if options:
            training["parallel"] = {**file_settings.get("parallel", {}), **options}
        model = {name: getattr(args, name) for name in
                 ("vocab_size", "block_size", "n_layer", "n_head", "n_embd", "num_experts", "top_k", "dropout", "bias", "tie_weights")
                 if getattr(args, name) is not None}
        settings = TrainConfig(**{**file_settings, **training})
        model = asdict(NanoGPTConfig.from_json(args.model_config, **model))
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))
    return args, model, settings


def agree_run(args, config, contract, *, world_size, control_group):
    """Current control flow must agree, even on fields allowed to change on resume."""
    if world_size == 1:
        return
    import torch.distributed as dist
    from tierweave.training.checkpointing.contracts import metadata_digest

    try:
        # Match checkpoint equality even for JSON numbers such as 0 and 0.0.
        digest = metadata_digest({"contract": contract, "training": asdict(config),
                                  "resume": str(args.resume.resolve()) if args.resume else None,
                                  "out_dir": str(args.out_dir.resolve())})
        packet = (digest, None)
    except Exception as error:
        # A local encoding or path error must still enter the same collective.
        packet = (None, f"{type(error).__name__}: {error}")
    packets = [None] * world_size
    dist.all_gather_object(packets, packet, group=control_group)
    failures = [f"rank {rank}: {failure}" for rank, (_, failure) in enumerate(packets) if failure]
    if failures:
        raise ValueError("Training configuration failed: " + "; ".join(failures))
    if any(peer != packet for peer in packets):
        raise ValueError("All workers must use identical model, data, training controls, resume and output paths")


def _check_output(directory: Path, restored) -> None:
    """Protect the run's publication pointer and config before the first write."""
    from tierweave.training.checkpointing.filesystem import step_name
    from tierweave.training.checkpointing.manager import read_latest_step

    def step_path(path: Path) -> bool:
        # Path.resolve() can preserve mixed case on case-insensitive volumes.
        name = path.name.casefold()
        suffix = name.removeprefix("step_")
        return suffix.isdecimal() and name == step_name(int(suffix))

    # Keep branches out of committed DCP data and paths a run will use
    # for future checkpoints, even when the branch does not exist yet.
    for path in (directory, *directory.parents):
        if step_path(path) and ((path / "manifest.json").exists() or (path.parent / "latest.json").exists()):
            raise FileExistsError("Cannot train inside a checkpoint path. Choose a new --out-dir")
    if not directory.exists():
        return
    latest = directory / "latest.json"
    settings = directory / "config.json"
    if (directory / "manifest.json").exists():
        raise FileExistsError("Output is a checkpoint directory. Choose a new --out-dir")
    if latest.is_symlink() or settings.is_symlink():
        raise FileExistsError("Refusing to replace linked run metadata. Choose a new --out-dir")
    if latest.exists():
        if (not latest.is_file() or restored is None or restored.path.is_symlink()
                or not restored.path.parent.samefile(directory) or restored.step != read_latest_step(directory)):
            raise FileExistsError("Only --resume from this run's latest checkpoint can reuse --out-dir. "
                                  "Choose a new --out-dir to branch from another checkpoint")
    elif settings.exists() or any(step_path(path) and (path.is_dir() or path.is_symlink())
                                  for path in directory.iterdir()):
        raise FileExistsError("Output contains run data without latest.json. Choose a new --out-dir")


def run(args, model_options, config):
    import torch
    import torch.distributed as dist
    from tierweave.runtime import Communicator, ProcessGroups, prepare_nccl_environment
    from tierweave.training import Microbatch
    from tierweave.training.checkpointing import CheckpointManager, RNGState
    from tierweave.training.checkpointing.filesystem import write_json
    from .data import SyntheticTokens, TokenDataset
    from .session import evaluate, make_session, progress_state, propagate_error

    world_size, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid WORLD_SIZE/RANK")
    device = "cpu"
    if args.device == "cuda":
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        prepare_nccl_environment()
        device = f"cuda:{local_rank}"
    else:
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    block_size = model_options.get("block_size", NanoGPTConfig.block_size)
    dataset = groups = control = manager = pending_checkpoint = None
    initialized = False

    def finish_checkpoint():
        nonlocal pending_checkpoint
        if pending_checkpoint is None:
            return 0.
        handle, pending_checkpoint = pending_checkpoint, None
        started = perf_counter()
        path = manager.wait()
        elapsed = perf_counter() - started
        if rank == 0:
            print(json.dumps({"event": "checkpoint", "step": handle.step, "path": str(path),
                              "wait_seconds": elapsed}), flush=True)
        return elapsed

    try:
        if world_size > 1:
            dist.init_process_group("nccl" if args.device == "cuda" else "gloo")
            initialized = True
            control = dist.new_group(backend="gloo")
        setup_error = None
        try:
            parallel = resolve_parallel(config, world_size)
            topology = training_topology(parallel)
            vocab = model_options.get("vocab_size")
            if args.data_dir and (args.data_dir / "meta.json").exists() and args.vocab_size is None:
                vocab = None  # Prepared-data metadata supplies the actual vocabulary.
            dataset = (TokenDataset(args.data_dir, block_size, vocab) if args.data_dir else
                       SyntheticTokens(model_options.get("vocab_size", 128), block_size))
            model_config = NanoGPTConfig(**{**model_options, "vocab_size": dataset.vocab_size})
            contract = resume_contract(model_config, config, dataset, world_size, device)
        except Exception as error:
            setup_error = f"{type(error).__name__}: {error}"
        errors = [setup_error]
        if world_size > 1:
            errors = [None] * world_size
            dist.all_gather_object(errors, setup_error, group=control)
        if any(errors):
            raise ValueError("Dataset/model setup failed: " + "; ".join(error for error in errors if error))
        agree_run(args, config, contract, world_size=world_size, control_group=control)
        if world_size > 1:
            groups = ProcessGroups.create(topology, backend="nccl" if args.device == "cuda" else "gloo")
        communicator = None if groups is None else Communicator(groups)
        data_rank = rank // (parallel.tp * parallel.cp * parallel.pp)
        train_rng = torch.Generator().manual_seed(config.seed + 1000 + data_rank)
        eval_rng = torch.Generator().manual_seed(config.seed + 2000 + data_rank)
        manager = CheckpointManager(args.out_dir, rank=rank, world_size=world_size, control_group=control,
            max_staging_bytes=(config.checkpoint_staging_mib << 20) if config.checkpoint_staging_mib else None)
        tokens_per_step = parallel.dp * config.microbatches * config.batch_size * model_config.block_size
        progress = {"step": 0, "consumed_tokens": 0}
        providers = {
            "rng": RNGState({"train": train_rng, "eval": eval_rng},
                            cuda_devices=(device,) if args.device == "cuda" else ()),
            "progress": progress_state(progress, tokens_per_step=tokens_per_step),
        }
        with make_session(model_config, config, device=device, rank=rank, world_size=world_size,
                          communicator=communicator, control_group=control, checkpoint_manager=manager, resume=args.resume,
                          compatibility=contract, state_providers=providers) as session:
            start = session.engine.version
            if start >= config.steps:
                raise ValueError(f"Checkpoint is at step {start}; --steps must be larger (it is the total target)")
            output_error = None
            if rank == 0:
                try:
                    _check_output(manager.directory, session.resume_info)
                    write_json(manager.directory / "config.json", {
                        "model": asdict(model_config), "training": asdict(config),
                        "data": str(args.data_dir) if args.data_dir else "synthetic", "world_size": world_size,
                    })
                except Exception as error:
                    output_error = error
            propagate_error(output_error, world_size=world_size, control_group=control, operation="Output configuration")
            if rank == 0:
                print(json.dumps({"event": "setup", "model": "nanogpt-rms",
                    "parameters": sum(math.prod(item.shape) for item in session.store.layout_plan.parameters),
                    "local_parameters": sum(entry.backing.numel() for entry in session.store.entries.values()),
                    "world_size": world_size, "parallel": asdict(parallel), "tokens_per_step": tokens_per_step,
                    "optimizer": config.optimizer, "muon_unit": config.muon_unit, "start_step": start,
                    "compile_blocks": config.compile_blocks, "compile_backend": config.compile_backend,
                    "compile_optimizer": config.compile_optimizer,
                    "optimizer_compile_backend": config.optimizer_compile_backend,
                    "bucket_target_bytes": config.bucket_target_bytes,
                    "optimizer_group_bytes": config.optimizer_group_bytes,
                    "gradient_reduction_device": config.gradient_reduction_device,
                    "optimizer_matrix_batch_bytes": config.optimizer_matrix_batch_bytes,
                    "checkpoint_mode": config.checkpoint_mode}), flush=True)
            for step in range(start, config.steps):
                rate = learning_rate(config, step)
                batches = [Microbatch(*session.local_batch(*dataset.batch("train", config.batch_size, train_rng)))
                           for _ in range(config.microbatches)]
                result = session.engine.train_step(batches, session.loss_fn,
                    loss_scale=1 / tokens_per_step, control_group=control,
                    controls={"optimizer.lr": rate})
                progress.update(step=result.version, consumed_tokens=result.version * tokens_per_step)
                loss = torch.tensor(result.local_loss, dtype=torch.float64)
                if world_size > 1:
                    dist.all_reduce(loss, group=control)
                loss /= session.loss_replication
                if rank == 0:
                    print(json.dumps({"event": "train", "step": result.version, "loss": float(loss),
                        "lr": rate, "seconds": result.execution.elapsed_seconds}), flush=True)
                if config.eval_interval and (result.version % config.eval_interval == 0 or result.version == config.steps):
                    losses = evaluate(session, dataset, config, eval_rng, rank=rank,
                                      world_size=world_size, control_group=control)
                    if rank == 0:
                        print(json.dumps({"event": "eval", "step": result.version, **losses}), flush=True)
                if (config.save_interval and result.version % config.save_interval == 0) or result.version == config.steps:
                    # Every rank joins at the same save boundary. A local done()
                    # poll must not choose a different training branch per rank.
                    wait_seconds = finish_checkpoint()
                    if config.checkpoint_mode == "async":
                        pending_checkpoint = manager.async_save(step=result.version, states=session.checkpoint_states,
                                                                compatibility=contract)
                        if rank == 0:
                            print(json.dumps({"event": "checkpoint_queued", "step": result.version,
                                "path": str(pending_checkpoint.path),
                                "staging_seconds": pending_checkpoint.staging_seconds,
                                "staging_bytes": pending_checkpoint.staging_bytes,
                                "backpressure_seconds": wait_seconds + pending_checkpoint.backpressure_seconds}), flush=True)
                    else:
                        path = manager.save(step=result.version, states=session.checkpoint_states,
                                            compatibility=contract)
                        if rank == 0:
                            print(json.dumps({"event": "checkpoint", "step": result.version, "path": str(path)}), flush=True)
    finally:
        try:
            if manager is not None:
                try:
                    finish_checkpoint()
                finally:
                    manager.close()
        finally:
            if dataset is not None:
                dataset.close()
            if groups is not None:
                groups.close()
            if control is not None:
                dist.destroy_process_group(control)
            if initialized:
                dist.destroy_process_group()


def main(argv=None):
    args, model, training = parse_args(argv)
    run(args, model, training)


if __name__ == "__main__":
    main()
