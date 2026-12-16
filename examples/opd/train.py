"""Sample with the current student, score its actions with a frozen teacher, and update once."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from examples.model.nanogpt import NanoGPTConfig
from examples.model.nanogpt.checkpoint import read_checkpoint
from examples.outputs import check_export_args
from examples.parallel import ParallelConfig, load_role_sections
from examples.placement import local_phase, training_groups
from examples.training.config import TrainConfig, optimizer_controls
from examples.training.data import SyntheticTokens, TokenDataset
from examples.training.session import make_session
from examples.weight_handoff import prepare_weight_export
from tierweave.training.checkpointing import CheckpointManager

from .policy import update_student
from .roles import resolve_placement, role_ranks
from .workers import open_workers


SMOKE = Path(__file__).resolve().parents[1] / "model/nanogpt/configs/smoke.json"


def _export_inputs(args, *, teacher=True, prompts=True):
    files = (args.config, args.student_model_config)
    if teacher:
        files += (args.teacher_model_config, args.teacher_checkpoint)
    if prompts and args.data_dir is not None:
        files += tuple(args.data_dir / name for name in ("train.bin", "val.bin", "meta.json"))
    return files


def parse_args(argv=None):
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--config", type=Path, help="JSON with training, inference and opd sections")
    path = selector.parse_known_args(argv)[0].config
    sections = load_role_sections(path, "opd") if path else {}
    settings, training, inference = (sections.get(role, {}) for role in ("opd", "training", "inference"))
    parser = argparse.ArgumentParser(description=__doc__, parents=[selector])
    parser.add_argument("--teacher-checkpoint", type=Path, required="teacher_checkpoint" not in settings,
                        help="nanoGPT training run, checkpoint step directory, or weight file")
    parser.add_argument("--teacher-model-config", type=Path, help="Geometry for a teacher weight file")
    parser.add_argument("--student-model-config", type=Path, default=SMOKE)
    parser.add_argument("--data-dir", type=Path, help="Draw prompts from prepared train.bin (default: synthetic)")
    parser.add_argument("--save-weights", type=Path, help="Export the final canonical student weights")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--batch-size", type=int, help="Total prompts per optimizer update across all ranks")
    parser.add_argument("--prompt-length", type=int, default=4)
    parser.add_argument("--response-length", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=1337)
    role_fields = {"placement", "teacher_parallel", "teacher_dtype"}
    allowed = {a.dest for a in parser._actions} - {"help", "config"}
    unknown = settings.keys() - allowed - role_fields
    if unknown:
        parser.error(f"unknown opd settings: {sorted(unknown)}")
    unknown = inference.keys() - {"parallel", "dtype", "device", "threads"}
    if unknown:
        parser.error(f"unsupported OPD inference settings: {sorted(unknown)}")
    shared = {k: training[k] for k in ("steps", "learning_rate", "seed") if k in training}
    parser.set_defaults(**{"device": inference.get("device", "cpu"), **shared, **settings})
    args = parser.parse_args(argv)
    sizes = [args.steps, args.prompt_length, args.response_length]
    if args.batch_size is not None:
        sizes.append(args.batch_size)
    if any(type(n) is not int or n < 1 for n in sizes):
        parser.error("steps, batch size and sequence lengths must be positive integers")
    limits = torch.finfo(torch.float32)
    if type(args.temperature) not in (int, float) or not limits.tiny <= args.temperature <= limits.max:
        parser.error("temperature must be within the positive normal FP32 range")
    if not isinstance(args.teacher_checkpoint, Path) or (args.data_dir is not None and not isinstance(args.data_dir, Path)):
        parser.error("teacher_checkpoint and data_dir must be paths")
    if args.save_weights is not None:
        check_export_args(parser, args.save_weights, _export_inputs(args))
    args.threads = inference.get("threads", int(os.environ.get("OMP_NUM_THREADS", "1")))
    if type(args.threads) is not int or args.threads < 1 or args.device not in ("cpu", "cuda"):
        parser.error("expected positive inference.threads and device cpu or cuda")
    args.training = TrainConfig(**{"min_lr": 0., "lr_schedule": "constant", "batch_size": 2, "microbatches": 1,
                                   **training, "steps": args.steps, "seed": args.seed, "learning_rate": args.learning_rate})
    args.placement = settings.get("placement")
    args.rollout_parallel = ParallelConfig.from_dict(inference["parallel"]) if "parallel" in inference else None
    args.teacher_parallel = ParallelConfig.from_dict(settings["teacher_parallel"]) if "teacher_parallel" in settings else None
    args.rollout_dtype = inference.get("dtype", args.training.dtype)
    args.teacher_dtype = settings.get("teacher_dtype", args.rollout_dtype)
    if any(d not in ("float32", "bfloat16", "float16") for d in (args.rollout_dtype, args.teacher_dtype)):
        parser.error("inference and teacher dtypes must be float32, bfloat16 or float16")
    if args.rollout_dtype != args.training.dtype:
        parser.error("on-policy student sampling requires inference.dtype to match training.dtype")
    return args


def load_teacher(args, rank, world, teacher_ranks):
    path = args.teacher_checkpoint
    model = source = None
    is_run = path.is_dir()
    with local_phase("Read teacher", world):
        if rank in teacher_ranks:
            explicit = NanoGPTConfig.from_json(args.teacher_model_config) if args.teacher_model_config else None
            if is_run:
                run = path.parent if (path / "manifest.json").is_file() else path
                model = NanoGPTConfig(**json.loads((run / "config.json").read_text())["model"])
                if explicit is not None and model != explicit:
                    raise ValueError("Teacher configuration differs from the training run")
            else:
                model, source = read_checkpoint(path, model_config=explicit)
    if world > 1:
        reports = [None] * world
        dist.all_gather_object(reports, (is_run, model))
        model = reports[teacher_ranks[0]][1]
        if any(kind != is_run or (r in teacher_ranks and geometry != model)
               for r, (kind, geometry) in enumerate(reports)):
            raise ValueError("Teacher checkpoint type and teacher model must agree across ranks")
    if is_run:
        with CheckpointManager(path, rank=rank, world_size=world,
                               control_group=dist.group.WORLD if world > 1 else None) as manager:
            reader = manager.open_weights()
        if rank in teacher_ranks:
            source = reader
    return model, source


def run(args):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    with ExitStack() as stack:
        rank = 0
        if world > 1:
            dist.init_process_group("gloo")
            stack.callback(dist.destroy_process_group)
            rank = dist.get_rank()
        with local_phase("OPD startup", world):
            student_model = NanoGPTConfig.from_json(args.student_model_config)
            device = torch.device(args.device)
            if device.type == "cuda":
                from tierweave.runtime import prepare_nccl_environment
                device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
                torch.cuda.set_device(device)
                if world > 1:
                    prepare_nccl_environment()
            torch.set_num_threads(args.threads)
        if world > 1:
            settings = [None] * world
            dist.all_gather_object(settings, (vars(args), student_model))
            if any(item != settings[0] for item in settings):
                raise ValueError("OPD ranks must use the same settings and student geometry")
        ranks = role_ranks(args.placement, world)
        trainers, _, teacher_ranks = ranks
        primary = trainers[0]
        if args.save_weights:
            files = _export_inputs(args, teacher=rank in teacher_ranks, prompts=rank == primary)
            inputs = prepare_weight_export(args.save_weights, files, primary, dist.group.WORLD if world > 1 else None)
        if args.batch_size is None:
            dp = args.training.parallel.dp if args.training.parallel else len(trainers)
            args.batch_size = args.training.batch_size * dp * args.training.microbatches
        teacher_model, source = load_teacher(args, rank, world, teacher_ranks)
        length = args.prompt_length + args.response_length - 1
        if teacher_model.vocab_size != student_model.vocab_size or student_model.vocab_size < 2:
            raise ValueError("Teacher and student require the same token-ID vocabulary with at least two tokens")
        if length > min(teacher_model.block_size, student_model.block_size) or student_model.dropout:
            raise ValueError("The trajectory must fit both contexts and the student must use dropout=0")
        placement = resolve_placement(args, student_model, teacher_model, ranks)
        communicator, control = training_groups(placement, device)
        if communicator is not None:
            stack.callback(communicator.groups.close)
        student = None
        with local_phase("Student and prompt setup", world):
            if rank in trainers:
                microbatch_rows = args.batch_size // (placement.training.parallel.dp * placement.training.microbatches)
                student = stack.enter_context(make_session(student_model, placement.training, device=device,
                    rank=trainers.index(rank), world_size=len(trainers), communicator=communicator,
                    control_group=control, batch_shape=(microbatch_rows, length)))
            if rank == primary:
                dataset = (TokenDataset(args.data_dir, args.prompt_length, student_model.vocab_size) if args.data_dir
                           else SyntheticTokens(student_model.vocab_size, args.prompt_length))
                stack.callback(dataset.close)
                prompt_rng = torch.Generator().manual_seed(args.seed + 1000)
        with local_phase("OPD worker setup", world):
            workers = stack.enter_context(open_workers(placement, student_model, teacher_model, device, student,
                                                      control, source, args.batch_size, length))
        del source
        replica = next((i for i, ranks in enumerate(placement.replicas) if rank in ranks), 0)
        sample_rng = torch.Generator().manual_seed(args.seed + 2000 + replica)
        for version in range(args.steps):
            with local_phase("Read prompts", world):
                if rank == primary:
                    prompts, _ = dataset.batch("train", args.batch_size, prompt_rng)
                else:
                    prompts = torch.empty((args.batch_size, args.prompt_length), dtype=torch.long)
            if world > 1:
                dist.broadcast(prompts, src=primary)
            tokens, behavior = workers.sample(prompts, args.response_length, args.temperature, sample_rng, version)
            scores = workers.score(tokens, args.prompt_length, args.temperature)
            with local_phase("Student update", world):
                if student is not None:
                    step, loss = update_student(student, tokens, behavior, scores, args.temperature,
                                                microbatches=placement.training.microbatches, control_group=control,
                                                controls=optimizer_controls(placement.training, version))
                    if rank == primary:
                        print(json.dumps({"event": "train", "step": step, "rollout_version": version, "loss": loss,
                                          "sampled_reverse_kl": (behavior - scores).mean().item()}), flush=True)
        if args.save_weights:
            with local_phase("Export student weights", world):
                if student is not None:
                    workers.save(student.engine.version, args.save_weights, inputs=inputs)


if __name__ == "__main__":
    run(parse_args())
