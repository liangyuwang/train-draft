"""Measure warmed runtime/step overhead in an explicitly selected source checkout.

This is a fixed comparison workload, not an autotuner. CPU timings include
worker scheduling and real tensor work; they are not pure Python interpreter
time. CUDA wall timings include completion. Optional cProfile diagnostics run
separately and only observe the calling thread, not backend worker threads.

Example: python scripts/profile_python_overhead.py --source-root /path/to/checkout
    --device cpu --output /tmp/python-baseline.json --cprofile /tmp/python-baseline.prof

Use --case training-noop to time a resident, retain-mode step with identity
Transformer blocks. Embedding, head, loss, optimizer and task lifetimes still run.
"""
from __future__ import annotations

import argparse
import cProfile
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import pstats
import statistics
import subprocess
import sys
import time
from typing import Any, Callable


@dataclass
class Case:
    name: str
    run: Callable[[], Any]
    check: Callable[[Any], dict[str, Any]]
    describe: Callable[[], dict[str, Any]]
    close: Callable[[], None]


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--case", action="append", choices=("chain", "wide", "training", "training-noop"),
                        help="Repeat to select cases; default runs all six cases")
    parser.add_argument("--training-layers", type=int, default=1)
    parser.add_argument("--training-microbatches", type=int, default=2)
    parser.add_argument("--trace", action="store_true", help="Include the executor's host completion spans")
    parser.add_argument("--tasks", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--iterations", type=int, default=64,
                        help="Training steps per sample, identical for before/after comparisons")
    parser.add_argument("--chain-iterations", type=int, default=256,
                        help="Chain graph executions per sample")
    parser.add_argument("--wide-iterations", type=int, default=1024,
                        help="Independent graph executions per sample")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--cpu-workers", type=int, default=2)
    parser.add_argument("--cprofile", type=Path, help="Separate calling-thread diagnostics; emits raw stats and JSON")
    parser.add_argument("--profile-iterations", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    for name in ("tasks", "warmup", "samples", "iterations", "chain_iterations", "wide_iterations",
                 "cpu_threads", "cpu_workers", "profile_iterations", "training_layers", "training_microbatches"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    args.source_root = args.source_root.resolve()
    if not (args.source_root / "tierweave" / "__init__.py").is_file():
        parser.error("--source-root must contain the TierWeave package")
    args.case = tuple(dict.fromkeys(args.case or ("chain", "wide", "training")))
    return args


def source_metadata(root: Path) -> dict[str, Any]:
    def git(*args):
        try:
            return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL,
                                           text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    top = git("rev-parse", "--show-toplevel")
    tracked_checkout = top is not None and Path(top).resolve() == root
    revision_file = root / ".baseline-revision"
    revision = git("rev-parse", "HEAD") if tracked_checkout else (
        revision_file.read_text().strip() if revision_file.is_file() else None)
    digest = hashlib.sha256()
    for path in sorted((root / "tierweave").rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return {"path": str(root), "revision": revision,
            "dirty": bool(git("status", "--porcelain")) if tracked_checkout else None,
            "framework_sha256": digest.hexdigest()}


def summarize(values: list[float]) -> dict[str, Any]:
    ordered = sorted(values)
    return {"median": statistics.median(ordered), "p95": ordered[max(0, math.ceil(.95 * len(ordered)) - 1)],
            "min": ordered[0], "max": ordered[-1], "samples": values}


def graph_case(kind: str, args: argparse.Namespace, torch: Any) -> Case:
    from tierweave.core import Lane, Task, TaskGraph
    from tierweave.runtime import Executor, TorchBackend

    backend = TorchBackend(args.device, cpu_workers=args.cpu_workers, profile=False)
    executor = Executor(backend, trace=args.trace)
    graph = TaskGraph()
    seed = 0 if args.device == "cpu" else torch.zeros((), device=args.device)
    for index in range(args.tasks):
        predecessor = f"task{index - 1}"
        dependent = kind == "chain" and index > 0
        action = ((lambda ctx, predecessor=predecessor: ctx.get(predecessor) + 1)
                  if dependent else (lambda ctx: seed + 1))
        graph.add(Task(f"task{index}", Lane.COMPUTE, action, (predecessor,) if dependent else ()))
    outputs = (f"task{args.tasks - 1}",) if kind == "chain" else tuple(graph.tasks)

    def check(result):
        values = tuple(result.outputs.values())
        checksum = sum(values) if args.device == "cpu" else float(torch.stack(values).sum().item())
        if checksum != args.tasks:
            raise RuntimeError("Task graph result changed")
        if len(result.spans) != (args.tasks if args.trace else 0) or result.runtime_spans or result.device_timings:
            raise RuntimeError("Unexpected trace or profile coverage")
        return {"checksum": checksum}

    return Case(f"dispatch_{kind}", lambda: executor.run(graph, outputs=outputs), check,
                lambda: {"tasks_per_execution": len(graph.tasks),
                         "payload": "Python integer increment" if args.device == "cpu" else "CUDA scalar add",
                         "measurement": "whole graph dispatch and completion; construction excluded"}, backend.close)


def training_case(policy: str, residency: str, args: argparse.Namespace, torch: Any, *,
                  identity_blocks: bool = False) -> Case:
    from tierweave.core import GroupSpec
    from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt
    from tierweave.runtime import Executor, Residency, TorchBackend
    from tierweave.training import (
        EngineConfig, Microbatch, OptimizerConfig, ParameterLayoutSpec, ParameterSpec, ParameterStore, TrainingEngine,
    )
    from tierweave.training.adapters import collect_parameter_layouts, gpt_invocations
    from tierweave.training.planning import plan_bucket_layout

    torch.manual_seed(1234)
    config = GPTConfig(vocab_size=32, max_seq_len=8, num_layers=args.training_layers, hidden_size=16,
                       num_heads=4, intermediate_size=64 if identity_blocks else 32, bias=not identity_blocks)
    model = build_gpt(config, GPTComponents(mlp="swiglu") if identity_blocks else None)
    calls = gpt_invocations(model, activation_policy=policy)
    if identity_blocks:
        blocks = [call.block for call in calls if call.id.startswith("blocks.")]
        if len(blocks) != config.num_layers:
            raise RuntimeError("The no-op probe requires one invocation per Transformer block")
        for block in blocks:
            # Keep the real guards, parameter installation/restoration and autograd.
            # Identity has no weight derivative; the sink receives None for these keys.
            injection = block._injection
            if injection.slots is None:
                raise RuntimeError("The no-op probe requires prepared parameter injection")
            injection._call = torch.nn.Identity()
    group = GroupSpec("world", "dp", (0,))
    storage = Residency(residency)
    initial = {name: value.detach() for name, value in model.named_parameters()}
    optimizer = OptimizerConfig(kind="adamw", lr=1e-3)
    specs = {name: ParameterSpec(name, residency=storage, optimizer=optimizer) for name in initial}
    ready = {key: len(calls) - index - 1 for index, call in enumerate(calls) for key in call.block.parameter_keys}
    descriptions = [ParameterLayoutSpec(name, tuple(value.shape), 0, group.name,
                    residency=residency, state_names=("first_moment", "second_moment"), ready_order=ready[name])
                    for name, value in initial.items()]
    plan = plan_bucket_layout(descriptions, (group,), rank_stages={0: 0}, bucket_target_bytes=64 << 10,
                              parameter_layouts=collect_parameter_layouts(calls))
    store = ParameterStore.from_plan(plan, specs, initial, device=args.device, rank=0, max_pinned_bytes=64 << 20)
    model.to("meta")
    del initial
    backend = TorchBackend(args.device, cpu_workers=args.cpu_workers, profile=False)
    engine = TrainingEngine(store, calls, Executor(backend, trace=args.trace), config=EngineConfig(max_grad_norm=1.0))
    generator = torch.Generator().manual_seed(5678)
    batches = []
    for _ in range(args.training_microbatches):
        tokens = torch.randint(config.vocab_size, (2, config.max_seq_len + 1), generator=generator)
        batches.append(Microbatch(tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()))

    def loss_sum(logits, targets):
        return torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                                targets.reshape(-1), reduction="sum")

    def check(result):
        if not math.isfinite(result.local_loss):
            raise RuntimeError("Training produced a nonfinite loss")
        if bool(result.execution.spans) != args.trace or result.execution.runtime_spans or result.execution.device_timings:
            raise RuntimeError("Unexpected trace or profile coverage")
        return {"loss": result.local_loss, "version": result.version}

    def describe():
        # Inspection only, outside timed execution. No monkeypatching of submit.
        cached = tuple(engine._plan_cache.values())
        graph = cached[-1].template.graph
        inlined = graph.execution_plan().task_values if getattr(backend, "supports_task_values", False) else {}
        return {"tasks_per_execution": sorted({len(item.template.graph.tasks) for item in cached}),
                "logical_tasks_by_lane": dict(Counter(task.lane.value for task in graph.tasks.values())),
                "backend_submissions_by_lane": dict(Counter(task.lane.value for key, task in graph.tasks.items()
                                                            if key not in inlined)),
                "cached_step_templates": len(cached), "activation_policy": policy, "residency": residency,
                "model": ("bias-free dense SwiGLU GPT with identity Transformer block calls" if identity_blocks
                          else "tiny causal GPT, RMSNorm/GELU/SDPA, no dropout"), "layers": config.num_layers,
                "hidden": 16, "sequence": 8, "batch": 2, "microbatches": len(batches), "optimizer": "adamw",
                "first_transformer_block_parameter_tensors": len(calls[1].block.parameter_keys),
                "measurement": "train_step including admission, math, transfers, optimizer and completion; setup excluded"}

    def close():
        try:
            backend.close()
        finally:
            store.close()

    return Case("training_noop" if identity_blocks else f"training_{residency}_{policy}",
                lambda: engine.train_step(batches, loss_sum, loss_scale=1 / (16 * len(batches))), check, describe, close)


def profile_rows(profile: cProfile.Profile, root: Path) -> list[dict[str, Any]]:
    rows = []
    for (filename, line, function), (primitive, total, own, cumulative, _) in pstats.Stats(profile).stats.items():
        path = Path(filename)
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            continue
        if relative.startswith("tierweave/"):
            rows.append({"function": f"{relative}:{line}:{function}", "primitive_calls": primitive,
                         "calls": total, "self_seconds": own, "cumulative_seconds": cumulative})
    return sorted(rows, key=lambda row: row["self_seconds"], reverse=True)[:30]


def measure(case: Case, args: argparse.Namespace, synchronize: Callable[[], None]) -> dict[str, Any]:
    iterations = {"dispatch_chain": args.chain_iterations, "dispatch_wide": args.wide_iterations}.get(
        case.name, args.iterations)
    try:
        for _ in range(args.warmup):
            result = case.run()
        synchronize()
        case.check(result)
        wall, thread_cpu, process_cpu = [], [], []
        for _ in range(args.samples):
            synchronize()
            wall_start, thread_start, process_start = time.perf_counter_ns(), time.thread_time_ns(), time.process_time_ns()
            for _ in range(iterations):
                result = case.run()
            synchronize()
            process_end, thread_end, wall_end = time.process_time_ns(), time.thread_time_ns(), time.perf_counter_ns()
            scale = 1e-6 / iterations
            wall.append((wall_end - wall_start) * scale)
            thread_cpu.append((thread_end - thread_start) * scale)
            process_cpu.append((process_end - process_start) * scale)
            checked = case.check(result)
        record = {"name": case.name, **case.describe(), "warmup": args.warmup,
                  "samples": args.samples, "iterations_per_sample": iterations,
                  "wall_ms_per_execution": summarize(wall), "calling_thread_cpu_ms_per_execution": summarize(thread_cpu),
                  "process_cpu_ms_per_execution": summarize(process_cpu), "last_timing_result": checked}
        if args.cprofile is not None:
            profile = cProfile.Profile()
            synchronize()
            profile.enable()
            for _ in range(args.profile_iterations):
                result = case.run()
            profile.disable()
            synchronize()
            case.check(result)
            path = args.cprofile.with_name(args.cprofile.stem + "." + case.name + ".prof")
            path.parent.mkdir(parents=True, exist_ok=True)
            profile.dump_stats(str(path))
            record["diagnostic_cprofile"] = {"path": str(path.resolve()), "executions": args.profile_iterations,
                "scope": "calling thread only; Python call-path wall attribution, includes blocking/native calls; worker threads excluded",
                "top_framework_functions": profile_rows(profile, args.source_root)}
        return record
    finally:
        case.close()


def main(argv: list[str] | None = None) -> None:
    args = arguments(argv)
    if any(name == "tierweave" or name.startswith("tierweave.") for name in sys.modules):
        raise RuntimeError("Select the source checkout before importing TierWeave")
    sys.path.insert(0, str(args.source_root))
    import tierweave
    if Path(tierweave.__file__).resolve() != args.source_root / "tierweave" / "__init__.py":
        raise RuntimeError("Imported TierWeave from the wrong checkout")
    import torch
    torch.set_num_threads(args.cpu_threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; CPU measurements cannot substitute for CUDA overlap")
    synchronize = (lambda: torch.cuda.synchronize()) if args.device == "cuda" else (lambda: None)
    output = {"schema": "tierweave.python_overhead.v1", "source": source_metadata(args.source_root),
              "environment": {"python": platform.python_version(), "platform": platform.platform(),
                              "machine": platform.machine(), "logical_cpus": os.cpu_count(), "torch": str(torch.__version__),
                              "device": args.device, "cuda_version": torch.version.cuda,
                              "device_name": torch.cuda.get_device_name() if args.device == "cuda" else platform.machine(),
                              "cpu_threads": torch.get_num_threads(), "cpu_workers": args.cpu_workers},
              "measurement": {"trace": args.trace, "runtime_profile": False,
                  "wall": "elapsed execution including completion; setup, warmup and result checks excluded",
                  "calling_thread_cpu": "CPU clock includes Python and native host work, excludes workers and blocked time",
                  "process_cpu": "CPU clock includes worker tensor operations; not a Python-only measure",
                  "cuda": "synchronization at sample boundaries only; no per-task synchronization added",
                  "cprofile": "separate diagnostic executions, not included in timing statistics"}, "cases": []}
    factories = [(lambda kind=kind: graph_case(kind, args, torch)) for kind in args.case if kind in ("chain", "wide")]
    if "training-noop" in args.case:
        factories.append(lambda: training_case("retain", "resident", args, torch, identity_blocks=True))
    if "training" in args.case:
        factories += [(lambda policy=policy, residency=residency: training_case(policy, residency, args, torch))
                      for residency in ("resident", "streamed") for policy in ("retain", "recompute")]
    for factory in factories:
        record = measure(factory(), args, synchronize)
        output["cases"].append(record)
        print(f"{record['name']}: median={record['wall_ms_per_execution']['median']:.3f} ms "
              f"p95={record['wall_ms_per_execution']['p95']:.3f} ms", file=sys.stderr, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
