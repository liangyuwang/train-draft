"""Compare numerical accuracy and wall time. Select a declaration or an interactive case.

    python scripts/benchmark.py list
    python scripts/benchmark.py compare before.json after.json --max-regression-percent 5
    python scripts/benchmark.py training-optimizer --help
    python scripts/benchmark.py training-scale --help
    torchrun --standalone --nproc-per-node=2 scripts/benchmark.py tp-optimizer --help
    python scripts/benchmark.py decode-graph --help
    python scripts/benchmark.py python-overhead --help
    python scripts/benchmark.py run --builtin --format text
    torchrun --standalone --nproc-per-node=2 scripts/benchmark.py run --builtin --distributed --format text
    python scripts/benchmark.py run --name nanogpt_training --format text
    python scripts/benchmark.py run --name weight_prefetch --override '{"variable":{"engine.prefetch_depth":[1,3]}}'
    python scripts/benchmark.py rms-norm --shape 2 8 64
    python scripts/benchmark.py attention-training --heads 4
    python scripts/benchmark.py prefix-reuse --branches 8
    python scripts/benchmark.py gradient-accumulation --contributions 8
    python scripts/benchmark.py training-step --option offload.weight
    python scripts/benchmark.py options offload --candidate '{"offload.grad":true}'
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack, redirect_stdout
from dataclasses import replace
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def arguments(argv=None):
    from tierweave.benchmarking import Measurement
    from tierweave.benchmarking.backends.torch import validate_device

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="case", required=True)
    comparison = commands.add_parser("compare", help="Compare two saved JSON timing reports")
    comparison.add_argument("baseline", type=Path)
    comparison.add_argument("current", type=Path)
    comparison.add_argument("--max-regression-percent", type=float, help="Optional maximum increase in median time")
    comparison.add_argument("--format", choices=("text", "json"), default="text")
    builtin_help = "Select declared component, optimizer and communication benchmarks"
    manifest_help = "Defaults to built-in declarations with --builtin, otherwise examples/benchmarking/defaults.json"
    listing = commands.add_parser("list", help="Validate and list built-in, example or custom experiments")
    listing.add_argument("--builtin", action="store_true", help=builtin_help)
    listing.add_argument("--distributed", action="store_true", help="List group comparisons only")
    listing.add_argument("--format", choices=("text", "json"), default="text")
    listing.add_argument("manifest", nargs="?", type=Path, help=manifest_help)
    options = commands.add_parser("options", help="Inspect training options or compare two JSON configurations")
    options.add_argument("registry", choices=("training", "offload", "precision"))
    options.add_argument("--reference", help="Reference JSON object, defaults to registry defaults")
    options.add_argument("--candidate", help="Candidate JSON object, omit to print the registry schema")
    for name, description in (
        ("run", "Run built-in, example or custom experiments"),
        ("rms-norm", "Compare registered RMSNorm implementations"),
        ("attention-training", "Compare causal attention forward and backward"),
        ("prefix-reuse", "Compare independent prefill and explicit KV fork on a small FP32 GPT"),
        ("gradient-accumulation", "Measure storage, rounding and drift for FP32 and BF16 gradients"),
        ("training-step", "Compare completed training steps under registered configurations"),
    ):
        command = commands.add_parser(name, help=description, description=description,
                                      formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        command.add_argument("--device", default="cpu", help="cpu, cuda or cuda:<index>")
        command.add_argument("--warmup", type=int, default=2, help="Untimed trials per implementation")
        command.add_argument("--repeats", type=int, default=5, help="Timed trials per implementation")
        command.add_argument("--profile", choices=("quick", "stable"), default="quick")
        command.add_argument("--rounds", type=int, help="Alternating rounds for stable timing")
        command.add_argument("--min-seconds", type=float, help="Minimum total measured time per implementation")
        command.add_argument("--resources", action="store_true",
                             help="Extra resource pass. Resets native CUDA allocator peaks on this device")
        command.add_argument("--cuda-events", action="store_true", help="Also time the current CUDA stream")
        command.add_argument("--seed", type=int, default=2026, help="Seed for weights and inputs")
        command.add_argument("--format", choices=("text", "json"), default="json")
        flags = ("--bench-mode",) if name == "rms-norm" else ("--mode", "--bench-mode")
        command.add_argument(*flags, dest="bench_mode", choices=("accuracy", "performance", "both"), default="both")
        command.add_argument("--implementation", action="append", help="Select a timed implementation in performance mode")
        command.add_argument("--verify-timed", action=argparse.BooleanOptionalAction, help="Also check every timed sample in both mode")
        if name == "run":
            command.add_argument("--builtin", action="store_true", help=builtin_help)
            command.add_argument("--distributed", action="store_true",
                                 help="Measure group comparisons under torchrun with at least two ranks")
            command.add_argument("manifest", nargs="?", type=Path, help=manifest_help)
            command.add_argument("--override", help="JSON replacements for fields of a single named experiment")
            command.add_argument("--name", help="Run one named experiment, including every sweep value")
            continue
        command.add_argument("--rtol", type=float)
        command.add_argument("--atol", type=float)
        command.add_argument("--min-speedup", type=float, help="Require a minimum median speedup for each measured candidate")
        if name == "training-step":
            command.add_argument("--workload", choices=("linear", "gpt"), default="linear", help="Training workload")
            command.add_argument("--option", choices=("offload.weight", "offload.grad", "precision.grad_storage_dtype"),
                                 help="Shortcut setting to vary; defaults to offload.weight without JSON configurations")
            command.add_argument("--reference", help="Reference JSON object, defaults to workload defaults")
            command.add_argument("--candidate", help="Candidate JSON object, expanded independently from workload defaults")
            command.add_argument("--microbatches", type=int, default=4, help="Gradient accumulation microbatches")
            command.add_argument("--batch-size", type=int, default=8, help="Examples per microbatch")
            command.add_argument("--width", type=int, default=16, help="Linear input/output width or GPT hidden width")
        elif name == "gradient-accumulation":
            command.add_argument("--elements", type=int, default=4096, help="Elements in one gradient")
            command.add_argument("--contributions", type=int, default=8, help="Ordered additions per sample")
        elif name == "prefix-reuse":
            command.add_argument("--branches", type=int, default=8, help="Number of continuations, at least two")
            command.add_argument("--prompt-length", type=int, default=32, help="Tokens in the common prompt")
            command.add_argument("--steps", type=int, default=3, help="Fixed decode inputs per branch, including zero")
            command.add_argument("--page-size", type=int, default=16, help="Tokens per KV page")
        else:
            command.add_argument("--shape", type=int, nargs=3, metavar=("B", "Q", "H"), default=(2, 8, 64))
            command.add_argument("--dtype", choices=("float16", "bfloat16", "float32", "float64"), default="float32")
            command.add_argument("--reference-dtype", choices=("float16", "bfloat16", "float32", "float64"),
                                 help="Default to FP32 for half precision, otherwise the measured dtype")
            command.add_argument("--performance-baseline", help="Timed implementation for relative speeds")
            if name == "rms-norm":
                command.add_argument("--mode", choices=("training", "prefill", "decode"), default="training")
            else:
                command.add_argument("--heads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.case in ("list", "compare"):
        return args
    if args.case != "options":
        if args.implementation and (args.bench_mode != "performance" or args.case == "run" and not args.name):
            parser.error("--implementation requires performance mode and a single experiment")
        if args.verify_timed is None:
            args.verify_timed = args.case == "run" and args.bench_mode == "both"
        if args.verify_timed and args.bench_mode != "both":
            parser.error("--verify-timed requires both mode")
        if args.bench_mode == "accuracy" and getattr(args, "min_speedup", None) is not None:
            parser.error("--min-speedup requires timing")
    if args.case == "options":
        if args.reference is not None and args.candidate is None:
            parser.error("--reference requires --candidate")
        return args
    try:
        validate_device(args.device)
        args.measurement = Measurement(args.profile, args.rounds, args.min_seconds, args.cuda_events, args.resources)
        args.measurement.validate(args.bench_mode, args.device)
    except ValueError as exc:
        parser.error(str(exc))
    if args.warmup < 0 or args.repeats < 1 or not 0 <= args.seed < 2**63:
        parser.error("warmup must be nonnegative, repeats positive, and seed in [0, 2**63)")
    if args.case == "run":
        if args.override is not None and not args.name:
            parser.error("--override requires --name")
        return args
    if any(value is not None and (not math.isfinite(value) or value < 0) for value in (args.rtol, args.atol)):
        parser.error("rtol and atol must be finite and nonnegative")
    if args.min_speedup is not None and (not math.isfinite(args.min_speedup) or args.min_speedup <= 0):
        parser.error("--min-speedup must be finite and positive")
    if args.case == "prefix-reuse":
        if args.branches < 2 or args.prompt_length < 1 or args.steps < 0 or args.page_size < 1:
            parser.error("prefix reuse requires branches >= 2, positive prompt length/page size, and steps >= 0")
    if args.case == "training-step":
        if min(args.microbatches, args.batch_size, args.width) < 1:
            parser.error("training step requires positive microbatches, batch size and width")
        if args.reference is not None and args.candidate is None:
            parser.error("--reference requires --candidate")
        if args.option is not None and (args.reference is not None or args.candidate is not None):
            parser.error("--option cannot be combined with --reference or --candidate")
    return args


def source_metadata(root: Path):
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(root), *args], stderr=subprocess.DEVNULL, text=True)
    try:
        revision = git("rev-parse", "HEAD").strip()
        dirty = bool(git("status", "--porcelain").strip())
    except (OSError, subprocess.CalledProcessError):
        revision = dirty = None
    return {"revision": revision, "dirty": dirty}


def _interactive(args):
    from tierweave.benchmarking import BenchmarkNotApplicable, BenchmarkReport, BenchmarkUnavailable, run_benchmark

    def measure(case, candidates):
        case = replace(case, conditions={**case.conditions, **source_metadata(ROOT)})
        ordinary = case.timed_reference or case.reference
        if args.implementation:
            if not set(args.implementation).issubset((*candidates, ordinary)):
                raise ValueError("Unknown timed implementation")
            candidates = args.implementation
        if args.min_speedup is not None:
            baseline = case.performance_baseline or ordinary
            case = replace(case, performance_baseline=baseline)
            if args.bench_mode == "performance" and not args.implementation and baseline not in candidates:
                candidates = (baseline, *candidates)
            if not any(name != baseline for name in candidates):
                raise ValueError("--min-speedup requires at least one alternative to the speed baseline")
        if args.implementation and case.performance_baseline and case.performance_baseline not in candidates:
            raise ValueError(f"Include --implementation {case.performance_baseline} for the requested speed baseline")
        return run_benchmark(case, candidates, warmup=args.warmup, repeats=args.repeats,
                             mode=args.bench_mode, verify_timed=args.verify_timed, measurement=args.measurement)

    options = {"device": args.device, "seed": args.seed}
    options.update({k: getattr(args, k) for k in ("rtol", "atol") if getattr(args, k) is not None})
    if args.case in ("rms-norm", "attention-training"):
        from tierweave.benchmarking import get_benchmark
        from tierweave.modeling import gpt

        if args.case == "rms-norm":
            bench = get_benchmark(gpt, "norm.rms")
            options["mode"] = args.mode
        else:
            bench = get_benchmark(gpt, "attention.causal.training")
            options["num_heads"] = args.heads
        return measure(bench.case(shape=tuple(args.shape), dtype=args.dtype, reference_dtype=args.reference_dtype,
                                  performance_baseline=args.performance_baseline, **options), bench.candidates)

    from examples.benchmarking import catalog

    if args.case == "training-step":
        case = catalog.training_step_case(workload=args.workload, option=args.option, reference=args.reference,
                                          candidate=args.candidate, microbatches=args.microbatches,
                                          batch_size=args.batch_size, width=args.width, **options)
        return measure(case, (case.variable,))
    if args.case == "gradient-accumulation":
        case = catalog.gradient_accumulation_case(elements=args.elements, contributions=args.contributions, **options)
        return measure(case, ("bfloat16",))
    if args.case == "prefix-reuse":
        options.update(branches=args.branches, prompt_length=args.prompt_length, page_size=args.page_size)
        with ExitStack() as stack:
            try:
                case = stack.enter_context(catalog.prefix_model(steps=args.steps, **options))
            except (BenchmarkNotApplicable, BenchmarkUnavailable) as error:
                return BenchmarkReport.excluded(
                    error, case="inference.prefix_reuse", reference="independent", variable="prefix_strategy",
                    candidates=args.implementation or ("fork",), verify_timed=args.verify_timed,
                    conditions={**options, "decode_steps": args.steps, **source_metadata(ROOT)},
                    warmup=args.warmup, repeats=args.repeats, mode=args.bench_mode, measurement=args.measurement,
                )
            return measure(case, ("fork",))
        raise RuntimeError("Prefix workload suppressed an execution error")
    raise ValueError(f"Unknown interactive benchmark {args.case!r}")


@contextmanager
def _world(device):
    """Only an explicit distributed run may initialize a world. Leave borrowed groups intact."""
    import torch
    import torch.distributed as dist
    from tierweave.communication.backends.torch_distributed import default_group_backend, validate_group_backend

    if dist.is_initialized():
        yield dist.get_rank()
        return
    if int(os.environ.get("WORLD_SIZE", "1")) < 2 or "RANK" not in os.environ:
        raise ValueError("Use torchrun with at least two ranks for --distributed")
    backend = validate_group_backend(default_group_backend(device.split(":")[0]))
    with ExitStack() as stack:
        if backend == "nccl":
            from tierweave.communication.backends.nccl import prepare_nccl_environment

            local = int(os.environ["LOCAL_RANK"])
            if device != "cuda" or not 0 <= local < torch.cuda.device_count():
                raise ValueError("Use --device cuda and one visible CUDA device per local rank")
            stack.enter_context(torch.cuda.device(local))
            prepare_nccl_environment()
        dist.init_process_group(backend=backend, timeout=timedelta(seconds=120))
        stack.callback(dist.destroy_process_group)
        yield dist.get_rank()


def _attention_cache(*args, **kwargs):
    from tierweave.inference import prepare_attention_cache

    return prepare_attention_cache(*args, **kwargs)


def _experiments(args):
    from tierweave import communication
    from tierweave.benchmarking import (
        BenchmarkRegistry, list_benchmarks, register_benchmarks, run_manifest,
    )
    from tierweave.benchmarking.schema import read_manifest

    from importlib.util import find_spec

    sources = [communication]
    resources = {}
    builtin = args.builtin or (args.distributed and args.manifest is None)
    if builtin:
        # The default distributed sweep contains only primitives. Other
        # group workloads may require specific group sizes or resources.
        if (not args.distributed or args.case == "list" or args.name or args.manifest) and (
                find_spec("tierweave.modeling") is not None):
            from tierweave.modeling import gpt

            sources.insert(0, gpt)
            resources[gpt] = {"attention.causal.inference": _attention_cache}
        if not args.distributed and find_spec("tierweave.training") is not None:
            from tierweave.training import optimizers

            sources.append(optimizers)
    if builtin and args.manifest is None:
        registry = BenchmarkRegistry()
        benchmarks = [item for source in sources
                      for item in register_benchmarks(registry, source, resources=resources.get(source))]
        if args.case == "run" and args.name is None:
            # Preserve the single-process defaults. A distributed default run
            # uses only operations with a candidate for the requested backend.
            if args.distributed:
                from tierweave.communication.backends.torch_distributed import default_group_backend

                backend = default_group_backend(args.device.split(":")[0])
                benchmarks = [item for item in benchmarks if backend in item.declaration.backends
                              and not item.declaration.requires_buffer]
            else:
                benchmarks = [item for item in benchmarks if not item.distributed
                              and args.device.split(":")[0] in getattr(item.declaration, "devices", ("cpu", "cuda"))]
        manifest = {"schema_version": 1, "benchmarks": [bench.default_experiment() for bench in benchmarks]}
        label = "builtin"
    else:
        from examples.benchmarking.catalog import DEFAULTS, build_registry

        registry = build_registry()
        manifest = read_manifest(args.manifest or DEFAULTS)
        label = str(args.manifest) if args.manifest else DEFAULTS.relative_to(ROOT).as_posix()
        benchmarks = [item for source in sources for item in list_benchmarks(source)] if builtin else ()
    if args.distributed and builtin:
        benchmarks = [item for item in benchmarks if item.distributed]
    entries = {bench.workload: bench for bench in benchmarks}
    workloads = entries if builtin else registry.distributed_workloads if args.distributed else None
    if args.case == "list":
        items = []
        for point in registry.resolve(manifest, workloads=workloads):
            spec = point.definition
            row = {"manifest": label, "name": spec.name, "workload": spec.workload, "label": point.label}
            if spec.workload in registry.distributed_workloads:
                row["distributed"] = True
            if builtin:
                bench = entries[spec.workload]
                row.update(operation=bench.operation, reference=bench.reference, candidates=list(spec.candidates))
                if hasattr(bench.declaration, "devices"):
                    row["devices"] = list(bench.declaration.devices)
                if bench.distributed:
                    row.update(distributed=True, backends=list(bench.declaration.backends),
                               requires_buffer=bench.declaration.requires_buffer)
            items.append(row)
        if args.format == "json":
            return True, items
        if builtin:
            return True, "\n".join(f"{row['manifest']}  {row['label']}  {row['workload']}  "
                                   f"{row['reference']} -> {', '.join(row['candidates'])}" for row in items)
        return True, "\n".join(f"{row['manifest']}  {row['label']}" for row in items)

    selected = registry.resolve(manifest, name=args.name, overrides=args.override, workloads=workloads)
    if not args.distributed:
        groups = registry.distributed_workloads
        if any(point.definition.workload in groups for point in selected):
            raise ValueError("Group measurements require --distributed on all participating ranks")
    source = source_metadata(ROOT)
    with ExitStack() as stack:
        rank = 0
        if args.distributed:
            rank = stack.enter_context(_world(args.device))
        result = run_manifest(manifest, registry=registry, name=args.name, overrides=args.override, workloads=workloads,
                              seeds=(args.seed,), device=args.device, warmup=args.warmup,
                              repeats=args.repeats, verify_timed=args.verify_timed,
                              mode=args.bench_mode, implementations=args.implementation,
                              measurement=args.measurement)
    if rank:
        return result.passed, None
    if args.format == "text":
        return result.passed, "development  " + result.format_text()
    body = result.to_dict()
    body["policy"] = "development"
    for row in body["reports"]:
        row["conditions"].update(source)
    return result.passed, body


def main(argv=None) -> int:
    # These experiments may select a different framework checkout. Dispatch
    # before arguments() imports TierWeave, using only known entry points.
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("training-optimizer", "training-scale", "tp-optimizer", "decode-graph", "python-overhead"):
        from importlib import import_module

        experiment = import_module("examples.benchmarking.experiments." + argv[0].replace("-", "_"))
        experiment.main(argv[1:])
        return 0

    args = arguments(argv)
    try:
        from tierweave.benchmarking import format_report

        if args.case == "compare":
            from tierweave.benchmarking import compare_reports

            result = compare_reports(args.baseline, args.current, max_regression_percent=args.max_regression_percent)
            print(result.format_text() if args.format == "text" else json.dumps(result.to_dict(), allow_nan=False))
            return int(not result.passed)

        if args.case in ("list", "run"):
            with redirect_stdout(sys.stderr):
                passed, result = _experiments(args)
            if result is not None:
                print(result if args.format == "text" else json.dumps(result, allow_nan=False))
            return int(not passed)

        if args.case == "options":
            from tierweave.training import get_offload_registry, get_precision_registry, get_training_registry

            registry = {"training": get_training_registry, "offload": get_offload_registry,
                        "precision": get_precision_registry}[args.registry]()
            if args.candidate is None:
                print(registry.to_json())
                return 0
            result = registry.describe_changes({} if args.reference is None else args.reference, args.candidate)
            print(json.dumps(result, allow_nan=False))
            return int(result["changes"] is None)

        # Optional native implementations may print diagnostics while preparing.
        with redirect_stdout(sys.stderr):
            report = _interactive(args)
        body = report.to_dict()
        if args.min_speedup is not None:
            ratios = [r["median_speedup"] for r in body["results"]
                      if r["candidate"] != body["performance_baseline"] and r["seconds"]
                      and r["status"] in ("reference", "passed", "measured", "mismatch")]
            body["min_speedup"] = args.min_speedup
            body["performance_passed"] = bool(ratios) and all(
                ratio is not None and ratio >= args.min_speedup for ratio in ratios)
        if args.format == "text":
            print(format_report(report))
            if "performance_passed" in body:
                print(f"Minimum speedup  {args.min_speedup}x   {'PASS' if body['performance_passed'] else 'FAIL'}")
        else:
            print(json.dumps(body, allow_nan=False))
    except Exception as error:
        print(f"benchmark: {type(error).__name__}: {error}", file=sys.stderr)
        if error.__cause__ is not None:
            print(f"related error: {error.__cause__}", file=sys.stderr)
        return 1
    return int(not body.get("performance_passed", True) or not report.passed)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
