"""Compare numerical accuracy and wall time. Select a declaration or an interactive case.

    python scripts/benchmark.py list
    python scripts/benchmark.py run tierweave/training/engine/benchmark.json --name weight_prefetch --format text
    python scripts/benchmark.py official --target .
    python scripts/benchmark.py rms-norm --shape 2 8 64
    python scripts/benchmark.py attention-training --heads 4
    python scripts/benchmark.py prefix-reuse --branches 8
    python scripts/benchmark.py gradient-accumulation --contributions 8
    python scripts/benchmark.py training-step --option offload.weight
    python scripts/benchmark.py options offload --candidate '{"offload.grad":true}'
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def arguments(argv=None):
    from tierweave.benchmarking.torch_support import validate_device

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="case", required=True)
    listing = commands.add_parser("list", help="Validate and list the source tree's benchmark definitions")
    listing.add_argument("--format", choices=("text", "json"), default="text")
    official = commands.add_parser("official", help="Evaluate a checkout against this evaluator's fixed suite")
    official.add_argument("--target", required=True, type=Path, help="Path to a trusted TierWeave source checkout")
    official.add_argument("--device", default="cpu")
    official.add_argument("--format", choices=("text", "json"), default="json")
    options = commands.add_parser("options", help="Inspect training options or compare two JSON configurations")
    options.add_argument("registry", choices=("training", "offload", "precision"))
    options.add_argument("--reference", help="Reference JSON object, defaults to registry defaults")
    options.add_argument("--candidate", help="Candidate JSON object, omit to print the registry schema")
    for name, description in (
        ("run", "Execute a benchmark.json experiment or sweep"),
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
        command.add_argument("--seed", type=int, default=2026, help="Seed for weights and inputs")
        command.add_argument("--format", choices=("text", "json"), default="json")
        if name == "run":
            command.add_argument("manifest", type=Path)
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
            if name == "rms-norm":
                command.add_argument("--mode", choices=("training", "prefill", "decode"), default="training")
            else:
                command.add_argument("--heads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.case == "list":
        return args
    if args.case == "options":
        if args.reference is not None and args.candidate is None:
            parser.error("--reference requires --candidate")
        return args
    try:
        validate_device(args.device)
    except ValueError as exc:
        parser.error(str(exc))
    if args.case == "official":
        return args
    if args.warmup < 0 or args.repeats < 1 or not 0 <= args.seed < 2**63:
        parser.error("warmup must be nonnegative, repeats positive, and seed in [0, 2**63)")
    if args.case == "run":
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


def benchmark_case(args):
    from benchmarks.catalog import open_case

    options = {"device": args.device, "seed": args.seed}
    options.update({k: getattr(args, k) for k in ("rtol", "atol") if getattr(args, k) is not None})
    if args.case == "training-step":
        return open_case(f"training.{args.workload}.adamw_step", workload=args.workload, option=args.option,
                         reference=args.reference, candidate=args.candidate, microbatches=args.microbatches,
                         batch_size=args.batch_size, width=args.width, **options)
    if args.case == "gradient-accumulation":
        return open_case("training.gradient_accumulation", elements=args.elements,
                         contributions=args.contributions, **options)
    if args.case == "prefix-reuse":
        return open_case("inference.prefix_reuse", branches=args.branches, prompt_length=args.prompt_length,
                         steps=args.steps, page_size=args.page_size, **options)
    options.update(shape=tuple(args.shape), dtype=args.dtype)
    if args.case == "rms-norm":
        return open_case("norm.rms", mode=args.mode, **options)
    return open_case("attention.causal.training", num_heads=args.heads, **options)


def _experiments(args):
    from benchmarks.catalog import load_comparisons
    from benchmarks.suite import evaluate, source_metadata, suite_result

    if args.case == "list":
        items = [{"manifest": path.relative_to(ROOT).as_posix(), "name": point.name,
                  "workload": point.workload, "label": point.label}
                 for path in sorted((ROOT / "tierweave").rglob("benchmark.json"))
                 for point in load_comparisons(path)]
        if args.format == "json":
            return True, items
        return True, "\n".join(f"{row['manifest']}  {row['label']}" for row in items)

    points = load_comparisons(args.manifest, name=args.name)
    rows = evaluate(points, seeds=(args.seed,), device=args.device, warmup=args.warmup,
                    repeats=args.repeats, source=source_metadata(ROOT))
    return suite_result(rows, policy="development", provenance={}, output_format=args.format)


def main(argv=None) -> int:
    args = arguments(argv)
    try:
        if args.case == "official":
            # Start from a clean interpreter so the target can never inherit local production imports.
            return subprocess.run([sys.executable, "-I", "-B", str(ROOT / "benchmarks/official.py"),
                                   str(args.target.resolve()), args.device, args.format]).returncode
        from tierweave.benchmarking import format_report, run_benchmark
        from benchmarks.suite import source_metadata

        if args.case in ("list", "run"):
            with redirect_stdout(sys.stderr):
                passed, result = _experiments(args)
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
        with redirect_stdout(sys.stderr), benchmark_case(args) as (case, candidates):
            case = replace(case, conditions={**case.conditions, **source_metadata(ROOT)})
            report = run_benchmark(case, candidates, warmup=args.warmup, repeats=args.repeats)
        body = report.to_dict()
        if args.min_speedup is not None:
            ratios = [r["median_speedup"] for r in body["results"] if r["status"] in ("passed", "mismatch")]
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
    return int(not body.get("performance_passed", True) or not report.results or report.results[0].status != "reference"
               or any(result.status == "mismatch" for result in report.results))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
