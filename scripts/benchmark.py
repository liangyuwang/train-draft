"""Compare numerical accuracy and wall time. Write a single JSON report to stdout.

    python scripts/benchmark.py rms-norm --shape 2 8 64
    python scripts/benchmark.py attention-training --heads 4
    python scripts/benchmark.py prefix-reuse --branches 8
    python scripts/benchmark.py gradient-accumulation --contributions 8
    python scripts/benchmark.py training-step --option offload.weight
    python scripts/benchmark.py options offload --candidate '{"offload.grad":true}'
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, replace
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
    options = commands.add_parser("options", help="Inspect training options or compare two JSON configurations")
    options.add_argument("registry", choices=("training", "offload", "precision"))
    options.add_argument("--reference", help="Reference JSON object, defaults to registry defaults")
    options.add_argument("--candidate", help="Candidate JSON object, omit to print the registry schema")
    for name, description in (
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
    if args.case == "options":
        if args.reference is not None and args.candidate is None:
            parser.error("--reference requires --candidate")
        return args
    try:
        validate_device(args.device)
    except ValueError as exc:
        parser.error(str(exc))
    if args.warmup < 0 or args.repeats < 1 or not 0 <= args.seed < 2**63:
        parser.error("warmup must be nonnegative, repeats positive, and seed in [0, 2**63)")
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


def source_metadata():
    try:
        revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                           stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"],
                                            stderr=subprocess.DEVNULL, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision = dirty = None
    return {"revision": revision, "dirty": dirty}


@contextmanager
def benchmark_case(args):
    tolerances = {key: getattr(args, key) for key in ("rtol", "atol") if getattr(args, key) is not None}
    if args.case == "training-step":
        from tierweave.training.engine.benchmark import training_step_case

        case = training_step_case(workload=args.workload, option=args.option, reference=args.reference,
                                  candidate=args.candidate, microbatches=args.microbatches, batch_size=args.batch_size,
                                  width=args.width, device=args.device, seed=args.seed, **tolerances)
        yield case, (case.variable,)
        return
    if args.case == "gradient-accumulation":
        from tierweave.training.state.benchmark import gradient_accumulation_case

        yield gradient_accumulation_case(elements=args.elements, contributions=args.contributions,
                                         device=args.device, seed=args.seed, **tolerances), ("bfloat16",)
        return
    if args.case != "prefix-reuse":
        options = dict(shape=tuple(args.shape), dtype=args.dtype, device=args.device, seed=args.seed, **tolerances)
        if args.case == "rms-norm":
            from tierweave.modeling.gpt.components.norm.benchmark import rms_norm_candidates, rms_norm_case

            yield rms_norm_case(mode=args.mode, **options), rms_norm_candidates()
        else:
            from tierweave.modeling.gpt.components.attention.benchmark import (
                attention_training_candidates, attention_training_case,
            )

            yield attention_training_case(num_heads=args.heads, **options), attention_training_candidates()
        return

    try:
        import torch
    except ImportError as error:
        raise RuntimeError("prefix-reuse requires an environment with PyTorch") from error
    from tierweave.benchmarking.torch_support import device_metadata, target_device
    from tierweave.inference import InferenceEngine, gpt_adapter
    from tierweave.inference.benchmark import prefix_reuse_case
    from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt

    device = target_device(torch, args.device)
    config = GPTConfig(vocab_size=64, max_seq_len=args.prompt_length + args.steps, num_layers=1,
                       hidden_size=32, num_heads=4, intermediate_size=64, dropout=0.0)
    components = GPTComponents(attention="sdpa")
    # Model initialization stays on CPU and restores the caller's RNG state.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.default_generator.manual_seed(args.seed)
        model = build_gpt(config, components).float().eval()
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    prompt = torch.randint(config.vocab_size, (1, args.prompt_length), generator=generator, device="cpu")
    continuation = torch.randint(config.vocab_size, (args.branches, args.steps), generator=generator, device="cpu")
    pages = args.branches * math.ceil(config.max_seq_len / args.page_size)
    with InferenceEngine(gpt_adapter(model), device=device, max_batch_size=args.branches,
                         max_batch_tokens=args.branches * args.prompt_length,
                         page_size=args.page_size, num_pages=pages) as engine:
        case = prefix_reuse_case(engine, prompt, continuation, **tolerances)
        case = replace(case, conditions={**case.conditions, **device_metadata(torch, device),
                                        "seed": args.seed, "model": asdict(config), "components": asdict(components)})
        yield case, ("fork",)


def main(argv=None) -> int:
    args = arguments(argv)
    try:
        from tierweave.benchmarking import run_benchmark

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
            case = replace(case, conditions={**case.conditions, **source_metadata()})
            report = run_benchmark(case, candidates, warmup=args.warmup, repeats=args.repeats)
        body = report.to_dict()
        if args.min_speedup is not None:
            ratios = [r["median_speedup"] for r in body["results"] if r["status"] in ("passed", "mismatch")]
            body["min_speedup"] = args.min_speedup
            body["performance_passed"] = bool(ratios) and all(
                ratio is not None and ratio >= args.min_speedup for ratio in ratios)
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
