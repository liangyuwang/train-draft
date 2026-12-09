"""Compare complete FlashInfer decode calls with and without native CUDA replay.

Run from the repository root in an existing NVIDIA GPU / FlashInfer environment:
    python scripts/benchmark_decode_graph.py --batch-sizes 1 4 --histories 128 512

Both modes reuse identical random weights and CPU token traces. Timing covers
InferenceEngine.decode through completed CPU logits, including host dispatch,
page metadata/planning and transfers. Model construction, graph preparation,
replay verification, prefill, warmup, validation and shutdown are outside the
measured samples. Optional low-precision kernels are identical in both modes.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--histories", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--prefill-chunk-size", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--workspace-mib", type=int, default=32)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--hidden-size", type=int, default=768)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--vocab-size", type=int, default=50304)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--compute-kernels", choices=("none", "fp8", "nvfp4"), default="none",
                        help="Use matching FlashInfer GELU MLP/head kernels in both modes; graph mode also captures them")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, help="Leave unset to retain PyTorch / OMP thread configuration")
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--atol", type=float, default=0.02)
    parser.add_argument("--min-speedup", type=float,
                        help="Optional environment-specific median latency acceptance ratio (eager / graph)")
    args = parser.parse_args(argv)
    for name in ("steps", "warmup", "repeats", "prefill_chunk_size", "page_size", "workspace_mib",
                 "layers", "hidden_size", "heads", "vocab_size"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("batch_sizes", "histories"):
        values = getattr(args, name)
        if any(value < 1 for value in values) or len(set(values)) != len(values):
            parser.error(f"--{name.replace('_', '-')} must contain distinct positive integers")
    if args.hidden_size % args.heads:
        parser.error("--hidden-size must be divisible by --heads")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be positive")
    if any(not math.isfinite(value) or value < 0 for value in (args.rtol, args.atol)):
        parser.error("--rtol and --atol must be finite and nonnegative")
    if args.min_speedup is not None and (not math.isfinite(args.min_speedup) or args.min_speedup <= 0):
        parser.error("--min-speedup must be finite and positive")
    return args


def summarize(samples: list[float], batch_size: int) -> dict[str, Any]:
    """A decode step emits one token per request; do not divide latency by batch."""
    if not samples or any(not math.isfinite(value) or value <= 0 for value in samples):
        raise ValueError("Latency samples must be finite and positive")
    ordered = sorted(samples)
    return {"median_ms": 1000 * statistics.median(ordered),
            "p95_ms": 1000 * ordered[math.ceil(0.95 * len(ordered)) - 1],
            "tokens_per_second": len(samples) * batch_size / sum(samples),
            "samples_ms": [1000 * value for value in samples]}


def verify_replay(engine: Any, prompts: Any, token: Any, *, prefill_chunk_size: int,
                  expected_calls: int) -> int:
    """Probe a disposable request before timing; no instrumentation survives it."""
    from unittest.mock import patch
    from tierweave.runtime.backends.graphs import PreparedCUDAGraph

    ids = tuple(f"probe-{index}" for index in range(prompts.shape[0]))
    for identifier in ids:
        engine.create(identifier)
    for offset in range(0, prompts.shape[1], prefill_chunk_size):
        engine.prefill(ids, prompts[:, offset:offset + prefill_chunk_size])
    calls = 0
    native_call = PreparedCUDAGraph.__call__

    def replay(graph, *operands):
        nonlocal calls
        calls += 1
        return native_call(graph, *operands)

    with patch.object(PreparedCUDAGraph, "__call__", replay):
        engine.decode(ids, token)
    if calls != expected_calls:
        raise AssertionError(f"Decode replay probe expected {expected_calls} native calls, observed {calls}")
    for identifier in ids:
        engine.release(identifier)
    return calls


def run_trace(engine: Any, prompts: Any, continuation: Any, *, warmup: int,
              prefill_chunk_size: int, clock=perf_counter) -> tuple[dict[str, Any], list[Any]]:
    """Run one deterministic trace; the engine owns completion and CPU results."""
    ids = tuple(f"request-{index}" for index in range(prompts.shape[0]))
    for identifier in ids:
        engine.create(identifier)
    start = clock()
    for offset in range(0, prompts.shape[1], prefill_chunk_size):
        engine.prefill(ids, prompts[:, offset:offset + prefill_chunk_size])
    prefill_seconds = clock() - start
    start = clock()
    outputs = []
    for offset in range(warmup):
        outputs.append(engine.decode(ids, continuation[:, offset:offset + 1]))
    warmup_seconds = clock() - start
    samples = []
    for offset in range(warmup, continuation.shape[1]):
        start = clock()
        output = engine.decode(ids, continuation[:, offset:offset + 1])
        samples.append(clock() - start)
        outputs.append(output)
    expected_length = prompts.shape[1] + continuation.shape[1]
    if any(engine.cached_length(identifier) != expected_length for identifier in ids):
        raise AssertionError("Decode trace did not commit the expected cache lengths")
    return {"prefill_seconds": prefill_seconds, "warmup_seconds": warmup_seconds,
            "samples_seconds": samples}, outputs


def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from tierweave.inference.adapters.gpt import gpt_adapter
    from tierweave.inference.engine.execution import InferenceEngine
    from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.hip is not None:
        return {"status": "not_run", "reason": "Requires an NVIDIA GPU"}
    if importlib.util.find_spec("flashinfer") is None:
        return {"status": "not_run", "reason": "Requires an existing compatible flashinfer-python installation"}
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(args.seed)
    max_seq_len = max(args.histories) + args.warmup + args.steps
    config = GPTConfig(vocab_size=args.vocab_size, max_seq_len=max_seq_len,
                       num_layers=args.layers, hidden_size=args.hidden_size, num_heads=args.heads,
                       dropout=0.0, bias=False)
    components = (GPTComponents(attention="flashinfer") if args.compute_kernels == "none" else
                  GPTComponents(attention="flashinfer", mlp=f"flashinfer_{args.compute_kernels}_gelu",
                                head=f"flashinfer_{args.compute_kernels}"))
    model = build_gpt(config, components).eval()
    weights = {name: value.detach() for name, value in model.named_parameters()}
    count = sum(value.numel() for value in weights.values())
    model.to("meta")
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                           stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT,
                                            stderr=subprocess.DEVNULL, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    try:
        flashinfer_version = importlib.metadata.version("flashinfer-python")
    except importlib.metadata.PackageNotFoundError:
        flashinfer_version = "unknown"
    result = {"status": "completed", "revision": revision, "dirty": dirty,
              "torch": torch.__version__, "cuda": torch.version.cuda, "flashinfer": flashinfer_version,
              "device": str(device), "device_family": "NVIDIA GPU", "dtype": args.dtype,
              "components": asdict(components), "compute_kernels": args.compute_kernels,
              "threads": torch.get_num_threads(), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
              "model": asdict(config), "parameters_M": count / 1e6, "parameters_B": count / 1e9,
              "seed": args.seed, "repeats": args.repeats, "warmup": args.warmup, "steps": args.steps,
              "rtol": args.rtol, "atol": args.atol, "page_size": args.page_size,
              "workspace_mib": args.workspace_mib, "prefill_chunk_size": args.prefill_chunk_size,
              "measurement": "wall-clock engine.decode through CPU logits; no sampling or HTTP",
              "cases": []}
    for batch in args.batch_sizes:
        for history in args.histories:
            generator = torch.Generator().manual_seed(args.seed + batch * 1000003 + history)
            prompts = torch.randint(config.vocab_size, (batch, history), generator=generator)
            continuation = torch.randint(config.vocab_size, (batch, args.warmup + args.steps), generator=generator)
            pages = batch * math.ceil(max_seq_len / args.page_size)
            trials = {"eager": [], "graph": []}
            max_error = 0.0
            argmax_differences = 0
            for repeat in range(args.repeats):
                outputs = {}
                # Alternate order to reduce systematic cache/thermal order bias.
                for mode in (("eager", "graph") if repeat % 2 == 0 else ("graph", "eager")):
                    options = {"workspace_bytes": args.workspace_mib << 20,
                               "decode_graph_batch_sizes": (batch,) if mode == "graph" else ()}
                    torch.cuda.synchronize(device)
                    started = perf_counter()
                    graph_options = ({"compute_graph_rows": (batch,)}
                                     if mode == "graph" and args.compute_kernels != "none" else {})
                    adapter = gpt_adapter(model, dtype=dtype, backend_options={"flashinfer": options},
                                          **graph_options)
                    with InferenceEngine(adapter, device=device, num_pages=pages, page_size=args.page_size,
                                         max_batch_size=batch,
                                         max_batch_tokens=batch * min(max_seq_len, args.prefill_chunk_size),
                                         weight_values=weights) as engine:
                        torch.cuda.synchronize(device)
                        setup_seconds = perf_counter() - started
                        expected_calls = (args.layers + (2 * args.layers + 1 if args.compute_kernels != "none" else 0)
                                          if mode == "graph" else 0)
                        started = perf_counter()
                        probe_replays = verify_replay(engine, prompts, continuation[:, :1],
                            prefill_chunk_size=args.prefill_chunk_size, expected_calls=expected_calls)
                        probe_seconds = perf_counter() - started
                        torch.cuda.reset_peak_memory_stats(device)
                        metrics, outputs[mode] = run_trace(engine, prompts, continuation, warmup=args.warmup,
                                                          prefill_chunk_size=args.prefill_chunk_size)
                        metrics.update(setup_seconds=setup_seconds, probe_seconds=probe_seconds,
                                       probe_replays=probe_replays,
                                       peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
                        trials[mode].append(metrics)
                for eager, graph in zip(outputs["eager"], outputs["graph"]):
                    if eager.device.type != "cpu" or graph.device.type != "cpu":
                        raise AssertionError("Benchmark requires completed CPU logits from the engine")
                    torch.testing.assert_close(graph, eager, rtol=args.rtol, atol=args.atol)
                    max_error = max(max_error, (graph.float() - eager.float()).abs().max().item())
                    argmax_differences += int((eager.argmax(-1) != graph.argmax(-1)).sum().item())
            summary = {mode: summarize([value for trial in records for value in trial["samples_seconds"]], batch)
                       for mode, records in trials.items()}
            speedup = summary["eager"]["median_ms"] / summary["graph"]["median_ms"]
            result["cases"].append({"batch_size": batch, "prompt_tokens": history,
                "measured_context_start": history + args.warmup,
                "median_speedup": speedup, "max_abs_logit_error": max_error,
                "argmax_differences": argmax_differences, "latency": summary, "trials": trials})
    if args.min_speedup is not None:
        result["min_speedup"] = args.min_speedup
        result["accepted"] = all(case["median_speedup"] >= args.min_speedup for case in result["cases"])
    return result


def main() -> None:
    args = arguments()
    sys.path.insert(0, str(ROOT))
    result = benchmark(args)
    print(json.dumps(result, indent=2))
    if result["status"] != "completed":
        raise SystemExit(2)
    if result.get("accepted") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
