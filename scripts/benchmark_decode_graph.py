"""Measure end-to-end dense GPT decode latency with eager and whole-model CUDA execution.

Run from the repository root in an existing NVIDIA GPU / FlashInfer environment:
    python scripts/benchmark_decode_graph.py --batch-sizes 1 4 --histories 128 512

Both modes reuse identical weights and prompts. The fixed-input decode trace
measures completed CPU logits. A separate greedy serving trace measures time
to first token and per-request inter-token latency at streaming publication.
Both modes use the same FlashInfer Attention implementation.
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
from queue import Queue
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
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, help="Leave unset to retain PyTorch / OMP thread configuration")
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--atol", type=float, default=0.02)
    parser.add_argument("--min-speedup", type=float, default=1.0,
                        help="Minimum eager/graph median speedup for CPU logits and serving inter-token latency")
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
    if not math.isfinite(args.min_speedup) or args.min_speedup <= 0:
        parser.error("--min-speedup must be finite and positive")
    return args


def latency_summary(samples: list[float]) -> dict[str, Any]:
    if not samples or any(not math.isfinite(value) or value <= 0 for value in samples):
        raise ValueError("Latency samples must be finite and positive")
    ordered = sorted(samples)
    return {"median_ms": 1000 * statistics.median(ordered),
            "p95_ms": 1000 * ordered[math.ceil(0.95 * len(ordered)) - 1],
            "samples_ms": [1000 * value for value in samples]}


def summarize(samples: list[float], batch_size: int) -> dict[str, Any]:
    """A decode step emits one token per request; do not divide latency by batch."""
    return {**latency_summary(samples), "tokens_per_second": len(samples) * batch_size / sum(samples)}


def verify_replay(engine: Any, prompts: Any, token: Any, *, prefill_chunk_size: int,
                  enabled: bool) -> int:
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

    def replay(graph, *operands, **kwargs):
        nonlocal calls
        result = native_call(graph, *operands, **kwargs)
        if result is None:
            return None
        calls += 1
        if not any(value.dtype == token.dtype and value.shape == token.shape for value in operands):
            raise AssertionError("Whole-model decode replay must consume token IDs")
        if tuple(result.shape) != (*token.shape, engine.limits.vocab_size):
            raise AssertionError("Whole-model decode replay must produce vocabulary logits")
        return result

    with patch.object(PreparedCUDAGraph, "__call__", replay):
        engine.decode(ids, token)
    if calls != int(enabled):
        raise AssertionError(f"Decode replay probe expected {int(enabled)} native calls, observed {calls}")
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


def run_greedy_serving(engine: Any, prompts: Any, *, steps: int, warmup: int,
                       prefill_chunk_size: int, clock=perf_counter) -> tuple[dict[str, Any], list[tuple[int, ...]]]:
    """Time a burst at the producer's streaming queues, independently of consumer scheduling."""
    from tierweave.inference import InferenceServing, SamplingParams, TokenEvent

    class TimedQueue(Queue):
        def __init__(self, capacity):
            super().__init__(maxsize=capacity)
            self.published = []

        def _put(self, event):
            super()._put(event)
            if isinstance(event, TokenEvent):
                self.published.append(clock())

    rows = prompts.tolist()
    count = 1 + warmup + steps
    params = SamplingParams(max_new_tokens=count, seed=0)
    queues = [TimedQueue(count + 1) for _ in rows]
    with InferenceServing(engine, max_pending=len(rows), max_batch_size=len(rows),
                          prefill_chunk_size=prefill_chunk_size, token_budget=engine.max_batch_tokens) as serving:
        # Release a single burst to the real scheduler. Install the timed
        # queues before it can publish any token, including the first one.
        with serving._condition:
            started = clock()
            handles = []
            for index, prompt in enumerate(rows):
                handle = serving.submit(prompt, params, request_id=f"greedy-{index}")
                handle._events = queues[index]
                handles.append(handle)
        results = [handle.result() for handle in handles]
    ttft, inter_token = [], []
    for result, queue in zip(results, queues):
        times = queue.published
        if result.finish_reason != "length" or len(times) != count or len(result.token_ids) != count:
            raise AssertionError("Greedy serving trace must publish every requested token")
        ttft.append(times[0] - started)
        inter_token.extend(times[index] - times[index - 1] for index in range(warmup + 1, count))
    return {"ttft_seconds": ttft, "inter_token_seconds": inter_token}, [result.token_ids for result in results]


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
    components = GPTComponents(attention="flashinfer")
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
              "device": str(device), "device_name": torch.cuda.get_device_name(device), "dtype": args.dtype,
              "components": asdict(components), "graph_scope": "model.forward",
              "threads": torch.get_num_threads(), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
              "model": asdict(config), "parameters_M": count / 1e6, "parameters_B": count / 1e9,
              "seed": args.seed, "repeats": args.repeats, "warmup": args.warmup, "steps": args.steps,
              "rtol": args.rtol, "atol": args.atol, "page_size": args.page_size,
              "workspace_mib": args.workspace_mib, "prefill_chunk_size": args.prefill_chunk_size,
              "measurement": "wall-clock engine.decode through CPU logits",
              "serving_measurement": "in-process greedy burst submission to first published token, then "
                                     "per-request publication intervals after warmup",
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
            greedy_sequence_mismatches = 0
            for repeat in range(args.repeats):
                outputs, greedy_ids = {}, {}
                # Alternate order to reduce systematic cache/thermal order bias.
                for mode in (("eager", "graph") if repeat % 2 == 0 else ("graph", "eager")):
                    torch.cuda.synchronize(device)
                    started = perf_counter()
                    adapter = gpt_adapter(model, dtype=dtype,
                        backend_options={"flashinfer": {"workspace_bytes": args.workspace_mib << 20}},
                        decode_graph_batch_sizes=(batch,) if mode == "graph" else ())
                    with InferenceEngine(adapter, device=device, num_pages=pages, page_size=args.page_size,
                                         max_batch_size=batch,
                                         max_batch_tokens=batch * min(max_seq_len, args.prefill_chunk_size),
                                         weight_values=weights) as engine:
                        torch.cuda.synchronize(device)
                        setup_seconds = perf_counter() - started
                        started = perf_counter()
                        probe_replays = verify_replay(engine, prompts, continuation[:, :1],
                            prefill_chunk_size=args.prefill_chunk_size, enabled=mode == "graph")
                        probe_seconds = perf_counter() - started
                        generation, greedy_ids[mode] = run_greedy_serving(engine, prompts, steps=args.steps,
                            warmup=args.warmup, prefill_chunk_size=args.prefill_chunk_size)
                        torch.cuda.reset_peak_memory_stats(device)
                        metrics, outputs[mode] = run_trace(engine, prompts, continuation, warmup=args.warmup,
                                                          prefill_chunk_size=args.prefill_chunk_size)
                        metrics.update(generation=generation, setup_seconds=setup_seconds, probe_seconds=probe_seconds,
                                       probe_replays=probe_replays,
                                       peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
                        trials[mode].append(metrics)
                greedy_sequence_mismatches += sum(eager != graph for eager, graph in
                                                  zip(greedy_ids["eager"], greedy_ids["graph"], strict=True))
                for eager, graph in zip(outputs["eager"], outputs["graph"]):
                    if eager.device.type != "cpu" or graph.device.type != "cpu":
                        raise AssertionError("Benchmark requires completed CPU logits from the engine")
                    torch.testing.assert_close(graph, eager, rtol=args.rtol, atol=args.atol)
                    max_error = max(max_error, (graph.float() - eager.float()).abs().max().item())
                    argmax_differences += int((eager.argmax(-1) != graph.argmax(-1)).sum().item())
            summary, serving_latency = {}, {}
            for mode, records in trials.items():
                summary[mode] = summarize([value for trial in records for value in trial["samples_seconds"]], batch)
                serving_latency[mode] = {}
                for name in ("ttft", "inter_token"):
                    samples = [value for trial in records for value in trial["generation"][name + "_seconds"]]
                    serving_latency[mode][name] = latency_summary(samples)
            speedup = summary["eager"]["median_ms"] / summary["graph"]["median_ms"]
            inter_token_speedup = (serving_latency["eager"]["inter_token"]["median_ms"] /
                                   serving_latency["graph"]["inter_token"]["median_ms"])
            result["cases"].append({"batch_size": batch, "prompt_tokens": history,
                "measured_context_start": history + args.warmup,
                "median_speedup": speedup, "max_abs_logit_error": max_error,
                "serving_latency": serving_latency, "inter_token_speedup": inter_token_speedup,
                "greedy_sequence_mismatches": greedy_sequence_mismatches,
                "argmax_differences": argmax_differences, "latency": summary, "trials": trials})
    result["min_speedup"] = args.min_speedup
    result["accepted"] = all(case["greedy_sequence_mismatches"] == 0 and
                             min(case["median_speedup"], case["inter_token_speedup"]) >= args.min_speedup
                             for case in result["cases"])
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
