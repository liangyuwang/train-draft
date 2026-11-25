"""Benchmark the direct native GDN operator against official FLA, without shell.

Identical FP32 q/k/v/log-decay/beta/initial-state values feed both implementations.
Accuracy gates run before timings. Training computes every input/state gradient;
decode uses FLA fused recurrent inference. No packages are installed.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import statistics
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from shared_gdn_cuda.torch.test_rule import (load_gpu, make_inputs, call_rule,
                                            evaluate_grad, decode_sequence, write_report, NAMES)
from shared_gdn_cuda.torch.test_accuracy import metric


def percentile(values, fraction):
    values = sorted(values)
    return values[min(len(values)-1, int((len(values)-1)*fraction))]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/rule_speed_fla.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 2048, 8192])
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--key-dim", type=int, default=64)
    parser.add_argument("--value-dim", type=int, default=96)
    parser.add_argument("--scale", type=float)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--fla-chunk-size", type=int, choices=[16, 32, 64], default=64)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--phases", nargs="+", choices=["prefill", "backward", "forward_backward", "decode"],
                        default=["prefill", "backward", "forward_backward", "decode"])
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--atol", type=float, default=5e-4)
    parser.add_argument("--rtol", type=float, default=3e-3)
    parser.add_argument("--grad-atol", type=float, default=2e-3)
    parser.add_argument("--grad-rtol", type=float, default=5e-3)
    args = parser.parse_args(argv)
    if min(args.lengths+[args.batch, args.heads, args.key_dim, args.value_dim, args.chunk_size,
                         args.repeats, args.decode_steps]) < 1 or args.warmup < 0:
        parser.error("all dimensions/repeats/chunks must be positive; warmup nonnegative")
    if min(args.atol, args.grad_atol) <= 0 or min(args.rtol, args.grad_rtol) < 0:
        parser.error("invalid tolerances")
    report = {
        "status": "starting", "gpu_executed": False, "baseline": "direct official FLA GDN operator",
        "dtype": "float32", "scope": "Only GDN rule; no shared-loop module, projections, norm, conv, gate activation or residual",
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "accuracy_preflight": [], "results": [],
        "timing_contract": {
            "primary": "synchronized host wall latency including Python/launch/allocation; CUDA event interval also reported",
            "native_execution": "direct rule uses PyTorch current CUDA stream asynchronously",
            "backward": "fresh forward graph prepared and synchronized outside each measured backward",
            "forward_backward": "fresh forward plus gradients dq/dk/dv/dg/dbeta/dh0; no optimizer",
            "decode": "prompt excluded; both start from same FLA-produced cache, then sequential single-token calls",
            "warmup_compilation": "excluded from measured samples for both implementations",
            "memory": "torch allocator peak and incremental peak over pre-call residency; correctness-oracle tensors remain resident",
            "dtype": "same FP32 inputs; no comparison against a lower-precision FLA workload",
        },
    }
    try:
        torch, device, native, official, metadata = load_gpu(args.device)
        report["environment"] = metadata
    except Exception as error:
        report.update(status="unavailable", reason=str(error))
        write_report(args.report, report)
        print("UNAVAILABLE: "+str(error), file=sys.stderr)
        return 2

    def fn(name, decode=False):
        return lambda data: call_rule(official if name == "fla" else native, data, args.scale,
                                     args.fla_chunk_size if name == "fla" else (1 if decode else args.chunk_size),
                                     ("decode" if decode else "chunk") if name == "fla" else None)
    def compare(actual, expected, gradient=False):
        result = metric(torch, actual, expected, args.grad_atol if gradient else args.atol,
                        args.grad_rtol if gradient else args.rtol)
        if not result["passed"]:
            raise AssertionError("Accuracy preflight failed; timing rejected: "+str(result))
        return result
    try:
        for index, length in enumerate(args.lengths):
            values = make_inputs(torch, device, args.seed+index, args.batch, length,
                                 args.heads, args.key_dim, args.value_dim)
            rng = torch.Generator(device=device).manual_seed(args.seed+1000+index)
            do = torch.randn(values[2].shape, generator=rng, device=device, dtype=torch.float32)*0.05
            dht = torch.randn(values[5].shape, generator=rng, device=device, dtype=torch.float32)*0.02
            train_check = any(phase in args.phases for phase in ("backward", "forward_backward"))
            if train_check:
                reference = evaluate_grad(torch, fn("fla"), values, do, dht)
                checked = evaluate_grad(torch, fn("native"), values, do, dht)
            else:
                with torch.inference_mode():
                    reference = fn("fla")(values)
                    checked = fn("native")(values)
            report["gpu_executed"] = True
            accuracy = {"length": length, "output": compare(checked[0], reference[0]),
                        "final_state": compare(checked[1], reference[1])}
            if train_check:
                accuracy["gradients"] = {name: compare(a, b, True) for name, a, b in zip(NAMES, checked[2], reference[2])}
            decode_values = make_inputs(torch, device, args.seed+2000+index, args.batch, args.decode_steps,
                                        args.heads, args.key_dim, args.value_dim)
            prompt = reference[1].detach()
            if "decode" in args.phases:
                with torch.inference_mode():
                    ny, ns = decode_sequence(torch, fn("native", True), decode_values, prompt)
                    fy, fs = decode_sequence(torch, fn("fla", True), decode_values, prompt)
                    accuracy["decode_output"] = compare(ny, fy)
                    accuracy["decode_final_state"] = compare(ns, fs)
                del ny, ns, fy, fs
            report["accuracy_preflight"].append(accuracy)
            del checked
            write_report(args.report, report)
            for name in ("fla", "native"):
                function = fn(name)
                for phase in args.phases:
                    leaves = tuple(value.detach().clone().requires_grad_(True) for value in values) if phase in (
                        "backward", "forward_backward") else None
                    def prepare():
                        if phase == "backward":
                            y, state = function(leaves)
                            return lambda: torch.autograd.grad((y, state), leaves, (do, dht), allow_unused=False)
                        if phase == "forward_backward":
                            def train():
                                y, state = function(leaves)
                                return torch.autograd.grad((y, state), leaves, (do, dht), allow_unused=False)
                            return train
                        if phase == "prefill":
                            def prefill():
                                with torch.inference_mode():
                                    return function(values)
                            return prefill
                        def decode():
                            with torch.inference_mode():
                                state = prompt
                                for token in range(args.decode_steps):
                                    part = tuple(t[:, token:token+1].contiguous() for t in decode_values[:5])+(state,)
                                    y, state = fn(name, True)(part)
                                return y, state
                        return decode
                    for _ in range(args.warmup):
                        invoke = prepare()
                        result = invoke()
                        torch.cuda.synchronize(device)
                        del result, invoke
                    wall, event, peaks, incremental, resident = [], [], [], [], []
                    for _ in range(args.repeats):
                        invoke = prepare()
                        torch.cuda.synchronize(device)
                        allocated = torch.cuda.memory_allocated(device)
                        resident.append(allocated)
                        torch.cuda.reset_peak_memory_stats(device)
                        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        began = time.perf_counter()
                        start.record()
                        result = invoke()
                        end.record()
                        torch.cuda.synchronize(device)
                        wall.append((time.perf_counter()-began)*1000)
                        event.append(start.elapsed_time(end))
                        peak = torch.cuda.max_memory_allocated(device)
                        peaks.append(peak)
                        incremental.append(max(0, peak-allocated))
                        del result, invoke
                    median = statistics.median(wall)
                    batch_tokens = args.batch*(args.decode_steps if phase == "decode" else length)
                    row = {"implementation": name, "phase": phase, "length": length, "batch": args.batch,
                           "host_ms_median": median, "host_ms_p10": percentile(wall, .1), "host_ms_p90": percentile(wall, .9),
                           "event_ms_median": statistics.median(event), "batch_tokens_per_second": batch_tokens*1000/median,
                           "ms_per_decode_step": median/args.decode_steps if phase == "decode" else None,
                           "peak_torch_allocated_bytes": max(peaks), "incremental_peak_bytes": max(incremental),
                           "baseline_torch_allocated_bytes": max(resident), "samples_host_ms": wall, "samples_event_ms": event}
                    report["results"].append(row)
                    write_report(args.report, report)
                    print("%s %s B=%d T=%d %.4f ms" % (name, phase, args.batch, length, median), flush=True)
                    del leaves
            del reference, values, decode_values, prompt
        baseline = {(row["phase"], row["length"]): row["host_ms_median"] for row in report["results"] if row["implementation"] == "fla"}
        for row in report["results"]:
            row["speedup_vs_fla"] = baseline[row["phase"], row["length"]]/row["host_ms_median"]
        report["status"] = "passed"
        write_report(args.report, report)
        return 0
    except Exception as error:
        report.update(status="failed", error=str(error), traceback=traceback.format_exc())
        write_report(args.report, report)
        print(report["traceback"], file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
