"""Full hidden-state GDN versus installed official FLA; independent ablations.

No packages are installed. All native variants use the same session lifecycle.
Timing includes host dispatch and device completion. Cache contents are not
flushed: first invocation means first in this session, NOT a cold-DRAM run.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import sys
import time
import traceback

VARIANTS = {
    "native_cublas": {},
    "native_l2": {"cache_weights": True},
    "native_prewarm": {"prewarm_weights": True},
    "native_l2_prewarm": {"cache_weights": True, "prewarm_weights": True},
    "native_l2_prewarm_overlap": {"cache_weights": True, "prewarm_weights": True, "overlap": True},
    "native_scalar": {"gemm": "scalar", "parallel_recurrence": False},
    "native_tiled": {"gemm": "tiled"},
    "native_cublas_serial": {"parallel_recurrence": False},
    "native_stage": {"stage_weights": True},
    "native_window_recurrent": {"recurrence": "recurrent"},
    "native_window_wy": {"recurrence": "wy"},
    "native_window_auto": {"recurrence": "auto"},
    "native_window_auto_policy": {"recurrence": "auto", "cache_weights": True},
    "native_window_auto_prewarm": {"recurrence": "auto", "prewarm_weights": True},
    "native_window_auto_cache": {"recurrence": "auto", "cache_weights": True, "prewarm_weights": True},
    "native_window_auto_overlap": {"recurrence": "auto", "cache_weights": True, "prewarm_weights": True, "overlap": True},
}
DEFAULT_VARIANTS = ["native_cublas", "native_window_recurrent", "native_window_wy",
                    "native_window_auto", "native_window_auto_cache", "native_window_auto_overlap"]


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


def percentile(values, fraction):
    values = sorted(values)
    return values[min(len(values)-1, int((len(values)-1)*fraction))]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/shared_attn_speed.json"))
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 2048, 8192])
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--key-dim", type=int, default=64)
    parser.add_argument("--value-dim", type=int, default=96)
    parser.add_argument("--loops", type=int, default=4)
    parser.add_argument("--conv-size", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--window-size", type=int, default=2048, help="outer capacity for native_window_* variants")
    parser.add_argument("--wy-chunk-size", type=int, choices=[16, 32, 64], default=32)
    parser.add_argument("--wy-min-tokens", type=int, default=256)
    parser.add_argument("--state-stride", type=int, default=2)
    parser.add_argument("--fla-chunk-size", type=int, choices=[16, 32, 64], default=64)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--phases", nargs="+", choices=["prefill", "backward", "forward_backward", "decode"],
                        default=["prefill", "backward", "forward_backward", "decode"])
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=DEFAULT_VARIANTS)
    parser.add_argument("--allow-tf32", action="store_true", help="explicit reduced-precision cuBLAS / PyTorch GEMM policy")
    parser.add_argument("--l2-fraction", type=float, default=.5)
    parser.add_argument("--l2-window-bytes", type=int, default=0)
    parser.add_argument("--l2-offset-bytes", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if min(args.lengths+[args.repeats, args.decode_steps, args.chunk_size, args.state_stride, args.window_size, args.wy_min_tokens]) < 1 or args.warmup < 0:
        parser.error("lengths/repeats/chunks/stride/decode steps must be positive; warmup nonnegative")
    if not 0 < args.l2_fraction <= 1 or min(args.l2_window_bytes, args.l2_offset_bytes) < 0:
        parser.error("invalid L2 budget or window")
    if args.allow_tf32 and any(VARIANTS[n].get("gemm", "cublas") != "cublas" for n in args.variants):
        parser.error("--allow-tf32 requires cuBLAS variants; run scalar/tiled diagnostics separately in strict FP32")
    report = {"status": "starting", "gpu_executed": False,
              "baseline": "official FLA GDN operators + identical NVlabs attention shell",
              "dtype": "float32", "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "results": [], "accuracy_preflight": [], "python": platform.python_version(),
              "timing_contract": {
                  "primary": "synchronized host wall time; dispatch, allocations and completion included",
                  "event_ms": "device-event interval, not sum of isolated kernel durations",
                  "setup_and_first_call_ms": "session creation, first invocation and required graph/prompt setup; no deliberate cache flush",
                  "backward": "fresh forward graph prepared and synchronized outside each steady timed backward",
                  "decode": "prompt prefill excluded from steady timing; fixed prefix then sequential one-token calls",
                  "native_lifecycle": "ALL native variants reuse a session across calls; close excluded from steady time",
                  "overlap": "optional D2D checkpoint/prefetch using events, not CPU offload/TMA",
                  "memory": "torch peaks include session scratch; scratch_bytes is a subset, not additive; CUDA library internal allocations excluded",
                  "training_policy": "native boundary checkpoints/recompute versus ordinary FLA autograd",
                  "cache": "policy/prewarm do not change GEMM or recurrence; no guaranteed L2 residency",
                  "window": "legacy variants use chunk_size; native_window_* use window_size; compare window_recurrent to window_wy to isolate WY",
                  "wy": "strict FP32 core; allow_tf32 affects shell GEMMs only; singleton decode always recurrent",
                  "bf16": "not implemented; no cross-dtype comparisons"}}
    try:
        missing = [name for name in ("torch", "fla") if importlib.util.find_spec(name) is None]
        if missing:
            report.update(status="unavailable", missing_dependencies=missing)
            write_report(args.report, report)
            print("Unavailable: missing %s. Nothing installed; no GPU benchmark ran." % ", ".join(missing), file=sys.stderr)
            return 2
        import torch
        from shared_gdn.core import Config
        from .module import native_forward, make_flat_parameters, cache_shape, load_extension, WeightCacheSession
        from .fla_reference import fla_loop, fla_metadata
        if not torch.cuda.is_available():
            report.update(status="unavailable", reason="torch.cuda.is_available() is false")
            write_report(args.report, report)
            return 2
        torch.cuda.set_device(args.device)
        torch.set_float32_matmul_precision("high" if args.allow_tf32 else "highest")
        torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        try:
            load_extension()
        except RuntimeError as exc:
            report.update(status="unavailable", reason=str(exc))
            write_report(args.report, report)
            return 2
        cfg = Config(args.dim, args.heads, args.key_dim, args.value_dim, args.loops, args.conv_size)
        report["configuration"] = asdict(cfg)
        report["environment"] = {"torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
            "fla": fla_metadata(), "torch_tf32": args.allow_tf32,
            "fla_internal_precision": "FLA Triton kernels choose their own dot/solve precision; torch flags do not override it"}
        device = torch.device(args.device)
        rng = torch.Generator(device=device).manual_seed(args.seed)
        base_params = make_flat_parameters(cfg, device=device, dtype=torch.float32, seed=args.seed)
        names = ["fla"] + args.variants

        def options(name):
            return dict(gemm="cublas", parallel_recurrence=True, cache_weights=False,
                        prewarm_weights=False, stage_weights=False, overlap=False,
                        allow_tf32=args.allow_tf32, recurrence="recurrent", wy_chunk_size=args.wy_chunk_size,
                        wy_min_tokens=args.wy_min_tokens, l2_fraction=args.l2_fraction,
                        l2_window_bytes=args.l2_window_bytes, l2_offset_bytes=args.l2_offset_bytes) | VARIANTS.get(name, {})

        def scope(name, p):
            return nullcontext(None) if name == "fla" else WeightCacheSession(p, **options(name))

        def run(name, session, x, p, s, decode=False):
            if name == "fla":
                return fla_loop(x, p, cfg, initial=s, mode="decode" if decode else "chunk", chunk_size=args.fla_chunk_size)
            return native_forward(x, p, cfg, initial=s, chunk_size=1 if decode else args.chunk_size,
                                  window_size=1 if decode else (args.window_size if name.startswith("native_window_") else 0),
                                  state_stride=args.state_stride, session=session, **options(name))

        def metrics(actual, expected, label, gradient=False):
            a, e = actual.detach().float(), expected.detach().float()
            atol, rtol = (2e-3, 5e-3) if gradient else (5e-4, 3e-3)
            # Same thresholds with TF32: report failures, never silently relax.
            torch.testing.assert_close(a, e, atol=atol, rtol=rtol, msg=label)
            return {"max_abs": (a-e).abs().max().item() if a.numel() else 0.,
                    "relative_l2": (torch.linalg.vector_norm(a-e)/(torch.linalg.vector_norm(e)+1e-20)).item(),
                    "atol": atol, "rtol": rtol}

        def collect(name, x, initial, dy, ds, need_grad):
            xx = x.detach().clone().requires_grad_(need_grad)
            pp = base_params.detach().clone().requires_grad_(need_grad)
            ii = initial.detach().clone().requires_grad_(need_grad)
            with scope(name, pp) as session:
                with torch.set_grad_enabled(need_grad):
                    y, s = run(name, session, xx, pp, ii)
                    grads = torch.autograd.grad((y, s), (xx, pp, ii), (dy, ds)) if need_grad else None
            return (y.detach(), s.detach()), grads

        for length in args.lengths:
            x = torch.randn((length, cfg.dim), device=device, generator=rng)*.3
            initial = torch.zeros(cache_shape(cfg), device=device)
            dy = torch.randn(x.shape, device=device, generator=rng)*.1
            ds = torch.randn(initial.shape, device=device, generator=rng)*.05
            decode_x = torch.randn((args.decode_steps, cfg.dim), device=device, generator=rng)*.3
            train_check = any(p in args.phases for p in ("backward", "forward_backward"))
            reference, reference_grad = collect("fla", x, initial, dy, ds, train_check)
            report["gpu_executed"] = True
            for name in names:
                checked, grad = collect(name, x, initial, dy, ds, train_check)
                accuracy = {"variant": name, "length": length, "outputs": metrics(checked[0], reference[0], name+" y"),
                            "cache": metrics(checked[1], reference[1], name+" cache")}
                if train_check:
                    accuracy["gradients"] = {key: metrics(a, e, name+" "+key, True)
                                            for key, a, e in zip(("dx", "dparams", "dinitial"), grad, reference_grad)}
                report["accuracy_preflight"].append(accuracy)
                del checked, grad
                if "decode" in args.phases:
                    with scope(name, base_params) as session, torch.no_grad():
                        sn, sf = reference[1], reference[1]
                        for token in decode_x.split(1):
                            yn, sn = run(name, session, token, base_params, sn, True)
                            yf, sf = run("fla", None, token, base_params, sf, True)
                            metrics(yn, yf, name+" decode"); metrics(sn, sf, name+" decode cache")
                    accuracy["decode_checked_tokens"] = args.decode_steps
                for phase in args.phases:
                    training = phase in ("backward", "forward_backward")
                    xx = x.detach().clone().requires_grad_(training)
                    pp = base_params.detach().clone().requires_grad_(training)
                    ii = initial.detach().clone().requires_grad_(training)
                    torch.cuda.synchronize()
                    setup_start = time.perf_counter()
                    with scope(name, pp) as session:
                        prompt_cache = None
                        if phase == "decode":
                            with torch.no_grad():
                                _, prompt_cache = run(name, session, xx, pp, ii)

                        def prepare():
                            if phase == "backward":
                                y, s = run(name, session, xx, pp, ii)
                                return lambda: torch.autograd.grad((y, s), (xx, pp, ii), (dy, ds))
                            if phase == "forward_backward":
                                def train():
                                    y, s = run(name, session, xx, pp, ii)
                                    return torch.autograd.grad((y, s), (xx, pp, ii), (dy, ds))
                                return train
                            def inference():
                                with torch.no_grad():
                                    if phase == "prefill":
                                        return run(name, session, xx, pp, ii)
                                    state = prompt_cache
                                    for token in decode_x.split(1):
                                        y, state = run(name, session, token, pp, state, True)
                                    return y, state
                            return inference

                        call = prepare(); result = call(); torch.cuda.synchronize()
                        setup_ms = (time.perf_counter()-setup_start)*1e3
                        del result, call
                        for _ in range(args.warmup):
                            call = prepare(); result = call(); torch.cuda.synchronize(); del result, call
                        wall, event, peaks, increments, resident = [], [], [], [], []
                        for _ in range(args.repeats):
                            call = prepare()
                            torch.cuda.synchronize()
                            allocated = torch.cuda.memory_allocated(); resident.append(allocated)
                            torch.cuda.reset_peak_memory_stats()
                            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            began = time.perf_counter(); start.record()
                            result = call()
                            end.record(); torch.cuda.synchronize()
                            wall.append((time.perf_counter()-began)*1e3); event.append(start.elapsed_time(end))
                            peak = torch.cuda.max_memory_allocated(); peaks.append(peak); increments.append(max(0, peak-allocated))
                            del result, call
                        stats = session.stats() if session is not None else None
                    median = statistics.median(wall)
                    tokens = args.decode_steps if phase == "decode" else length
                    row = {"variant": name, "phase": phase, "length": length,
                           "setup_and_first_call_ms": setup_ms,
                           "host_ms_median": median, "host_ms_p10": percentile(wall, .1),
                           "host_ms_p90": percentile(wall, .9), "event_ms_median": statistics.median(event),
                           "tokens_per_second": tokens*1000/median, "ms_per_token": median/tokens,
                           "peak_torch_allocated_bytes": max(peaks), "incremental_torch_peak_bytes": max(increments),
                           "baseline_torch_allocated_bytes": max(resident), "session_stats": stats,
                           "samples_host_ms": wall, "samples_event_ms": event,
                           "native_options": options(name) if name != "fla" else None,
                           "effective_window": None if name == "fla" else (1 if phase == "decode" else (args.window_size if name.startswith("native_window_") else args.chunk_size)),
                           "fla_chunk_size": args.fla_chunk_size if name == "fla" and phase != "decode" else None,
                           "wy_chunk_size": args.wy_chunk_size if name.startswith("native_window_") else None}
                    report["results"].append(row)
                    print("%s %s N=%d: %.4f ms" % (name, phase, length, median), flush=True)
                    write_report(args.report, report)
                    del xx, pp, ii, prompt_cache
            del reference, reference_grad
        fla_times = {(r["phase"], r["length"]): r["host_ms_median"] for r in report["results"] if r["variant"] == "fla"}
        for row in report["results"]:
            row["speedup_vs_fla"] = fla_times[row["phase"], row["length"]]/row["host_ms_median"]
        report["status"] = "passed"
        write_report(args.report, report)
        return 0
    except Exception as exc:
        report.update(status="failed", error=str(exc), traceback=traceback.format_exc())
        write_report(args.report, report)
        print(report["traceback"], file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
