"""NVTX entry point for real-GPU full-hidden-state GDN profiling.

No build, download or installation occurs. Run as a module from the repo root.
This measures one native configuration; use benchmark.py for FLA comparisons.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import importlib.util
import json
import math
import re
from pathlib import Path
import statistics
import sys
import time
import traceback


@contextmanager
def nvtx_range(torch, name, enabled=True):
    if enabled:
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if enabled:
            torch.cuda.nvtx.range_pop()


def report_result(args, result):
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n")
    print(text, flush=True)


def execute_forward(native_function, fla_function, args, inputs, params, cfg, state, session, options, *, decode=False):
    """Dispatch the exact benchmark implementation; FLA receives no native knobs."""
    if fla_function is not None:
        return fla_function(inputs,params,cfg,initial=state,mode="decode" if decode else "chunk",chunk_size=args.fla_chunk_size)
    return native_function(inputs,params,cfg,initial=state,
                           chunk_size=1 if decode else args.chunk_size,
                           window_size=1 if decode else args.window_size,
                           batch_tile=args.batch_tile,state_stride=args.state_stride,session=session,**options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prefill", "backward", "forward_backward", "decode"), default="prefill")
    parser.add_argument("--length", type=int, default=2048, help="prefill/training length; decode prompt length")
    parser.add_argument("--decode-steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--batch-tile", type=int, default=0)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--key-dim", type=int, default=64)
    parser.add_argument("--value-dim", type=int, default=96)
    parser.add_argument("--loops", type=int, default=4)
    parser.add_argument("--conv-size", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--fla-chunk-size", type=int, choices=(16,32,64), default=64)
    parser.add_argument("--window-size", type=int, default=2048)
    parser.add_argument("--recurrence", choices=("auto", "recurrent", "wy"), default="auto")
    parser.add_argument("--wy-chunk-size", type=int, choices=(16, 32, 64), default=32)
    parser.add_argument("--wy-min-tokens", type=int, default=256)
    parser.add_argument("--wy-precision", choices=("fp32", "bf16x6", "bf16"), default="fp32")
    parser.add_argument("--wy-core-precision", choices=("bf16x6", "bf16"), default="bf16x6")
    parser.add_argument("--parallel-param-grads", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--parallel-shell", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wy-tensor-backward", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wy-tensor-boundary", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wy-parallel-solve", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wy-value-tile", type=int, choices=(0, 1, 2, 4, 8, 16, 32), default=0)
    parser.add_argument("--wy-tensor-warps", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--param-grad-rows", type=int, choices=(128, 256, 512), default=256)
    parser.add_argument("--state-stride", type=int, default=2)
    parser.add_argument("--dtype", choices=("float32", "float64", "bfloat16"), default="float32")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=1, help="keep small under multi-pass Nsight Compute")
    parser.add_argument("--gemm", choices=("cublas", "tiled", "scalar"), default="cublas")
    parser.add_argument("--serial-recurrence", action="store_true")
    parser.add_argument("--matmul-precision", choices=("auto","fp32","tf32","bf16"), default="auto")
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--cache-weights", action="store_true", help="bounded persistence priority; no guaranteed residency")
    parser.add_argument("--prewarm-weights", action="store_true", help="explicit initial ld.global.cg weight read")
    parser.add_argument("--stage-weights", action="store_true", help="independent tiny-parameter shared-memory experiment")
    parser.add_argument("--overlap", action="store_true", help="independent D2D checkpoint/prefetch overlap")
    parser.add_argument("--l2-fraction", type=float, default=.5)
    parser.add_argument("--l2-window-bytes", type=int, default=0)
    parser.add_argument("--l2-offset-bytes", type=int, default=0)
    parser.add_argument("--profile-setup", action="store_true", help="also annotate session setup + first execution as gdn_setup")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--benchmark-report", type=Path, help="replay one measured benchmark row with its exact frozen options")
    parser.add_argument("--variant", default="native_window_autotuned")
    parser.add_argument("--allow-diagnostic", action="store_true", help="explicitly profile a finite but accuracy-failed measured row")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)
    frozen = None
    if args.run_id is not None and not re.fullmatch(r"[a-f0-9]{32}", args.run_id):
        parser.error("run-id must be 32 lowercase hex characters")
    if args.benchmark_report:
        from .native_traffic import resolve_row, replay_arguments
        frozen = resolve_row(args.benchmark_report,args.variant,args.phase,args.length,args.batch_size,
                             allow_diagnostic=args.allow_diagnostic)
        for key,value in replay_arguments(frozen).items():
            setattr(args,key,value)
        args.repeats = 1
    is_fla = frozen is not None and frozen["row"]["variant"] == "fla"
    range_name = "gdn_steady" + ("_"+args.run_id if args.run_id else "")
    positive = (args.batch_size, args.length, args.decode_steps, args.dim, args.heads, args.key_dim,
                args.value_dim, args.loops, args.conv_size, args.chunk_size,
                args.state_stride, args.repeats, args.wy_min_tokens)
    if min(positive) < 1 or args.warmup < 0 or args.window_size < 0 or args.batch_tile < 0:
        parser.error("dimensions, lengths, chunks, stride and repeats must be positive; warmup nonnegative")
    if (not math.isfinite(args.l2_fraction) or not 0 < args.l2_fraction <= 1 or
            min(args.l2_window_bytes, args.l2_offset_bytes) < 0 or args.l2_offset_bytes % 4):
        parser.error("invalid L2 fraction/window/offset; offset must be 4-byte aligned")
    if args.allow_tf32 and (args.dtype=="bfloat16" or args.matmul_precision not in ("auto","tf32")):
        parser.error("allow-tf32 conflicts with storage dtype or matmul-precision")
    if args.dtype=="float64" and (args.matmul_precision not in ("auto","fp32") or args.wy_precision != "fp32" or args.wy_tensor_backward or args.wy_tensor_boundary):
        parser.error("FP64 storage always uses FP64 arithmetic")
    if args.matmul_precision in ("tf32","bf16") and args.gemm!="cublas":
        parser.error("reduced matmul precision requires cuBLAS")
    result = {"status": "starting", "gpu_executed": False,
              "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "run_id": args.run_id, "steady_samples": 0,
              "ranges": {"steady": range_name, "optional_setup": "gdn_setup"},
              "benchmark_selection": frozen,

              "contract": {
                  "input": "hidden states, shared flat parameters and per-loop matrix/convolution cache",
                  "prewarm": "once per unchanged parameter allocation/version; setup excluded from steady range",
                  "policy": "independent of GEMM, recurrence, staging and overlap; residency not guaranteed",
                  "backward": "fresh forward graph + synchronization outside each backward-only steady range",
                  "decode": "same prefilled prefix per repeat; token steps update the returned per-loop cache",
                  "precision": "BF16/FP32/FP64 storage; BF16 retains FP32 state/cache/solve and accumulated dW; matmul_precision controls projections, wy_precision and wy_core_precision independently select SIMT/compensated/direct matrix products",
                  "timing": "instrumentation may perturb timings; use unprofiled benchmark.py for speed conclusions",
                  "memory": "HBM tape plus chunk recompute; no zero-HBM claim"}}
    try:
        required = ("torch", "fla") if is_fla else ("torch", "shared_gdn_cuda._C")
        missing = [name for name in required if importlib.util.find_spec(name) is None]
        if missing:
            result.update(status="unavailable", missing_dependencies=missing,
                          reason="Required local packages/extension missing. Nothing installed or built.")
            report_result(args, result)
            return 2
        try:
            import torch
        except (ImportError, OSError) as exc:
            result.update(status="unavailable", reason="Local PyTorch cannot load: " + str(exc))
            report_result(args, result)
            return 2
        if not torch.cuda.is_available():
            result.update(status="unavailable", reason="CUDA is unavailable. No GPU profile ran; nothing installed.")
            report_result(args, result)
            return 2
        from shared_gdn.core import Config
        from .module import WeightCacheSession, cache_shape, load_extension, make_flat_parameters, native_forward
        try:
            if not is_fla: load_extension()
        except RuntimeError as exc:
            result.update(status="unavailable", reason=str(exc))
            report_result(args, result)
            return 2
        torch.cuda.set_device(args.device)
        torch_tf32 = args.allow_tf32 or args.matmul_precision=="tf32"
        torch.backends.cuda.matmul.allow_tf32 = torch_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("high" if torch_tf32 else "highest")
        device, dtype = torch.device(args.device), getattr(torch, args.dtype)
        cfg = Config(args.dim, args.heads, args.key_dim, args.value_dim, args.loops, args.conv_size)
        training = args.phase in ("backward", "forward_backward")
        rng = torch.Generator(device=device).manual_seed(args.seed)
        params = make_flat_parameters(cfg, device=device, dtype=dtype, seed=args.seed).requires_grad_(training)
        # The benchmark uses one generator across its B,N grid. Advance it in
        # the same order so a selected later row receives the identical operands.
        grid = [(args.batch_size,args.length)] if frozen is None else [
            (b,n) for b in frozen["arguments"]["batch_sizes"] for n in frozen["arguments"]["lengths"]]
        for bb,nn in grid:
            xshape = (nn,cfg.dim) if bb == 1 else (bb,nn,cfg.dim)
            cshape = cache_shape(cfg) if bb == 1 else cache_shape(cfg,bb)
            x = torch.randn(xshape,device=device,dtype=dtype,generator=rng)*.3
            state_dtype = torch.float32 if dtype==torch.bfloat16 else dtype
            initial = torch.zeros(cshape,device=device,dtype=state_dtype)
            dy = torch.randn(xshape,device=device,dtype=dtype,generator=rng)*.1
            ds = torch.randn(cshape,device=device,dtype=state_dtype,generator=rng)*.05
            dshape = (args.decode_steps,cfg.dim) if bb == 1 else (bb,args.decode_steps,cfg.dim)
            decode_tokens = torch.randn(dshape,device=device,dtype=dtype,generator=rng)*.3
            if (bb,nn)==(args.batch_size,args.length): break
            del x,initial,dy,ds,decode_tokens
        x.requires_grad_(training); initial.requires_grad_(training)
        token_axis = 0 if args.batch_size == 1 else 1
        options = dict(recurrence=args.recurrence, wy_chunk_size=args.wy_chunk_size,
                       wy_precision=args.wy_precision, wy_core_precision=args.wy_core_precision, parallel_param_grads=args.parallel_param_grads,
                       parallel_shell=args.parallel_shell,
                       wy_tensor_backward=args.wy_tensor_backward, wy_tensor_boundary=args.wy_tensor_boundary,
                       wy_parallel_solve=args.wy_parallel_solve,
                       wy_value_tile=args.wy_value_tile, wy_tensor_warps=args.wy_tensor_warps,
                       param_grad_rows=args.param_grad_rows,
                       wy_min_tokens=args.wy_min_tokens, gemm=args.gemm, parallel_recurrence=not args.serial_recurrence,
                       allow_tf32=args.allow_tf32, matmul_precision=args.matmul_precision, cache_weights=args.cache_weights,
                       prewarm_weights=args.prewarm_weights, stage_weights=args.stage_weights,
                       overlap=args.overlap, l2_fraction=args.l2_fraction,
                       l2_window_bytes=args.l2_window_bytes, l2_offset_bytes=args.l2_offset_bytes)
        if is_fla:
            from .fla_reference import fla_loop, fla_metadata
            options = None
            result["contract"]["implementation"] = "ordinary official FLA core + identical benchmark shell/autograd; no native checkpoint pipeline"
            result["contract"]["precision"] = "same installed FLA BF16/FP32 policy as benchmark; no native WY precision controls"
            result["contract"]["memory"] = "ordinary FLA/PyTorch autograd and internal FLA recomputation"
        elif frozen:
            # Options are taken verbatim from the measured row, never retuned.
            options = dict(frozen["row"]["native_options"])
        result.update(configuration=asdict(cfg), native_options=options,
                      environment={"torch": torch.__version__, "torch_cuda": torch.version.cuda,
                                   "gpu": torch.cuda.get_device_name(device),
                                   "capability": list(torch.cuda.get_device_capability(device))})
        if is_fla:
            result["environment"]["fla"] = fla_metadata(dtype=args.dtype)
        if frozen:
            from .native_traffic import verify_runtime
            verify_runtime(frozen,result["environment"],None if is_fla else load_extension())
        torch.cuda.synchronize(device)
        session = None
        prompt_cache = None
        try:
            def run(input_, state, decode=False):
                return execute_forward(native_forward,fla_loop if is_fla else None,args,input_,params,cfg,state,session,options,decode=decode)

            def prepare():
                if args.phase == "backward":
                    y, state = run(x, initial)
                    return lambda: torch.autograd.grad((y, state), (x, params, initial), (dy, ds))
                if args.phase == "forward_backward":
                    def train():
                        y, state = run(x, initial)
                        return torch.autograd.grad((y, state), (x, params, initial), (dy, ds))
                    return train
                def inference():
                    with torch.no_grad():
                        if args.phase == "prefill":
                            return run(x, initial)
                        state = prompt_cache
                        for token in decode_tokens.split(1,dim=token_axis):
                            y, state = run(token, state, True)
                        return y, state
                return inference

            with nvtx_range(torch, "gdn_setup", args.profile_setup):
                session = None if is_fla else WeightCacheSession(params, **options)
                if args.phase == "decode":
                    with torch.no_grad():
                        prompt_output, prompt_cache = run(x, initial)
                        del prompt_output
                call = prepare()
                outputs = call()
                torch.cuda.synchronize(device)
                del outputs, call
            result["gpu_executed"] = True
            for _ in range(args.warmup):
                call = prepare()
                outputs = call()
                torch.cuda.synchronize(device)
                del outputs, call
            result["stats_before_steady"] = session.stats() if session is not None else None
            event_ms, wall_ms = [], []
            for _ in range(args.repeats):
                outputs = None  # release the previous repeat before constructing its replacement
                call = prepare()
                torch.cuda.synchronize(device)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                began = time.perf_counter()
                with nvtx_range(torch, range_name):
                    start.record()
                    outputs = call()
                    end.record()
                    # Keep the host NVTX interval open until all phase work and
                    # joined transfer streams finish. This makes timeline clipping
                    # exact; these instrumented times are never benchmark latency.
                    torch.cuda.synchronize(device)
                torch.cuda.synchronize(device)
                wall_ms.append((time.perf_counter()-began)*1e3)
                event_ms.append(start.elapsed_time(end))
                del call
            result["stats_after_steady"] = session.stats() if session is not None else None
            launches = (result["stats_after_steady"]["prewarm_launches"]-result["stats_before_steady"]["prewarm_launches"]) if session is not None else 0
            result["prewarm_launches_during_steady_and_backward_preparation"] = launches
            if launches:
                raise RuntimeError("Unchanged weights unexpectedly re-warmed during steady execution")
            result["outputs_finite"] = all(torch.isfinite(t).all().item() for t in outputs)
            if not result["outputs_finite"]:
                raise RuntimeError("Nonfinite outputs/gradients; run official FLA accuracy tests before profiling")
            result.update(status="completed", steady_samples=args.repeats, samples_event_ms=event_ms, samples_host_ms=wall_ms,
                          median_event_ms=statistics.median(event_ms), median_host_ms=statistics.median(wall_ms))
        finally:
            if session is not None:
                session.close()
        report_result(args, result)
        return 0
    except Exception as exc:
        result.update(status="failed", error=str(exc), traceback=traceback.format_exc())
        report_result(args, result)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
