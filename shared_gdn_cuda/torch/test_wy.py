"""GPU-only full-module WY/recurrent/FP64/official-FLA accuracy regression.

The FP64 oracle is this project's original recurrent native module, with the
same FP32 input/weight/cache values converted to FP64. It is NOT FLA FP64.
Official FLA is independently executed in FP32 with the identical model shell.
Missing dependencies/extension/GPU => exit 2; failed checks => exit 1.
Nothing is installed and no CPU fallback is used.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/wy_accuracy.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2143)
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
    parser.add_argument("--long-length", type=int, default=32768, help="0 explicitly disables long prefill")
    parser.add_argument("--backward-length", type=int, default=2049, help="0 explicitly disables long full VJP")
    parser.add_argument("--forward-floor", type=float, default=2e-6)
    parser.add_argument("--gradient-floor", type=float, default=2e-5)
    parser.add_argument("--forward-multiplier", type=float, default=4.)
    parser.add_argument("--gradient-multiplier", type=float, default=8.)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args(argv)
    if min(args.long_length, args.backward_length) < 0:
        parser.error("long lengths must be nonnegative")
    import math
    values = (args.forward_floor, args.gradient_floor, args.forward_multiplier, args.gradient_multiplier)
    if any(not math.isfinite(v) or v <= 0 for v in values):
        parser.error("error floors/multipliers must be finite and positive")
    report = {"status": "starting", "gpu_attempted": False, "gpu_executed": False, "cases": [],
              "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "oracle": "native recurrent FP64, identical FP32 values converted to FP64; not official FLA FP64",
              "official_baseline": "installed official FLA GDN FP32 operators + identical full attention shell",
              "precision": "strict FP32 projections; selected WY matrix precision recorded per case; state/solve/dW FP32; strict WY serial-reduction control and recurrent FP64 oracle; FLA owns internal precision",
              "fp64_budget": "max(floor * max(1,max_abs(reference)), multiplier * recurrent_fp32_max_abs_error), independently per tensor",
              "budget_status": "engineering regression threshold, not a theoretical error guarantee; CLI values always recorded",
              "fla_tolerances": {"forward": {"atol": 5e-4, "rtol": 3e-3},
                                 "gradient": {"atol": 2e-3, "rtol": 5e-3}},
              "fla_decode_vjp": "fused decode runs without autograd for output/cache; training cases use a separate full-sequence official chunk graph for dx/dweight/dinitial with identical inputs, initial cache and cotangents; native chained decode VJP remains checked",
              "packages_installed": []}

    def save():
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")

    try:
        missing = [name for name in ("torch", "fla") if importlib.util.find_spec(name) is None]
        if missing:
            raise ImportError("Missing installed dependencies: "+", ".join(missing)+". Nothing installed.")
        import torch
        from shared_gdn.core import Config
        from .module import WeightCacheSession, cache_shape, load_extension, make_flat_parameters, native_forward
        from .fla_reference import fla_loop, fla_metadata, unpack_parameters
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU unavailable; no CPU fallback")
        device = torch.device(args.device)
        if device.type != "cuda":
            raise ValueError("--device must select a CUDA device")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        load_extension()
        report["environment"] = {"torch": torch.__version__, "cuda": torch.version.cuda,
                                  "gpu": torch.cuda.get_device_name(),
                                  "capability": list(torch.cuda.get_device_capability()), "fla": fla_metadata()}
    except Exception as exc:
        report.update(status="unavailable", reason=str(exc)); save()
        print("UNAVAILABLE: "+str(exc), file=sys.stderr)
        return 2

    gen = torch.Generator(device=device).manual_seed(args.seed)
    cfg = Config(dim=32, heads=2, key_dim=16, value_dim=32, loops=2, conv_size=4)
    serial = 0

    def inputs(cc, n, gate_case=None, batch=1):
        nonlocal serial
        serial += 1
        pp = make_flat_parameters(cc, device=device, dtype=torch.float32, seed=args.seed+serial)
        if gate_case:
            with torch.no_grad():
                weights = unpack_parameters(pp, cc)
                if gate_case in ("weak_forget", "beta_near_one"):
                    weights["A_log"].fill_(-10)
                if gate_case == "strong_forget":
                    weights["A_log"].fill_(8)  # exercise strong/possibly underflowing FP32 decay
                if gate_case == "beta_near_zero":
                    weights["beta_bias"].fill_(-14)
                if gate_case == "beta_near_one":
                    weights["beta_bias"].fill_(14)
        xshape = (n, cc.dim) if batch == 1 else (batch, n, cc.dim)
        sshape = cache_shape(cc) if batch == 1 else cache_shape(cc, batch)
        xx = torch.randn(xshape, device=device, generator=gen)*.3
        ss = torch.randn(sshape, device=device, generator=gen)*.025
        dy = torch.randn(xx.shape, device=device, generator=gen)*.02
        ds = torch.randn(ss.shape, device=device, generator=gen)*.01
        return xx, pp, ss, dy, ds

    def collect(kind, cc, data, *, window, micro, stride, train, policy="wy", overlap=False,
                split=None, decode_prefix=None):
        x, p, initial, dy, ds = data
        dtype = torch.float64 if kind == "oracle" else torch.float32
        xx, pp, ss = (value.to(dtype).detach().clone().requires_grad_(train) for value in (x, p, initial))
        native = kind != "fla"
        options = dict(gemm="cublas", allow_tf32=False, parallel_recurrence=True,
                       recurrence=policy if kind in ("wy", "strict_wy") else "recurrent",
                       wy_precision=args.wy_precision if kind == "wy" else "fp32",
                       wy_core_precision=args.wy_core_precision if kind == "wy" else "bf16x6",
                       parallel_param_grads=args.parallel_param_grads if kind == "wy" else False,
                       parallel_shell=args.parallel_shell if kind == "wy" else False,
                       wy_tensor_backward=args.wy_tensor_backward if kind == "wy" else False,
                       wy_tensor_boundary=args.wy_tensor_boundary if kind == "wy" else False,
                       wy_parallel_solve=args.wy_parallel_solve if kind == "wy" else False,
                       wy_value_tile=args.wy_value_tile if kind == "wy" else 0,
                       wy_tensor_warps=args.wy_tensor_warps if kind == "wy" else 1,
                       param_grad_rows=args.param_grad_rows if kind == "wy" else 256,
                       wy_chunk_size=micro, wy_min_tokens=256, overlap=overlap,
                       cache_weights=False, prewarm_weights=False)
        stats = None
        with (WeightCacheSession(pp, **options) if native else nullcontext(None)) as scope:
            def call(tokens, state, decode=False):
                if kind == "oracle" and tokens.ndim == 3:
                    ys, states = [], []
                    for sample in range(tokens.shape[0]):
                        y, final = native_forward(tokens[sample].contiguous(), pp, cc,
                            initial=state[:, sample].contiguous(), chunk_size=64,
                            window_size=1 if decode else window, state_stride=stride,
                            session=scope, **options)
                        ys.append(y); states.append(final)
                    return torch.stack(ys), torch.stack(states, dim=1)
                if native:
                    return native_forward(tokens, pp, cc, initial=state, chunk_size=64,
                                          window_size=1 if decode else window, state_stride=stride,
                                          session=scope, **options)
                # Official fused_recurrent is inference-only. Keep its real
                # decode outputs, but never construct an unsupported VJP graph.
                with torch.set_grad_enabled(train and decode_prefix is None):
                    return fla_loop(tokens, pp, cc, initial=state, mode="decode" if decode else "chunk")
            token_axis = 0 if xx.ndim == 2 else 1
            def interval(start, end=None):
                return (xx[start:end] if token_axis == 0 else xx[:, start:end]).contiguous()
            with torch.set_grad_enabled(train):
                if decode_prefix is not None:
                    rows = []
                    y, state = call(interval(0, decode_prefix), ss)
                    rows.append(y)
                    before = scope.stats() if native else None
                    for token in interval(decode_prefix).split(1, dim=token_axis):
                        y, state = call(token.contiguous(), state, True)
                        rows.append(y)
                    y = torch.cat(rows, dim=token_axis)
                    if native:
                        after = scope.stats()
                        assert after["wy_forward_calls"] == before["wy_forward_calls"], after
                        assert after["wy_backward_calls"] == before["wy_backward_calls"], after
                elif split is not None and native and kind != "oracle":
                    y0, carry = call(interval(0, split), ss)
                    y1, state = call(interval(split), carry)
                    y = torch.cat((y0, y1), dim=token_axis)
                else:
                    y, state = call(xx, ss)
                values = {"output": y.detach(), "cache": state.detach()}
                if train:
                    grad_y, grad_state = y, state
                    if not native and decode_prefix is not None:
                        # Same causal module, initial state and loss; this
                        # separate full-sequence chunk graph supports backward.
                        grad_y, grad_state = fla_loop(xx, pp, cc, initial=ss, mode="chunk")
                    grads = torch.autograd.grad((grad_y, grad_state), (xx, pp, ss), (dy.to(dtype), ds.to(dtype)))
                    values.update(zip(("dx", "dweight", "dinitial"), (g.detach() for g in grads)))
            if native:
                stats = scope.stats()
                if kind not in ("wy", "strict_wy"):
                    assert stats["wy_forward_calls"] == 0 and stats["wy_backward_calls"] == 0, stats
            torch.cuda.synchronize()
        return values, stats

    def errors(actual, expected):
        a, b = actual.detach().double(), expected.detach().double()
        if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise AssertionError("shape mismatch or nonfinite values")
        err = (a-b).abs()
        return {"max_abs": err.max().item() if err.numel() else 0.,
                "relative_l2": (torch.linalg.vector_norm(err)/(torch.linalg.vector_norm(b)+1e-30)).item(),
                "reference_max_abs": b.abs().max().item() if b.numel() else 0.}

    def case(name, n, *, cc=cfg, window=512, micro=32, stride=1, train=True,
             policy="wy", overlap=False, gate_case=None, split=None, decode_prefix=None, batch=1):
        started = time.perf_counter()
        row = {"name": name, "length": n, "configuration": asdict(cc), "window_size": window,
               "wy_chunk_size": micro, "state_stride": stride, "training": train,
               "recurrence": policy, "overlap": overlap, "gate_case": gate_case,
               "batch_size": batch, "wy_tensor_backward": args.wy_tensor_backward,
               "wy_tensor_boundary": args.wy_tensor_boundary, "wy_parallel_solve": args.wy_parallel_solve,
               "parallel_shell": args.parallel_shell, "wy_precision": args.wy_precision, "wy_core_precision": args.wy_core_precision, "parallel_param_grads": args.parallel_param_grads,
               "wy_value_tile": args.wy_value_tile, "wy_tensor_warps": args.wy_tensor_warps,
               "param_grad_rows": args.param_grad_rows,
               "split": split, "decode_prefix": decode_prefix,
               "fla_gradient_path": ("chunk_full_sequence" if decode_prefix is not None else "chunk") if train else None}
        try:
            # Set before GPU allocation/launch so partial failures remain visible.
            report["gpu_attempted"] = True
            data = inputs(cc, n, gate_case, batch)
            actual = {}
            for kind in ("oracle", "recurrent", "strict_wy", "wy", "fla"):
                actual[kind], stats = collect(kind, cc, data, window=window, micro=micro, stride=stride,
                                              train=train, policy=policy, overlap=overlap,
                                              split=split, decode_prefix=decode_prefix)
                if stats is not None:
                    row[kind+"_stats"] = stats
            report["gpu_executed"] = True
            if n <= 1:
                assert row["wy_stats"]["wy_forward_calls"] == 0, row["wy_stats"]
            elif policy == "wy" or (policy == "auto" and min(n, window) >= 256):
                assert row["wy_stats"]["wy_forward_calls"] > 0, row["wy_stats"]
                if train:
                    assert row["wy_stats"]["wy_backward_calls"] > 0, row["wy_stats"]
            if name == "auto_wy_window_recurrent_tail":
                assert row["wy_stats"]["parallel_forward_launches"] > 0, row["wy_stats"]
            tensor_calls = row["wy_stats"]["wy_tensor_forward_calls"]
            if args.wy_precision != "fp32" and row["wy_stats"]["wy_forward_calls"]:
                assert tensor_calls > 0, row["wy_stats"]
                if train:
                    assert row["wy_stats"]["wy_tensor_backward_calls"] > 0, row["wy_stats"]
            else:
                assert tensor_calls == 0 and row["wy_stats"]["wy_tensor_backward_calls"] == 0, row["wy_stats"]
            for counter in ("wy_tensor_gradient_calls", "wy_tensor_boundary_forward_calls", "wy_tensor_boundary_backward_calls", "wy_parallel_solve_calls"):
                assert row["strict_wy_stats"][counter] == 0, row["strict_wy_stats"]
            for flag, counter, base in (
                (args.wy_tensor_backward, "wy_tensor_gradient_calls", "wy_backward_calls"),
                (args.wy_tensor_boundary, "wy_tensor_boundary_forward_calls", "wy_forward_calls"),
                (args.wy_tensor_boundary, "wy_tensor_boundary_backward_calls", "wy_backward_calls"),
                (args.wy_parallel_solve and not args.wy_tensor_boundary, "wy_parallel_solve_calls", "wy_backward_calls")):
                assert (row["wy_stats"][counter] > 0) == (flag and row["wy_stats"][base] > 0), row["wy_stats"]
            assert row["strict_wy_stats"]["wy_tensor_forward_calls"] == 0, row["strict_wy_stats"]
            assert row["strict_wy_stats"]["param_reduction_calls"] == 0, row["strict_wy_stats"]
            if train and args.parallel_param_grads and min(n, window) > 1 and batch*min(n, window) >= 512 and split is None:
                assert row["wy_stats"]["param_reduction_calls"] > 0, row["wy_stats"]
            if not args.parallel_param_grads:
                assert row["wy_stats"]["param_reduction_calls"] == 0, row["wy_stats"]
            assert row["strict_wy_stats"]["parallel_shell_forward_launches"] == 0
            assert row["strict_wy_stats"]["parallel_shell_backward_launches"] == 0
            if not args.parallel_shell or n <= 1:
                assert row["wy_stats"]["parallel_shell_forward_launches"] == 0
                assert row["wy_stats"]["parallel_shell_backward_launches"] == 0
            elif split is None and decode_prefix is None and min(n, window) > 1:
                assert row["wy_stats"]["parallel_shell_forward_launches"] > 0
                if train:
                    assert row["wy_stats"]["parallel_shell_backward_launches"] > 0
            metrics = {}
            passed = True
            for key, oracle in actual["oracle"].items():
                gradient = key in ("dx", "dweight", "dinitial")
                comparisons = {kind: errors(actual[kind][key], oracle) for kind in ("recurrent", "strict_wy", "wy", "fla")}
                floor = args.gradient_floor if gradient else args.forward_floor
                multiplier = args.gradient_multiplier if gradient else args.forward_multiplier
                scale = max(1., comparisons["wy"]["reference_max_abs"])
                budget = max(floor*scale, multiplier*comparisons["recurrent"]["max_abs"])
                budget_ok = comparisons["wy"]["max_abs"] <= budget
                strict_delta = errors(actual["wy"][key], actual["strict_wy"][key])
                strict_ok = strict_delta["max_abs"] <= budget
                atol, rtol = (2e-3, 5e-3) if gradient else (5e-4, 3e-3)
                a, b = actual["wy"][key].double(), actual["fla"][key].double()
                violations = int(((a-b).abs() > atol+rtol*b.abs()).sum().item())
                metrics[key] = {"vs_fp64": comparisons, "wy_error_budget": budget,
                                "wy_budget_passed": budget_ok,
                                "vs_strict_wy_serial_reduction": {**strict_delta, "max_abs_budget": budget, "passed": strict_ok},
                                "vs_official_fla": {**errors(a, b), "atol": atol, "rtol": rtol,
                                                    "elements_outside_tolerance": violations,
                                                    "passed": violations == 0}}
                passed = passed and budget_ok and strict_ok and violations == 0
            row.update(passed=passed, metrics=metrics)
        except Exception as exc:
            row.update(passed=False, error=str(exc), traceback=traceback.format_exc())
        row["seconds"] = time.perf_counter()-started
        report["cases"].append(row); save()
        print(("PASS " if row["passed"] else "FAIL ")+name, flush=True)
        if args.fail_fast and not row["passed"]:
            raise RuntimeError("--fail-fast: "+name)

    try:
        for micro in (16, 32, 64):
            for window in (128, 512, 2048):
                case("wy_micro_%d_window_%d" % (micro, window), window+17,
                     window=window, micro=micro, stride=2, overlap=window == 512)
        odd_cfg = Config(dim=33, heads=2, key_dim=17, value_dim=25, loops=2, conv_size=3)
        for batch, micro in ((1, 16), (3, 32), (8, 64)):
            case("odd_features_batch_%d_micro_%d" % (batch, micro), 1025 if batch == 1 else 257,
                 cc=odd_cfg, batch=batch, window=512 if batch == 1 else 256, micro=micro)
        case("batched_cross_call_cache_vjp", 1031, cc=odd_cfg, batch=3, window=256,
             micro=16, stride=2, split=517, overlap=True)
        case("batched_prefill_decode_vjp", 265, cc=odd_cfg, batch=8, window=256,
             micro=32, decode_prefix=257)
        for n in (0, 1):
            case("empty_identity_vjp" if not n else "singleton_forced_wy_dispatches_recurrent", n)
        case("auto_wy_window_recurrent_tail", 545, window=512, policy="auto", overlap=True)
        for gates in ("weak_forget", "strong_forget", "beta_near_zero", "beta_near_one"):
            case(gates, 257, gate_case=gates)
        case("cross_call_cache_vjp", 97, window=64, micro=16, stride=2, split=43, overlap=True)
        case("prefill_then_decode_no_wy_during_decode", 79, window=128, micro=16,
             train=False, decode_prefix=71)
        long_cfg = Config(dim=32, heads=1, key_dim=16, value_dim=32, loops=2, conv_size=4)
        if args.long_length:
            case("long_prefill", args.long_length, cc=long_cfg, window=2048, train=False)
        else:
            report.setdefault("explicitly_disabled", []).append("long_prefill (--long-length 0)")
        if args.backward_length:
            case("long_full_vjp_sparse_windows", args.backward_length, cc=long_cfg,
                 window=512, stride=3, overlap=True)
        else:
            report.setdefault("explicitly_disabled", []).append("long_full_vjp (--backward-length 0)")
    except Exception as exc:
        report["suite_error"] = str(exc)
    report["cases_run"] = len(report["cases"])
    report["cases_failed"] = sum(not c["passed"] for c in report["cases"])
    report["status"] = "passed" if report["cases_run"] and not report["cases_failed"] and "suite_error" not in report else "failed"
    save()
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
