#!/usr/bin/env python3
"""Compare native CUDA GDN against official FLA, with identical weights/inputs.

No dependencies are installed. Missing PyTorch/CUDA/FLA or an unbuilt native
extension produces an explicit unavailable report and exit code 2. A numerical
or execution failure produces exit code 1. This is not a CPU fallback test.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path,
                        default=Path(__file__).resolve().parents[1]/"results/accuracy_fla.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--long-length", type=int, default=32768,
                        help="0 explicitly disables the long-context case")
    parser.add_argument("--backward-length", type=int, default=1025,
                        help="0 explicitly disables the long-context VJP case")
    parser.add_argument("--atol", type=float, default=5e-4)
    parser.add_argument("--rtol", type=float, default=3e-3)
    parser.add_argument("--grad-atol", type=float, default=2e-3)
    parser.add_argument("--grad-rtol", type=float, default=5e-3)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args(argv)
    if min(args.long_length, args.backward_length) < 0:
        parser.error("long/backward lengths must be nonnegative")
    if min(args.atol, args.rtol, args.grad_atol, args.grad_rtol) < 0:
        parser.error("tolerances must be nonnegative")
    if args.atol == 0 or args.grad_atol == 0:
        parser.error("absolute tolerances must be positive for scaled-error reporting")
    return args


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


def metric(torch, actual, expected, atol, rtol):
    if actual.shape != expected.shape:
        return {"passed": False, "error": "shape mismatch", "actual_shape": list(actual.shape),
                "reference_shape": list(expected.shape)}
    if not actual.is_cuda or not expected.is_cuda:
        return {"passed": False, "error": "GPU comparison received a CPU tensor"}
    a, b = actual.detach().double(), expected.detach().double()
    if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
        return {"passed": False, "error": "nonfinite output or reference"}
    if not a.numel():
        return {"passed": True, "max_abs": 0.0, "max_relative": 0.0,
                "relative_l2": 0.0, "rms_error": 0.0, "max_scaled_error": 0.0,
                "elements_outside_tolerance": 0, "elements": 0}
    delta = (a-b).abs()
    allowed = atol+rtol*b.abs()
    violations = int((delta>allowed).sum().item())
    return {
        "passed": violations == 0,
        "max_abs": float(delta.max().item()),
        "max_relative": float((delta/b.abs().clamp_min(1e-12)).max().item()),
        "relative_l2": float((torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(b).clamp_min(1e-12)).item()),
        "rms_error": float(delta.square().mean().sqrt().item()),
        "max_scaled_error": float((delta/allowed).max().item()),
        "elements_outside_tolerance": violations,
        "elements": a.numel(),
    }


class Suite:
    def __init__(self, args, torch, native, fla, report):
        self.args, self.torch, self.native, self.fla, self.report = args, torch, native, fla, report

    def run(self, name, function, **details):
        entry = {"name": name, **details}
        started = time.perf_counter()
        try:
            self.report["gpu_execution_attempted"] = True
            metrics = function()
            self.report["gpu_executed"] = True
            entry["metrics"] = metrics
            entry["passed"] = all(value["passed"] for value in metrics.values())
        except Exception as error:
            entry.update(passed=False, error_type=type(error).__name__, error=str(error),
                         traceback=traceback.format_exc())
        entry["seconds"] = time.perf_counter()-started
        self.report["cases"].append(entry)
        print(("PASS " if entry["passed"] else "FAIL ")+name, flush=True)
        write_report(self.args.report, self.report)
        if self.args.fail_fast and not entry["passed"]:
            raise RuntimeError("--fail-fast: "+name)

    def compare(self, actual, expected, gradient=False):
        atol = self.args.grad_atol if gradient else self.args.atol
        rtol = self.args.grad_rtol if gradient else self.args.rtol
        return metric(self.torch, actual, expected, atol, rtol)

    def forward(self, x, p, initial, cfg, options, mode="chunk"):
        torch = self.torch
        with torch.no_grad():
            expected_y, expected_s = self.fla(x.clone(), p.clone(), cfg, initial=initial.clone(), mode=mode)
            y, state = self.native(x.clone(), p.clone(), cfg, initial=initial.clone(), **options)
        return {"outputs": self.compare(y, expected_y), "cache": self.compare(state, expected_s)}

    def gradients(self, x, p, initial, cfg, options, dy, ds, split=None):
        torch = self.torch
        def execute(native):
            xx, pp, ss = (value.detach().clone().requires_grad_(True) for value in (x, p, initial))
            if native:
                if split is None:
                    y, state = self.native(xx, pp, cfg, initial=ss, **options)
                else:
                    first, carry = self.native(xx[:split].contiguous(), pp, cfg, initial=ss, **options)
                    second, state = self.native(xx[split:].contiguous(), pp, cfg, initial=carry, **options)
                    y = torch.cat((first, second), dim=0)
            else:
                y, state = self.fla(xx, pp, cfg, initial=ss, mode="chunk")
            # Strict: no allow_unused fallback and no detach on cache. An FLA
            # release without terminal/initial-state VJPs must fail this case.
            if ds is None:
                gradients = torch.autograd.grad(y, (xx, pp, ss), dy, allow_unused=False)
            elif dy is None:
                gradients = torch.autograd.grad(state, (xx, pp, ss), ds, allow_unused=False)
            else:
                gradients = torch.autograd.grad((y, state), (xx, pp, ss), (dy, ds), allow_unused=False)
            return y.detach(), state.detach(), tuple(g.detach() for g in gradients)
        expected_y, expected_s, expected_g = execute(False)
        y, state, grads = execute(True)
        result = {"outputs": self.compare(y, expected_y), "cache": self.compare(state, expected_s)}
        result.update({name: self.compare(actual, expected, gradient=True)
                       for name, actual, expected in zip(("dx", "shared_dparams", "dinitial"), grads, expected_g)})
        return result

    def continuation(self, x, p, initial, cfg, prefix):
        torch = self.torch
        with torch.no_grad():
            expected_y, expected_s = self.fla(x.clone(), p.clone(), cfg, initial=initial.clone(), mode="chunk")
            reference_prefix, reference_cache = self.fla(x[:prefix].clone(), p.clone(), cfg,
                                                        initial=initial.clone(), mode="chunk")
            native_prefix, native_cache = self.native(x[:prefix].clone(), p.clone(), cfg,
                                                       initial=initial.clone(), chunk_size=7,
                                                       state_stride=2, overlap=True, cache_weights=True)
            native_rows, fla_rows = [native_prefix], [reference_prefix]
            for position in range(prefix, len(x)):
                token = x[position:position+1].clone()
                row, native_cache = self.native(token, p, cfg, initial=native_cache, chunk_size=1,
                                                 overlap=True, cache_weights=True)
                ref_row, reference_cache = self.fla(token.clone(), p, cfg, initial=reference_cache, mode="decode")
                native_rows.append(row)
                fla_rows.append(ref_row)
            y, fla_y = torch.cat(native_rows), torch.cat(fla_rows)
        return {"native_vs_fla_full_outputs": self.compare(y, expected_y),
                "native_vs_fla_full_cache": self.compare(native_cache, expected_s),
                "native_vs_fla_decode_outputs": self.compare(y, fla_y),
                "native_vs_fla_decode_cache": self.compare(native_cache, reference_cache),
                "fla_decode_vs_fla_full_outputs": self.compare(fla_y, expected_y),
                "fla_decode_vs_fla_full_cache": self.compare(reference_cache, expected_s)}


def main(argv=None):
    args = parse_args(argv)
    started = time.perf_counter()
    report = {
        "status": "running", "passed": False, "gpu_execution_attempted": False, "gpu_executed": False,
        "baseline": "official fla-org/flash-linear-attention operators with identical NVlabs attention shell",
        "same_explicit_parameters_inputs_and_initial_states": True,
        "native_dtype": "float32", "baseline_dtype": "float32", "seed": args.seed,
        "tolerances": {"forward": {"atol": args.atol, "rtol": args.rtol},
                       "gradients": {"atol": args.grad_atol, "rtol": args.grad_rtol}},
        "relative_error_denominator_floor": 1e-12,
        "long_length": args.long_length, "backward_length": args.backward_length,
        "not_implemented": ["native BF16 path", "official FLA fused recurrent backward"],
        "cases": [],
    }
    try:
        missing = [name for name in ("torch", "fla") if importlib.util.find_spec(name) is None]
        if missing:
            raise ImportError("Missing installed dependencies: "+", ".join(missing)+". Nothing was installed.")
        import torch
        from shared_gdn_cuda.torch.module import Config, native_forward, make_flat_parameters, cache_shape, load_extension
        from shared_gdn_cuda.torch.fla_reference import fla_loop, fla_metadata
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch CUDA is unavailable; these tests require a real NVIDIA GPU.")
        device = torch.device(args.device)
        if device.type != "cuda":
            raise ValueError("--device must select a CUDA device; CPU fallback is not allowed")
        torch.cuda.set_device(device)
        load_extension()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")
        report["environment"] = {
            "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
            "device": str(device), "device_name": torch.cuda.get_device_name(device),
            "compute_capability": list(torch.cuda.get_device_capability(device)), "fla": fla_metadata(),
        }
        report["precision_policy"] = {
            "pytorch_tf32": False,
            "note": "Official FLA Triton kernels may choose their own TF32/internal dot precision; PyTorch flags do not override every Triton instruction. No bitwise equality is claimed.",
        }
    except Exception as error:
        report.update(status="unavailable", reason=str(error), error_type=type(error).__name__,
                      elapsed_seconds=time.perf_counter()-started)
        write_report(args.report, report)
        print("UNAVAILABLE: "+str(error), file=sys.stderr)
        return 2

    suite = Suite(args, torch, native_forward, fla_loop, report)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    def tensors(cfg, length, seed, nonzero=True):
        p = make_flat_parameters(cfg, device=device, dtype=torch.float32, seed=seed)
        x = torch.randn(length, cfg.dim, generator=generator, device=device, dtype=torch.float32)*0.4
        initial = torch.zeros(cache_shape(cfg), device=device, dtype=torch.float32)
        if nonzero:
            initial = torch.randn(cache_shape(cfg), generator=generator, device=device, dtype=torch.float32)*0.025
        return x, p, initial

    try:
        cfg = Config(dim=64, heads=2, key_dim=16, value_dim=32, loops=3, conv_size=4)
        x, p, initial = tensors(cfg, 79, args.seed)
        variants = [
            ("baseline", dict(chunk_size=64, state_stride=1)),
            ("chunk_7", dict(chunk_size=7, state_stride=3)),
            ("chunk_1", dict(chunk_size=1, state_stride=1)),
            ("cache", dict(chunk_size=32, state_stride=2, cache_weights=True)),
            ("overlap", dict(chunk_size=32, state_stride=2, overlap=True)),
            ("cache_overlap", dict(chunk_size=32, state_stride=3, cache_weights=True, overlap=True)),
        ]
        for label, options in variants:
            suite.run("prefill_"+label,
                      lambda options=options: suite.forward(x, p, initial, cfg, options),
                      configuration=asdict(cfg), length=len(x), native_options=options,
                      initial_state="nonzero complete recurrent and conv cache")
        for label, options in (("baseline", dict(chunk_size=17, state_stride=3)),
                               ("cache", dict(chunk_size=17, state_stride=3, cache_weights=True)),
                               ("overlap", dict(chunk_size=17, state_stride=3, overlap=True)),
                               ("cache_overlap", dict(chunk_size=17, state_stride=3, cache_weights=True, overlap=True))):
            dy = torch.randn(x.shape, generator=generator, device=device, dtype=torch.float32)*0.05
            ds = torch.randn(initial.shape, generator=generator, device=device, dtype=torch.float32)*0.01
            suite.run("backward_full_state_vjp_"+label,
                      lambda options=options, dy=dy, ds=ds: suite.gradients(x, p, initial, cfg, options, dy, ds),
                      configuration=asdict(cfg), length=len(x), native_options=options,
                      terminal_state_cotangent="nonzero", parameter_sharing="same leaf across all loops")
        dy = torch.randn(x.shape, generator=generator, device=device, dtype=torch.float32)*0.05
        ds = torch.randn(initial.shape, generator=generator, device=device, dtype=torch.float32)*0.01
        options = dict(chunk_size=17, state_stride=3, overlap=True, cache_weights=True)
        suite.run("backward_output_loss_only",
                  lambda: suite.gradients(x, p, initial, cfg, options, dy, None),
                  configuration=asdict(cfg), length=len(x), native_options=options,
                  terminal_state_cotangent="not supplied; standard output loss")
        suite.run("backward_cache_loss_only",
                  lambda: suite.gradients(x, p, initial, cfg, options, None, ds),
                  configuration=asdict(cfg), length=len(x), native_options=options,
                  output_cotangent="not supplied")
        suite.run("backward_across_two_native_calls",
                  lambda: suite.gradients(x, p, initial, cfg, options, dy, ds, split=31),
                  configuration=asdict(cfg), length=len(x), split=31, native_options=options)
        suite.run("prefill_then_12_decode_tokens", lambda: suite.continuation(x, p, initial, cfg, 67),
                  configuration=asdict(cfg), length=len(x), prefix=67,
                  decode_baseline="official fused_recurrent_gated_delta_rule, inference only")
        for conv in (1, 4):
            short_cfg = Config(dim=32, heads=1, key_dim=16, value_dim=32, loops=2, conv_size=conv)
            for length in (0, 1, 2):
                xx, pp, ss = tensors(short_cfg, length, args.seed+conv+length, nonzero=False)
                suite.run("short_zero_cache_conv_%d_n_%d" % (conv, length),
                          lambda xx=xx, pp=pp, ss=ss, cc=short_cfg: suite.forward(
                              xx, pp, ss, cc, dict(chunk_size=1), mode="decode"),
                          configuration=asdict(short_cfg), length=length)
        empty_cfg = Config(dim=16, heads=1, key_dim=16, value_dim=16, loops=2, conv_size=4)
        ex, ep, es = tensors(empty_cfg, 0, args.seed+300)
        edy = torch.zeros_like(ex)
        eds = torch.randn(es.shape, generator=generator, device=device)*0.01
        suite.run("empty_sequence_vjp_identity",
                  lambda: suite.gradients(ex, ep, es, empty_cfg, dict(chunk_size=7, state_stride=3), edy, eds),
                  configuration=asdict(empty_cfg), length=0)
        if args.backward_length:
            bc = Config(dim=32, heads=1, key_dim=16, value_dim=32, loops=2, conv_size=4)
            bx, bp, bs = tensors(bc, args.backward_length, args.seed+400)
            bdy = torch.randn(bx.shape, generator=generator, device=device)*0.02
            bds = torch.randn(bs.shape, generator=generator, device=device)*0.01
            for overlap in (False, True):
                opts = dict(chunk_size=127, state_stride=3, overlap=overlap, cache_weights=True, prewarm_weights=True)
                suite.run("long_context_full_vjp_overlap_"+str(overlap),
                          lambda opts=opts: suite.gradients(bx, bp, bs, bc, opts, bdy, bds),
                          configuration=asdict(bc), length=len(bx), native_options=opts)
        else:
            report.setdefault("explicitly_disabled", []).append("long_context_vjp (--backward-length 0)")
        if args.long_length:
            long_cfg = Config(dim=32, heads=1, key_dim=16, value_dim=32, loops=2, conv_size=4)
            xx, pp, ss = tensors(long_cfg, args.long_length, args.seed+200)
            options = dict(chunk_size=127, state_stride=4, overlap=True, cache_weights=True)
            suite.run("long_context_prefill", lambda: suite.forward(xx, pp, ss, long_cfg, options),
                      configuration=asdict(long_cfg), length=len(xx), native_options=options)
        else:
            report.setdefault("explicitly_disabled", []).append("long_context_prefill (--long-length 0)")
    except Exception as error:
        report["suite_error"] = {"error_type": type(error).__name__, "error": str(error),
                                 "traceback": traceback.format_exc()}

    failures = sum(not entry["passed"] for entry in report["cases"])
    report.update(status="passed" if not failures and "suite_error" not in report else "failed",
                  cases_run=len(report["cases"]), cases_failed=failures,
                  elapsed_seconds=time.perf_counter()-started)
    report["passed"] = report["status"] == "passed" and report["cases_run"] > 0
    write_report(args.report, report)
    print(json.dumps({key: report[key] for key in ("status", "cases_run", "cases_failed", "gpu_executed")}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
