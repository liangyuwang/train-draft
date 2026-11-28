"""GPU regression tests for full-module compute, cache, and session independence.

Uses installed official FLA for y/cache/dx/dW/dinitial. Never installs packages
or substitutes CPU results. Exit 2 means unavailable, 1 means a failed check.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import traceback


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/weight_cache_accuracy.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--allow-tf32", action="store_true")
    args = parser.parse_args(argv)
    report = {"status": "starting", "gpu_executed": False, "cases": [],
              "baseline": "installed official FLA GDN + identical attention shell",
              "allow_tf32": args.allow_tf32}

    def save():
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")

    try:
        missing = [m for m in ("torch", "fla") if importlib.util.find_spec(m) is None]
        if missing:
            raise ImportError("Missing installed dependencies: "+", ".join(missing)+"; nothing installed")
        import torch
        from shared_gdn.core import Config
        from .module import (WeightCacheSession, SharedGDN, native_forward, load_extension,
                             make_flat_parameters, cache_shape)
        from .fla_reference import fla_loop, fla_metadata
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU unavailable")
        torch.cuda.set_device(args.device)
        torch.set_float32_matmul_precision("high" if args.allow_tf32 else "highest")
        torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        load_extension()
        report["environment"] = {"torch": torch.__version__, "cuda": torch.version.cuda,
                                  "gpu": torch.cuda.get_device_name(), "fla": fla_metadata()}
    except Exception as exc:
        report.update(status="unavailable", reason=str(exc)); save()
        print("UNAVAILABLE: "+str(exc), file=sys.stderr)
        return 2

    def case(name, body):
        try:
            details = body()
            torch.cuda.synchronize()
            report["gpu_executed"] = True
            row = {"name": name, "passed": True, "details": details}
        except Exception as exc:
            row = {"name": name, "passed": False, "error": str(exc), "traceback": traceback.format_exc()}
        report["cases"].append(row); save()
        print(("PASS " if row["passed"] else "FAIL ")+name, flush=True)

    cfg = Config(dim=64, heads=2, key_dim=16, value_dim=32, loops=3, conv_size=4)
    gen = torch.Generator(device=args.device).manual_seed(294)
    p = make_flat_parameters(cfg, device=args.device, dtype=torch.float32, seed=294)
    x = torch.randn((43, cfg.dim), generator=gen, device=args.device)*.3
    s = torch.randn(cache_shape(cfg), generator=gen, device=args.device)*.02
    dy = torch.randn(x.shape, generator=gen, device=args.device)*.03
    ds = torch.randn(s.shape, generator=gen, device=args.device)*.01
    compute = dict(gemm="cublas", parallel_recurrence=True, allow_tf32=args.allow_tf32)

    def compare(a, b, gradient=False):
        atol, rtol = (2e-3, 5e-3) if gradient else (5e-4, 3e-3)
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
        return {"max_abs": (a.detach()-b.detach()).abs().max().item(), "atol": atol, "rtol": rtol}

    def result(native, options=None, split=False):
        xx, pp, ss = (t.clone().detach().requires_grad_() for t in (x, p, s))
        def call(session):
            if not native:
                return fla_loop(xx, pp, cfg, initial=ss, mode="chunk")
            opts = dict(chunk_size=17, state_stride=2, session=session, **options)
            if split:
                y0, carry = native_forward(xx[:19].contiguous(), pp, cfg, initial=ss, **opts)
                y1, final = native_forward(xx[19:].contiguous(), pp, cfg, initial=carry, **opts)
                return torch.cat((y0, y1)), final
            return native_forward(xx, pp, cfg, initial=ss, **opts)
        if native:
            with WeightCacheSession(pp, **options) as session:
                y, final = call(session)
                grads = torch.autograd.grad((y, final), (xx, pp, ss), (dy, ds))
                stats = session.stats()
                torch.testing.assert_close(pp.detach(), p, atol=0, rtol=0)
        else:
            y, final = call(None)
            grads = torch.autograd.grad((y, final), (xx, pp, ss), (dy, ds))
            stats = None
        return (y.detach(), final.detach(), *[g.detach() for g in grads]), stats

    reference = None
    def oracle():
        nonlocal reference
        reference, _ = result(False)
        return {"compared": "full hidden-state module and all five outputs/VJPs"}
    case("official_fla_reference", oracle)
    if reference is None:
        report["status"] = "failed"; save(); return 1

    def small_staging():
        cc = Config(dim=16, heads=1, key_dim=16, value_dim=16, loops=2, conv_size=1)
        px = make_flat_parameters(cc, device=args.device, dtype=torch.float32, seed=919)
        assert px.numel()*px.element_size() <= 8192
        xx = torch.randn((17, cc.dim), generator=gen, device=args.device)*.3
        si = torch.randn(cache_shape(cc), generator=gen, device=args.device)*.02
        cot = torch.randn(xx.shape, generator=gen, device=args.device)*.03
        ds0 = torch.randn(si.shape, generator=gen, device=args.device)*.01
        def collect(native):
            a, b, c = (t.clone().requires_grad_() for t in (xx, px, si))
            if native:
                opts = compute | dict(stage_weights=True, prewarm_weights=True)
                with WeightCacheSession(b, **opts) as scope:
                    y, sf = native_forward(a, b, cc, initial=c, session=scope, chunk_size=7, **opts)
                    grad = torch.autograd.grad((y, sf), (a, b, c), (cot, ds0))
            else:
                y, sf = fla_loop(a, b, cc, initial=c)
                grad = torch.autograd.grad((y, sf), (a, b, c), (cot, ds0))
            return (y, sf, *grad)
        native, expected = collect(True), collect(False)
        return {key: compare(a, b, i >= 2) for i, (key, a, b) in enumerate(
            zip(("y", "cache", "dx", "dweight", "dinitial"), native, expected))}
    case("small_weights_exercise_shared_staging", small_staging)

    counts = {}
    variants = {
        "cublas": {}, "l2_only": {"cache_weights": True},
        "prewarm_only": {"prewarm_weights": True},
        "l2_prewarm": {"cache_weights": True, "prewarm_weights": True},
        "overlap": {"cache_weights": True, "prewarm_weights": True, "overlap": True},
        "stage": {"stage_weights": True},
        "serial_recurrence": {"parallel_recurrence": False},
        "tiled": {"gemm": "tiled"}, "scalar": {"gemm": "scalar", "parallel_recurrence": False},
    }
    for name, change in variants.items():
        if args.allow_tf32 and change.get("gemm", "cublas") != "cublas":
            report.setdefault("explicitly_skipped", []).append(name+": strict-FP32 diagnostic; run without --allow-tf32")
            continue
        opts = compute | change
        def check(name=name, opts=opts):
            actual, stats = result(True, opts)
            metrics = {key: compare(a, b, i >= 2) for i, (key, a, b) in enumerate(
                zip(("y", "cache", "dx", "dweight", "dinitial"), actual, reference))}
            expected_warms = 1 if opts.get("prewarm_weights") else 0
            assert stats["prewarm_launches"] == expected_warms, stats
            if name in ("cublas", "l2_only", "prewarm_only", "l2_prewarm"):
                counts[name] = tuple(stats[k] for k in ("cublas_phase_calls", "parallel_forward_launches", "parallel_backward_launches"))
            return {"metrics": metrics, "session": stats, "options": opts}
        case("same_weights_"+name, check)

    def dispatch():
        assert len(counts) == 4 and len(set(counts.values())) == 1, counts
        assert counts["cublas"][0] > 0 and counts["cublas"][1] > 0 and counts["cublas"][2] > 0, counts
        return counts
    case("cache_flags_preserve_compute_dispatch", dispatch)

    def split_vjp():
        actual, stats = result(True, compute | dict(cache_weights=True, prewarm_weights=True, overlap=True), split=True)
        metrics = {key: compare(a, b, i >= 2) for i, (key, a, b) in enumerate(
            zip(("y", "cache", "dx", "dweight", "dinitial"), actual, reference))}
        assert stats["prewarm_launches"] == 1, stats
        return {"metrics": metrics, "session": stats}
    case("two_live_forward_tapes_and_cross_call_backward", split_vjp)

    def version_and_decode():
        pp = p.clone()
        original = pp.clone()
        opts = compute | dict(cache_weights=True, prewarm_weights=True, l2_window_bytes=128, l2_offset_bytes=64)
        with WeightCacheSession(pp, **opts) as session, torch.no_grad():
            yn, sn = native_forward(x, pp, cfg, initial=s, session=session, **opts)
            yf, sf = fla_loop(x, pp, cfg, initial=s)
            compare(yn, yf); compare(sn, sf)
            for token in x[:3].split(1):
                yn, sn = native_forward(token, pp, cfg, initial=sn, chunk_size=1, session=session, **opts)
                yf, sf = fla_loop(token, pp, cfg, initial=sf, mode="decode")
                compare(yn, yf); compare(sn, sf)
            before = session.stats()
            assert before["prewarm_launches"] == 1 and 0 < before["window_bytes"] <= 128, before
            assert before["offset_bytes"] == 64 and not before["full_coverage"], before
            torch.testing.assert_close(pp, original, atol=0, rtol=0)
            pp.add_(1e-5)  # optimizer-like update: same allocation, changed version
            yn, sn = native_forward(x, pp, cfg, initial=s, session=session, **opts)
            yf, sf = fla_loop(x, pp, cfg, initial=s)
            compare(yn, yf); compare(sn, sf)
            after = session.stats()
            assert after["prewarm_launches"] == 2, after
            assert after["prewarmed_bytes"] == 2*after["window_bytes"], after
        # Closing must release the policy lease so a subsequent owner can use it.
        with WeightCacheSession(pp, **opts) as again, torch.no_grad():
            native_forward(x, pp, cfg, session=again, **opts)
            reopened = again.stats()
            assert reopened["prewarm_launches"] == 1, reopened
            if before["policy_active"]:
                assert reopened["policy_active"], reopened
        return {"before_update": before, "after_update": after, "reopened": reopened}
    case("partial_window_decode_reuse_optimizer_update_release", version_and_decode)

    def expect_error(fn):
        try:
            fn()
        except (RuntimeError, ValueError) as exc:
            return str(exc)
        raise AssertionError("expected a clear session lifecycle/identity error")

    def guards():
        pp = p.clone().requires_grad_()
        opts = compute | dict(prewarm_weights=True)
        messages = {}
        with WeightCacheSession(pp, **opts) as session:
            messages["different_weight"] = expect_error(lambda: native_forward(x, pp.clone(), cfg, session=session, **opts))
            messages["different_options"] = expect_error(lambda: native_forward(x, pp, cfg, session=session, **(opts | {"gemm": "scalar"})))
            other = torch.cuda.Stream()
            with torch.cuda.stream(other):
                messages["different_stream"] = expect_error(lambda: native_forward(x, pp, cfg, session=session, **opts))
            y, final = native_forward(x, pp, cfg, initial=s, session=session, **opts)
        messages["closed_before_backward"] = expect_error(lambda: torch.autograd.grad(y.sum()+final.sum(), pp))
        messages["closed_forward"] = expect_error(lambda: native_forward(x, pp, cfg, session=session, **opts))
        return messages
    case("session_identity_stream_and_lifetime_guards", guards)

    def module_contract():
        model = SharedGDN(cfg, device=args.device, allow_tf32=args.allow_tf32)
        with torch.no_grad():
            model.weight.copy_(p)
        assert list(dict(model.named_parameters())) == ["weight"]
        xx = x.clone().requires_grad_(); ss = s.clone().requires_grad_()
        with model.weight_cache() as scope:
            y, state = model(xx, ss)
            grads = torch.autograd.grad((y, state), (xx, model.weight, ss), (dy, ds))
            stats = scope.stats()
        actual = (y, state, *grads)
        assert stats["prewarm_launches"] == 1, stats
        return {"metrics": {key: compare(a, b, i >= 2) for i, (key, a, b) in enumerate(
            zip(("y", "cache", "dx", "dweight", "dinitial"), actual, reference))}, "session": stats}
    case("shared_module_owns_weight_and_defaults_to_prewarm", module_contract)
    report["status"] = "passed" if all(c["passed"] for c in report["cases"]) else "failed"
    save()
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
