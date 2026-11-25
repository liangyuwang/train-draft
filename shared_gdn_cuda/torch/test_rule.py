"""Direct CUDA GDN rule versus official FLA: no attention-module shell.

Both implementations receive q/k unchanged, g as log decay, beta already
activated, and an explicit initial state. Missing dependencies exit 2; actual
comparison failures exit 1. No dependency installation or CPU fallback occurs.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from shared_gdn_cuda.torch.test_accuracy import metric

NAMES = ("dq", "dk", "dv", "dg", "dbeta", "dh0")


def write_report(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def load_gpu(device):
    missing = [name for name in ("torch", "fla") if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError("Missing installed dependencies: "+", ".join(missing)+". Nothing installed.")
    import torch
    from shared_gdn_cuda.torch.module import load_extension
    from shared_gdn_cuda.torch.rule import native_rule
    from shared_gdn_cuda.torch.fla_reference import official_rule, fla_metadata
    if not torch.cuda.is_available():
        raise RuntimeError("A real PyTorch CUDA device is required; no CPU fallback")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("--device must select CUDA")
    torch.cuda.set_device(device)
    extension = load_extension()
    if not all(hasattr(extension, name) for name in ("rule_forward", "rule_backward")):
        raise RuntimeError("Native extension lacks direct-rule entry points; rebuild with python -m shared_gdn_cuda.torch.build")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    metadata = {"torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
                "device": str(device), "gpu": torch.cuda.get_device_name(device),
                "compute_capability": list(torch.cuda.get_device_capability(device)),
                "fla": fla_metadata(), "torch_tf32": False,
                "precision_note": "FLA Triton kernels choose internal dot/solve precision; torch flags do not override all Triton operations."}
    return torch, device, native_rule, official_rule, metadata


def make_inputs(torch, device, seed, batch, length, heads, key, value, mixed=False):
    generator = torch.Generator(device=device).manual_seed(seed)
    def normal(shape, scale):
        return torch.randn(shape, generator=generator, device=device, dtype=torch.float32)*scale
    q = normal((batch, length, heads, key), 0.4)
    # Fixed scaling controls the recurrent stability of this test distribution;
    # it does not normalize each token and is performed before both operators.
    k = normal(q.shape, 0.5/math.sqrt(key))
    v = normal((batch, length, heads, value), 0.3)
    g = -torch.rand((batch, length, heads), generator=generator, device=device, dtype=torch.float32)*0.2
    beta = torch.rand(g.shape, generator=generator, device=device, dtype=torch.float32)*0.8+0.1
    initial = normal((batch, heads, key, value), 0.05)
    if mixed and length:
        g[:, 0::7] = 0
        g[:, 1::7] = 0.01
        beta[:, 0::7] = 0
        beta[:, 1::7] = 1
    return q, k, v, g, beta, initial


def call_rule(function, values, scale, chunk_size=64, mode=None):
    kwargs = {"initial": values[5], "scale": scale, "chunk_size": chunk_size}
    if mode is not None:
        kwargs["mode"] = mode
    return function(*values[:5], **kwargs)


def evaluate_grad(torch, function, values, do, dht):
    leaves = tuple(value.detach().clone().requires_grad_(True) for value in values)
    output, final = function(leaves)
    if do is None:
        grads = torch.autograd.grad(final, leaves, dht, allow_unused=False)
    elif dht is None:
        grads = torch.autograd.grad(output, leaves, do, allow_unused=False)
    else:
        grads = torch.autograd.grad((output, final), leaves, (do, dht), allow_unused=False)
    return output.detach(), final.detach(), tuple(value.detach() for value in grads)


def decode_sequence(torch, function, values, state):
    rows = []
    for token in range(values[0].shape[1]):
        inputs = tuple(t[:, token:token+1].contiguous() for t in values[:5])+(state,)
        row, state = function(inputs)
        rows.append(row)
    return torch.cat(rows, dim=1), state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/rule_accuracy_fla.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--long-length", type=int, default=32768)
    parser.add_argument("--atol", type=float, default=5e-4)
    parser.add_argument("--rtol", type=float, default=3e-3)
    parser.add_argument("--grad-atol", type=float, default=2e-3)
    parser.add_argument("--grad-rtol", type=float, default=5e-3)
    args = parser.parse_args(argv)
    if args.long_length < 0 or min(args.atol, args.grad_atol) <= 0 or min(args.rtol, args.grad_rtol) < 0:
        parser.error("length must be nonnegative and tolerances valid")
    report = {"status": "starting", "gpu_executed": False, "baseline": "direct official FLA GDN operator",
              "contract": "BTHK/BTHV; raw q/k; log-decay g; activated beta; BHKV state; no projections/conv/norm/residual",
              "dtype": "float32", "seed": args.seed, "cases": [],
              "tolerances": {"atol": args.atol, "rtol": args.rtol, "grad_atol": args.grad_atol, "grad_rtol": args.grad_rtol}}
    try:
        torch, device, native, official, environment = load_gpu(args.device)
        report["environment"] = environment
    except Exception as error:
        report.update(status="unavailable", reason=str(error))
        write_report(args.report, report)
        print("UNAVAILABLE: "+str(error), file=sys.stderr)
        return 2

    def compare(a, b, grad=False):
        return metric(torch, a, b, args.grad_atol if grad else args.atol,
                      args.grad_rtol if grad else args.rtol)
    def run(name, function, **details):
        row = {"name": name, **details}
        started = time.perf_counter()
        try:
            result = function()
            report["gpu_executed"] = True
            row.update(metrics=result, passed=all(value["passed"] for value in result.values()))
        except Exception as error:
            row.update(passed=False, error=str(error), traceback=traceback.format_exc())
        row["seconds"] = time.perf_counter()-started
        report["cases"].append(row)
        print(("PASS " if row["passed"] else "FAIL ")+name, flush=True)
        write_report(args.report, report)
    values = make_inputs(torch, device, args.seed, 2, 37, 2, 16, 32, mixed=True)
    scale = 0.37
    def forward_case(chunk, data=values, actual_scale=scale, mode="chunk"):
        with torch.no_grad():
            expected = call_rule(official, data, actual_scale, mode=mode)
            actual = call_rule(native, data, actual_scale, chunk)
        return {name: compare(a, b) for name, a, b in zip(("output", "final_state"), actual, expected)}
    for chunk in (1, 7, 16, 64):
        run("raw_qk_mixed_gates_chunk_%d" % chunk, lambda chunk=chunk: forward_case(chunk),
            shape=list(values[0].shape), value_dim=32, scale=scale, chunk_size=chunk)
    cotangents = torch.Generator(device=device).manual_seed(args.seed+1000)
    do = torch.randn(values[2].shape, generator=cotangents, device=device, dtype=torch.float32)*0.05
    dht = torch.randn(values[5].shape, generator=cotangents, device=device, dtype=torch.float32)*0.02
    def gradient_case(chunk, output_seed=do, state_seed=dht, split=None):
        def native_call(leaves):
            if split is None:
                return call_rule(native, leaves, scale, chunk)
            first = tuple(t[:, :split].contiguous() for t in leaves[:5])+(leaves[5],)
            y1, carry = call_rule(native, first, scale, chunk)
            tail = tuple(t[:, split:].contiguous() for t in leaves[:5])+(carry,)
            y2, final = call_rule(native, tail, scale, chunk)
            return torch.cat((y1, y2), dim=1), final
        expected = evaluate_grad(torch, lambda z: call_rule(official, z, scale), values, output_seed, state_seed)
        actual = evaluate_grad(torch, native_call, values, output_seed, state_seed)
        result = {"output": compare(actual[0], expected[0]), "final_state": compare(actual[1], expected[1])}
        result.update({name: compare(a, b, True) for name, a, b in zip(NAMES, actual[2], expected[2])})
        return result
    for chunk in (7, 16, 64):
        run("all_six_vjps_chunk_%d" % chunk, lambda chunk=chunk: gradient_case(chunk), chunk_size=chunk)
    run("output_only_loss", lambda: gradient_case(7, state_seed=None))
    run("terminal_state_only_loss", lambda: gradient_case(7, output_seed=None))
    run("autograd_across_two_native_calls", lambda: gradient_case(7, split=13), split=13)

    def continuation():
        with torch.no_grad():
            full = call_rule(official, values, scale)
            prefix = tuple(t[:, :25].contiguous() for t in values[:5])+(values[5],)
            tail = tuple(t[:, 25:].contiguous() for t in values[:5])+(values[5],)
            native_prefix, ns = call_rule(native, prefix, scale, 7)
            fla_prefix, fs = call_rule(official, prefix, scale)
            ny, ns = decode_sequence(torch, lambda z: call_rule(native, z, scale, 1), tail, ns)
            fy, fs = decode_sequence(torch, lambda z: call_rule(official, z, scale, mode="decode"), tail, fs)
            native_full, fla_full = torch.cat((native_prefix, ny), 1), torch.cat((fla_prefix, fy), 1)
        return {"output_vs_fla_chunk": compare(native_full, full[0]), "state_vs_fla_chunk": compare(ns, full[1]),
                "output_vs_fla_fused_recurrent": compare(native_full, fla_full), "state_vs_fla_fused_recurrent": compare(ns, fs)}
    run("prefill_then_12_decode_tokens", continuation)
    one = make_inputs(torch, device, args.seed+1, 2, 1, 2, 32, 48, mixed=True)
    run("one_token_default_scale", lambda: forward_case(1, one, None, "decode"), shape=list(one[0].shape), value_dim=48)
    if args.long_length:
        long_values = make_inputs(torch, device, args.seed+2, 1, args.long_length, 1, 16, 32)
        run("long_context", lambda: forward_case(127, long_values, None), length=args.long_length, chunk_size=127)
    else:
        report["explicitly_disabled"] = ["long_context (--long-length 0)"]
    report["cases_run"] = len(report["cases"])
    report["cases_failed"] = sum(not row["passed"] for row in report["cases"])
    report["status"] = "failed" if report["cases_failed"] else "passed"
    write_report(args.report, report)
    return 1 if report["cases_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
