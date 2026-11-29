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
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time
import traceback

from .accuracy_metrics import (classify_accuracy, tensor_metrics, validate_tolerances,
    accuracy_policy_metadata, fla_comparable_results, parameter_gradient_slices)

VARIANTS = {
    "native_cublas": {},
    "native_batch_serial": {},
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
    "native_window_wy_reference": {"recurrence": "wy", "wy_precision": "fp32", "parallel_param_grads": False, "parallel_shell": False},
    "native_window_wy_parallel": {"recurrence": "wy", "wy_precision": "fp32", "parallel_param_grads": True, "parallel_shell": False},
    "native_window_wy_tensor": {"recurrence": "wy", "wy_precision": "bf16x6", "parallel_param_grads": False, "parallel_shell": False},
    "native_window_wy_optimized": {"recurrence": "wy", "wy_precision": "bf16x6", "parallel_param_grads": True, "parallel_shell": False},
    "native_window_wy_shell": {"recurrence": "wy", "wy_precision": "fp32", "parallel_param_grads": True, "parallel_shell": True},
    "native_window_wy_core_reference": {"recurrence": "wy", "wy_precision": "fp32", "wy_core_precision": "bf16x6", "parallel_param_grads": True, "parallel_shell": True, "wy_tensor_backward": False, "wy_tensor_boundary": False, "wy_parallel_solve": False},
    "native_window_wy_grad_tensor": {"recurrence": "wy", "wy_precision": "fp32", "wy_core_precision": "bf16x6", "parallel_param_grads": True, "parallel_shell": True, "wy_tensor_backward": True, "wy_tensor_boundary": False, "wy_parallel_solve": False},
    "native_window_wy_boundary_tensor": {"recurrence": "wy", "wy_precision": "fp32", "wy_core_precision": "bf16x6", "parallel_param_grads": True, "parallel_shell": True, "wy_tensor_backward": False, "wy_tensor_boundary": True, "wy_parallel_solve": False},
    "native_window_wy_core_tensor": {"recurrence": "wy", "wy_precision": "fp32", "wy_core_precision": "bf16x6", "parallel_param_grads": True, "parallel_shell": True, "wy_tensor_backward": True, "wy_tensor_boundary": True, "wy_parallel_solve": False},
    "native_window_wy_solve": {"recurrence": "wy", "wy_precision": "fp32", "wy_core_precision": "bf16x6", "parallel_param_grads": True, "parallel_shell": True, "wy_tensor_backward": False, "wy_tensor_boundary": False, "wy_parallel_solve": True},
    "native_window_autotuned": {"recurrence": "auto"},
    "native_window_auto": {"recurrence": "auto"},
    "native_window_auto_policy": {"recurrence": "auto", "cache_weights": True},
    "native_window_auto_prewarm": {"recurrence": "auto", "prewarm_weights": True},
    "native_window_auto_cache": {"recurrence": "auto", "cache_weights": True, "prewarm_weights": True},
    "native_window_auto_overlap": {"recurrence": "auto", "cache_weights": True, "prewarm_weights": True, "overlap": True},
}
# Direct paths differ only in the named dot precision; compensated controls stay available.
for _name, _control in (('native_window_wy_grad_bf16','native_window_wy_grad_tensor'),
                        ('native_window_wy_boundary_bf16','native_window_wy_boundary_tensor'),
                        ('native_window_wy_core_bf16','native_window_wy_core_tensor')):
    VARIANTS[_name] = dict(VARIANTS[_control], wy_core_precision='bf16')
VARIANTS['native_window_wy_local_bf16'] = dict(VARIANTS['native_window_wy_core_reference'], wy_precision='bf16')
VARIANTS['native_window_wy_all_bf16'] = dict(VARIANTS['native_window_wy_core_bf16'], wy_precision='bf16')
# Fixed, explicitly non-autotuned controls. These are not claimed optimal.
FIXED_BF16_PLAN = dict(recurrence="wy", wy_precision="bf16", wy_core_precision="bf16",
    wy_chunk_size=64, wy_tensor_warps=2, parallel_shell=True, parallel_param_grads=True,
    param_grad_rows=128, wy_value_tile=4, wy_tensor_boundary=False, wy_tensor_backward=True,
    wy_parallel_solve=True, cache_weights=False, prewarm_weights=False, overlap=False)
VARIANTS["native_window_fixed_bf16"] = dict(FIXED_BF16_PLAN)
VARIANTS["native_window_fixed_bf16_overlap"] = dict(FIXED_BF16_PLAN, overlap=True)
VARIANTS["native_window_fixed_bf16_warp4"] = dict(FIXED_BF16_PLAN, wy_tensor_warps=4)

# Calibrate ONCE, then preserve every selected option except the named switch.
AUTOTUNED_ABLATIONS = {
    "native_window_autotuned": {},
    "native_window_autotuned_overlap": {"overlap": True},
    "native_window_autotuned_policy": {"cache_weights": True},
    "native_window_autotuned_prewarm": {"prewarm_weights": True},
}
for _name in AUTOTUNED_ABLATIONS:
    VARIANTS[_name] = {"recurrence": "auto"}


def frozen_ablation_plans(options):
    control = dict(options, overlap=False, cache_weights=False, prewarm_weights=False)
    return {name: control | patch for name, patch in AUTOTUNED_ABLATIONS.items()}


DEFAULT_VARIANTS = ["native_cublas", "native_window_recurrent", "native_window_wy",
                    "native_window_auto", "native_window_auto_cache", "native_window_auto_overlap"]


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


def percentile(values, fraction):
    values = sorted(values)
    return values[min(len(values)-1, int((len(values)-1)*fraction))]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/shared_attn_speed.json"))
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 2048, 8192])
    parser.add_argument("--batch-sizes", "--batch-size", dest="batch_sizes", type=int, nargs="+", default=[1])
    parser.add_argument("--batch-tile", type=int, default=0, help="0 processes all batch rows together; positive bounds native scratch")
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
    parser.add_argument("--wy-precision", choices=("fp32", "bf16x6", "bf16"), default="fp32",
                        help="WY local products: strict FP32, compensated BF16x6, or direct BF16 MMA; state/solve stay FP32")
    parser.add_argument("--wy-core-precision", choices=("bf16x6","bf16"), default="bf16x6",
                        help="arithmetic for enabled boundary/backward Tensor Core paths; FP32 state and accumulator")
    parser.add_argument("--parallel-param-grads", action=argparse.BooleanOptionalAction, default=True,
                        help="parallel deterministic FP32 nonmatrix dW reduction for eligible long windows")
    parser.add_argument("--parallel-shell", action=argparse.BooleanOptionalAction, default=False,
                        help="opt-in multi-token FP32 cooperative normalization/gating shell; strict controls keep it disabled")
    parser.add_argument("--wy-tensor-backward", action=argparse.BooleanOptionalAction, default=False,
                        help="compensated Tensor Core independent backward contractions; FP32 accumulation")
    parser.add_argument("--wy-tensor-boundary", action=argparse.BooleanOptionalAction, default=False,
                        help="fused compensated Tensor Core boundary products; fixed 16-column tile, FP32 state")
    parser.add_argument("--wy-parallel-solve", action=argparse.BooleanOptionalAction, default=False,
                        help="cooperative FP32 triangular solve")
    parser.add_argument("--wy-value-tile", type=int, choices=(0, 1, 2, 4, 8, 16, 32), default=0,
                        help="WY FP32 state/boundary value tile; 0 keeps the capacity-based default")
    parser.add_argument("--wy-tensor-warps", type=int, choices=(1, 2, 4), default=1,
                        help="BF16x6 WMMA column warps per CTA, sharing one A decomposition")
    parser.add_argument("--param-grad-rows", type=int, choices=(128, 256, 512), default=256,
                        help="deterministic FP32 nonmatrix gradient partial-reduction row tile")
    parser.add_argument("--autotune-budget-mib", type=float, default=None,
                        help="candidate incremental allocation budget; omitted uses 70%% of currently free GPU memory")
    parser.add_argument("--autotune-max-candidates", type=int, default=56)
    parser.add_argument("--autotune-fixed-window", action="store_true",
                        help="freeze requested outer window/chunk/state stride while tuning kernel and batch tiles")
    parser.add_argument("--diagnostic-timing", action="store_true",
                        help="time finite accuracy failures as diagnostic only; retains failures, exits 1, no qualified speedup")
    parser.add_argument("--autotune-cache", type=Path, default=None,
                        help="optional persistent tuning cache; cached winners are revalidated on current data")
    parser.add_argument("--autotune-warmup", type=int, default=3)
    parser.add_argument("--autotune-repeats", type=int, default=7)
    parser.add_argument("--autotune-finalists", type=int, default=4)
    parser.add_argument("--autotune-finalist-rounds", type=int, default=4)
    parser.add_argument("--autotune-finalist-repeats", type=int, default=7)
    parser.add_argument("--autotune-min-improvement", type=float, default=.02)
    parser.add_argument("--autotune-objective", choices=("auto","prefill","training","decode"), default="auto",
                        help="auto selects full forward+backward when training is requested; all measured phases reuse that plan")
    parser.add_argument("--autotune-tensor-core", action=argparse.BooleanOptionalAction, default=True,
                        help="include guarded direct BF16 and compensated BF16x6 WY candidates; never changes projection precision")
    parser.add_argument("--state-stride", type=int, default=2)
    parser.add_argument("--fla-chunk-size", type=int, choices=[16, 32, 64], default=64)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--phases", nargs="+", choices=["prefill", "backward", "forward_backward", "decode"],
                        default=["prefill", "backward", "forward_backward", "decode"])
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=DEFAULT_VARIANTS)
    parser.add_argument("--dtype", choices=("float32","bfloat16"), default="float32")
    parser.add_argument("--matmul-precision", choices=("auto","fp32","tf32","bf16"), default="auto")
    parser.add_argument("--allow-tf32", action="store_true", help="explicit reduced-precision cuBLAS / PyTorch GEMM policy")
    parser.add_argument("--l2-fraction", type=float, default=.5)
    parser.add_argument("--l2-window-bytes", type=int, default=0)
    parser.add_argument("--l2-offset-bytes", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--accuracy-policy", choices=("strict","fla_comparable","fla_distribution"), default="strict",
                        help="strict and original pointwise FLA gates unchanged; fla_distribution explicitly checks per-group normalized error distributions and extremes")
    parser.add_argument("--accuracy-gate", choices=("fp64", "both"), default="fp64",
                        help="fp64: native accuracy required, FLA disagreement reported; both additionally requires FLA agreement")
    for prefix, label in (("", "FP32 native vs official FLA agreement"), ("fp64-", "FP32 accuracy vs recurrent FP64 oracle"),
                          ("bf16-", "BF16 native vs official FLA agreement"), ("bf16-fp64-", "BF16 accuracy vs recurrent FP64 oracle")):
        mixed = prefix.startswith("bf16-")
        parser.add_argument("--"+prefix+"atol", type=float, default=.02 if mixed else 5e-4, help=label+": output/cache absolute tolerance")
        parser.add_argument("--"+prefix+"rtol", type=float, default=.05 if mixed else 3e-3, help=label+": output/cache relative tolerance")
        parser.add_argument("--"+prefix+"grad-atol", type=float, default=.03 if mixed else 2e-3, help=label+": gradient absolute tolerance")
        parser.add_argument("--"+prefix+"grad-rtol", type=float, default=.1 if mixed else 5e-3, help=label+": gradient relative tolerance")
    args = parser.parse_args(argv)
    try:
        for prefix in ("", "fp64_", "bf16_", "bf16_fp64_"):
            for grad in ("", "grad_"):
                validate_tolerances(getattr(args,prefix+grad+"atol"),getattr(args,prefix+grad+"rtol"))
    except ValueError as exc:
        parser.error(str(exc))
    if min(args.batch_sizes+args.lengths+[args.repeats, args.decode_steps, args.chunk_size, args.state_stride, args.window_size, args.wy_min_tokens]) < 1 or args.warmup < 0 or args.batch_tile < 0:
        parser.error("batch sizes/lengths/repeats/chunks/stride/decode steps must be positive; warmup/batch tile nonnegative")
    if args.autotune_max_candidates < 2 or args.autotune_warmup < 0 or args.autotune_repeats < 1:
        parser.error("autotune requires max-candidates>=2, warmup>=0 and repeats>=1")
    if not 2 <= args.autotune_finalists <= 8 or not 2 <= args.autotune_finalist_rounds <= 32 or not 1 <= args.autotune_finalist_repeats <= 100:
        parser.error("autotune finalist count/rounds/repeats must be in [2,8]/[2,32]/[1,100]")
    if not math.isfinite(args.autotune_min_improvement) or not 0 <= args.autotune_min_improvement < 1:
        parser.error("autotune-min-improvement must be finite in [0,1)")
    if args.autotune_objective == "training" and not any(p in args.phases for p in ("backward","forward_backward")):
        parser.error("training autotune objective requires a training phase")
    if args.autotune_objective == "decode" and "decode" not in args.phases:
        parser.error("decode autotune objective requires decode phase")
    if args.autotune_budget_mib is not None and (not math.isfinite(args.autotune_budget_mib) or args.autotune_budget_mib*2**20 < 1):
        parser.error("autotune-budget-mib must be finite and at least one byte")
    if not 0 < args.l2_fraction <= 1 or min(args.l2_window_bytes, args.l2_offset_bytes) < 0:
        parser.error("invalid L2 budget or window")
    if args.allow_tf32 and (args.dtype=="bfloat16" or args.matmul_precision not in ("auto","tf32")):
        parser.error("allow-tf32 is the legacy FP32 switch; choose matmul-precision explicitly for BF16")
    if args.matmul_precision in ("tf32","bf16") and any(VARIANTS[n].get("gemm","cublas")!="cublas" for n in args.variants):
        parser.error("reduced matmul precision requires cuBLAS variants")
    if args.allow_tf32 and any(VARIANTS[n].get("gemm", "cublas") != "cublas" for n in args.variants):
        parser.error("--allow-tf32 requires cuBLAS variants; run scalar/tiled diagnostics separately in strict FP32")
    return args


def tolerances(args, gradient=False, fp64=False):
    prefix = ("bf16_" if args.dtype=="bfloat16" else "") + ("fp64_" if fp64 else "") + ("grad_" if gradient else "")
    return getattr(args, prefix+"atol"), getattr(args, prefix+"rtol")


def native_execution_metadata(dtype, options, session_stats):
    """Describe dispatch policy and positive observations, not hardware profiling.

    Match resolved_matmul_precision<float, Storage> in gdn_backend.hpp. Counters
    cover the entire session, so a decode row can include its WY prompt prefill.
    Scalar recurrence without parallel dispatch has no dedicated launch counter;
    an empty observed list is unknown, not proof that no recurrence executed.
    """
    requested = options.get("matmul_precision", "auto")
    effective = requested
    if requested == "auto":
        effective = "bf16" if dtype == "bfloat16" else ("tf32" if options.get("allow_tf32", False) else "fp32")
    stats = session_stats or {}
    observed = []
    for name, counters in (
        ("wy", ("wy_forward_calls", "wy_backward_calls")),
        ("parallel_recurrent", ("parallel_forward_launches", "parallel_backward_launches")),
        ("scalar_recurrent_fallback", ("recurrence_fallbacks",)),
    ):
        if any(stats.get(counter, 0) > 0 for counter in counters):
            observed.append(name)
    return {
        "projection_precision_requested": requested,
        "projection_precision_effective": effective,
        "projection_backend": options.get("gemm", "cublas"),
        "cublas_observed_session": (stats["cublas_phase_calls"] > 0 if "cublas_phase_calls" in stats else None),
        "recurrence_requested": options.get("recurrence", "auto"),
        "recurrence_observed_session": observed,
        "wy_precision_requested": options.get("wy_precision", "fp32"),
        "wy_core_precision_requested": options.get("wy_core_precision", "bf16x6"),
        "wy_value_tile_requested": options.get("wy_value_tile", 0),
        "wy_tensor_warps_requested": options.get("wy_tensor_warps", 1),
        "param_grad_rows_requested": options.get("param_grad_rows", 256),
        "wy_core_when_selected": ("direct_bf16_wmma_selected_matrix_stages_fp32_state_solve"
                                  if options.get("wy_precision") == "bf16" else "bf16x6_wmma_selected_matrix_stages_fp32_state_solve"
                                  if options.get("wy_precision", "fp32") == "bf16x6" else "fp32_simt_with_optional_core_tensor_paths"
                                  if options.get("wy_tensor_backward") or options.get("wy_tensor_boundary") else "strict_fp32_simt"),
        "wy_tensor_dispatch_observed_session": any(stats.get(key, 0) > 0 for key in
            ("wy_tensor_forward_calls", "wy_tensor_backward_calls")),
        "wy_tensor_backward_requested": options.get("wy_tensor_backward", False),
        "wy_tensor_boundary_requested": options.get("wy_tensor_boundary", False),
        "wy_tensor_boundary_value_tile": 16 if options.get("wy_tensor_boundary", False) else None,
        "wy_tensor_gradient_observed_session": stats.get("wy_tensor_gradient_calls", 0) > 0,
        "wy_tensor_boundary_observed_session": any(stats.get(key, 0) > 0 for key in
            ("wy_tensor_boundary_forward_calls", "wy_tensor_boundary_backward_calls")),
        "wy_parallel_solve_requested": options.get("wy_parallel_solve", False),
        "wy_parallel_solve_observed_session": stats.get("wy_parallel_solve_calls", 0) > 0,
        "parallel_shell_requested": options.get("parallel_shell", False),
        "parallel_shell_observed_session": any(stats.get(key, 0) > 0 for key in
            ("parallel_shell_forward_launches", "parallel_shell_backward_launches")),
        "parallel_param_grads_requested": options.get("parallel_param_grads", True),
        "param_reduction_observed_session": (stats["param_reduction_calls"] > 0 if "param_reduction_calls" in stats else None),
        "wy_direct_local_observed_session": any(stats.get(k,0)>0 for k in ("wy_direct_forward_calls","wy_direct_backward_calls")),
        "wy_direct_gradient_observed_session": stats.get("wy_direct_gradient_calls",0)>0,
        "wy_direct_boundary_observed_session": any(stats.get(k,0)>0 for k in ("wy_direct_boundary_forward_calls","wy_direct_boundary_backward_calls")),
        "tensor_core_usage": "not_profiled",
    }



def execution_label(row):
    """Requested options plus resolved projection precision; auto tile values remain labeled 0."""
    if row["variant"] == "fla":
        return row["dtype"] + "; official FLA; " + row.get("timing_classification", "unclassified")
    options, schedule = row.get("native_options") or {}, row.get("native_schedule") or {}
    precision = (row.get("native_execution") or {}).get("projection_precision_effective", "unknown")
    reduction = "parallel/%s" % options.get("param_grad_rows", 256) if options.get("parallel_param_grads", True) else "serial"
    return ("%s; projection=%s; recurrence=%s; core=%s; core_dot=%s; warps=%s; value_tile=%s; gradient_tensor=%s; boundary_tensor=%s; cooperative_solve=%s; dw_policy=%s; shell_requested=%s; batch_tile=%s; window=%s; stride=%s" %
            (row["dtype"], precision, options.get("recurrence", "auto"), options.get("wy_precision", "fp32"), options.get("wy_core_precision", "bf16x6"),
             options.get("wy_tensor_warps", 1), options.get("wy_value_tile", 0),
             options.get("wy_tensor_backward", False), options.get("wy_tensor_boundary", False), options.get("wy_parallel_solve", False),
             reduction, "cooperative" if options.get("parallel_shell", False) else "scalar",
             row.get("effective_batch_tile"), row.get("effective_window"), schedule.get("state_stride")))


def _plan_differences(left, right, ignored=()):
    differences = {}
    for group in ("native_options", "native_schedule"):
        a, b = left.get(group) or {}, right.get(group) or {}
        for key in sorted(a.keys() | b.keys()):
            if key not in ignored and a.get(key) != b.get(key):
                differences[group + "." + key] = {"control": a.get(key), "candidate": b.get(key)}
    return differences


def update_comparisons(report):
    """Refresh ratios after each timed row, including reports from failed sweeps.

    No timing or acceptance rule is changed here. Native paired ablations only
    attribute a ratio to the selected switch when every other setting matches.
    Batch scaling reports plan changes explicitly; it never infers missing
    Tensor Cores, serial execution or a kernel bottleneck from a timing ratio.
    """
    rows = report["results"]
    def key(row): return (row["dtype"], row["batch_size"], row["phase"], row["length"])
    fla = {key(r): r for r in rows if r["variant"] == "fla"}
    indexed = {(r["variant"],) + key(r): r for r in rows}
    for row in rows:
        baseline = fla.get(key(row))
        ratio = baseline["host_ms_median"] / row["host_ms_median"] if baseline is not None else None
        qualified = baseline is not None and row["baseline_accuracy_passed"] and row["native_accuracy_passed"] is not False and row.get("accuracy_passed",True)
        row.update(raw_speed_ratio_vs_fla=ratio, speedup_accuracy_qualified=qualified,
                   speedup_vs_fla=ratio if qualified else None, configuration_label=execution_label(row))
        policy_qualified = (baseline is not None and row.get('accuracy_policy') in ('fla_comparable','fla_distribution')
                            and row.get('policy_accuracy_passed') is True and row.get('baseline_valid') is True)
        row.update(policy_speedup_qualified=policy_qualified,
                   policy_speedup_vs_fla=ratio if policy_qualified else None)
    pairs = (("native_window_fixed_bf16", "native_window_fixed_bf16_overlap", "overlap"),
             ("native_window_fixed_bf16", "native_window_fixed_bf16_warp4", "wy_tensor_warps"),
             ("native_window_autotuned", "native_window_autotuned_overlap", "overlap"),
             ("native_window_autotuned", "native_window_autotuned_policy", "cache_weights"),
             ("native_window_autotuned", "native_window_autotuned_prewarm", "prewarm_weights"),
             ("native_window_wy_reference", "native_window_wy_parallel", "parallel_param_grads"),
             ("native_window_wy_reference", "native_window_wy_tensor", "wy_precision"),
             ("native_window_wy_parallel", "native_window_wy_optimized", "wy_precision"),
             ("native_window_wy_tensor", "native_window_wy_optimized", "parallel_param_grads"),
             ("native_window_wy_parallel", "native_window_wy_shell", "parallel_shell"),
             ("native_window_wy_core_reference", "native_window_wy_grad_tensor", "wy_tensor_backward"),
             ("native_window_wy_core_reference", "native_window_wy_boundary_tensor", "wy_tensor_boundary"),
             ("native_window_wy_core_reference", "native_window_wy_solve", "wy_parallel_solve"),
             ("native_window_wy_grad_tensor", "native_window_wy_core_tensor", "wy_tensor_boundary"),
             ("native_window_wy_boundary_tensor", "native_window_wy_core_tensor", "wy_tensor_backward"),
             ("native_window_wy_core_reference", "native_window_wy_local_bf16", "wy_precision"),
             ("native_window_wy_grad_tensor", "native_window_wy_grad_bf16", "wy_core_precision"),
             ("native_window_wy_boundary_tensor", "native_window_wy_boundary_bf16", "wy_core_precision"),
             ("native_window_wy_core_tensor", "native_window_wy_core_bf16", "wy_core_precision"),
             ("native_window_wy_core_bf16", "native_window_wy_all_bf16", "wy_precision"))
    def policy_pair(control, candidate):
        return (control.get('accuracy_policy') == candidate.get('accuracy_policy')
                and candidate.get('accuracy_policy') in ('fla_comparable','fla_distribution')
                and all(r.get('policy_accuracy_passed') is True and r.get('baseline_valid') is True
                        and r.get('accuracy_passed') is True for r in (control,candidate)))
    ablations, scaling = [], []
    for row in rows:
        for control_name, candidate_name, changed in pairs:
            if row["variant"] != candidate_name: continue
            control = indexed.get((control_name,) + key(row))
            if control is None: continue
            differences = _plan_differences(control, row, (changed,))
            matched = not differences
            ratio = control["host_ms_median"] / row["host_ms_median"] if matched else None
            qualified = (matched and control["native_accuracy_passed"] is True and row["native_accuracy_passed"] is True
                         and control.get("accuracy_passed",True) and row.get("accuracy_passed",True))
            ablations.append(dict(control=control_name, candidate=candidate_name, changed_option=changed,
                dtype=row["dtype"], batch_size=row["batch_size"], phase=row["phase"], length=row["length"],
                status="matched_configuration" if matched else "configuration_mismatch",
                other_setting_differences=differences, raw_speed_ratio_vs_control=ratio,
                speedup_accuracy_qualified=qualified, speedup_vs_control=ratio if qualified else None,
                accuracy_policy=row.get('accuracy_policy','strict'),
                policy_speedup_qualified=matched and policy_pair(control,row),
                policy_speedup_vs_control=ratio if matched and policy_pair(control,row) else None))
        if row["batch_size"] <= 1: continue
        control = indexed.get((row["variant"], row["dtype"], 1, row["phase"], row["length"]))
        if control is None: continue
        latency = row["host_ms_median"] / control["host_ms_median"]
        differences = _plan_differences(control, row)
        scaling.append(dict(variant=row["variant"], dtype=row["dtype"], phase=row["phase"], length=row["length"],
            control_batch_size=1, batch_size=row["batch_size"], batch_latency_ratio=latency,
            throughput_ratio=row["batch_size"] / latency, same_requested_plan=not differences,
            plan_differences=differences, control_effective_batch_tile=control.get("effective_batch_tile"),
            effective_batch_tile=row.get("effective_batch_tile"),
            accuracy_policy=row.get('accuracy_policy','strict'),
            policy_accuracy_qualified=policy_pair(control,row),
            policy_batch_latency_ratio=latency if policy_pair(control,row) else None,
            policy_throughput_ratio=row['batch_size']/latency if policy_pair(control,row) else None,
            accuracy_qualified=(control.get("accuracy_passed",True) and row.get("accuracy_passed",True) and
                (control["baseline_accuracy_passed"] and row["baseline_accuracy_passed"]
                 if row["variant"] == "fla" else control["native_accuracy_passed"] is True and row["native_accuracy_passed"] is True))))
    report["native_ablations"], report["batch_scaling"] = ablations, scaling


def main(argv=None):
    args = parse_args(argv)
    from .native_traffic import source_identity
    report = {"status": "starting", "gpu_execution_attempted": False, "gpu_executed": False,
              "source_identity": source_identity(),
              "baseline": "official FLA GDN operators + identical NVlabs attention shell",
              "dtype": args.dtype, "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "results": [], "accuracy_preflight": [], "oracle_checks": [], "autotuning": [], "python": platform.python_version(),
              "accuracy_contract": {
                  "gate": args.accuracy_gate, "policy": accuracy_policy_metadata(args.accuracy_policy),
                  "fp64_oracle": "native original per-sample recurrent module, same storage-rounded inputs/weights and FP32 caches/cotangents promoted to FP64; not FLA FP64 or independent model proof",
                  "fla": "real installed official FLA; agreement is separately reported, never assumed exact truth",
                  "budgets": {kind: {name: dict(zip(("atol","rtol"), tolerances(args,grad,oracle)))
                                     for name,grad in (("forward",False),("gradient",True))}
                              for kind,oracle in (("vs_fla",False),("vs_fp64",True))},
                  "defaults": "FP32 budgets unchanged; separate explicit BF16 engineering budgets include storage quantization and are not validated accuracy guarantees; no sequence-length-dependent relaxation",
                  "invalid_data": "shape/device/nonfinite errors always block timing, including the FLA baseline",
                  "baseline": "finite FLA failing FP64 may be timed diagnostically; strict speedup_vs_fla is then null; an explicit FLA policy is qualified separately",
                  "preflight": "all variants/gradients/decode metrics saved before gate; oracle/validation outputs released before timing"},
              "timing_contract": {
                  "primary": "synchronized host wall time; dispatch, allocations and completion included",
                  "event_ms": "device-event interval, not sum of isolated kernel durations",
                  "setup_and_first_call_ms": "session creation, first invocation and required graph/prompt setup; no deliberate cache flush",
                  "backward": "fresh forward graph prepared and synchronized outside each steady timed backward",
                  "decode": "prompt prefill excluded from steady timing; fixed prefix then sequential one-token calls",
                  "native_lifecycle": "ALL native variants reuse a session across calls; close excluded from steady time",
                  "overlap": "optional D2D checkpoint/prefetch using events, not CPU offload/TMA",
                  "memory": "validation outputs/FP64 oracle are released first; torch peaks include session scratch; scratch_bytes is a subset, not additive; CUDA library internal allocations excluded",
                  "training_policy": "native boundary checkpoints/recompute versus ordinary FLA autograd",
                  "batch": "B=1 retains legacy 2D; B>1 uses native [B,T,D] and real batched FLA; native_batch_serial explicitly loops the legacy full module with one shared session",
                  "decode_throughput": "tokens/sec counts B*steps; decode_step_ms is latency per batched step",
                  "batch_cache": "canonical flat [L,B,S]; FLA state packing is included, not hidden from timing",
                  "cache": "policy/prewarm do not change GEMM or recurrence; no guaranteed L2 residency",
                  "window": "legacy variants use chunk_size; native_window_* use window_size; compare window_recurrent to window_wy to isolate WY",
                  "wy": "wy_precision selects fp32 SIMT, compensated bf16x6, or direct bf16 local products; wy_core_precision selects compensated/direct arithmetic for enabled wy_tensor_backward/wy_tensor_boundary; state/solve/accumulation remain FP32; singleton decode always recurrent",
                  "bf16": "BF16 x/weights/loop output/tape; FP32 native projection outputs/core/state/cache/dW accumulation; BF16 leaf dW cast once per backward call",
                  "autotuning": "native_window_autotuned calibrates once per (B,N) before preflight/timing, then reuses one fixed backend/schedule across phases; objective training when any backward phase is requested, otherwise prefill or singleton decode; decode-only prompt uses the base finite window and is excluded from steady timing; calibration never chooses reduced projection precision; training calibration uses the same dy/ds cotangents as preflight and timed backward",
                  "matmul_precision": args.matmul_precision,
                  "native_execution": "effective projection policy is resolved from dtype/options; observed paths use cumulative session dispatch counters including setup, decode prompt and untimed forward/recompute; an empty recurrence list is unknown; cuBLAS does not prove Tensor Core use, which requires profiling",
                  "state_compute": "FP32 state, adjoints, solve and accumulation; selected local, independent gradient and boundary Tensor Core products are separately opt-in",
                  "comparison_reporting": "resolved storage/projection/WY/reduction/shell/schedule labels; paired native ablations reject other setting mismatches; batch latency and throughput ratios identify plan changes, not bottleneck causes",
                  "parameter_reduction": "eligible nonmatrix shared dW uses deterministic FP32 row-tile partials and final accumulation; no floating atomic reduction",
                  "fla_bf16_rounding": "official BF16 QKV/readout plus BF16 linear outputs; native retains these internal arrays FP32, so internal rounding policies differ"}}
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
        torch_tf32 = args.allow_tf32 or args.matmul_precision == "tf32"
        torch.set_float32_matmul_precision("high" if torch_tf32 else "highest")
        torch.backends.cuda.matmul.allow_tf32 = torch_tf32
        torch.backends.cudnn.allow_tf32 = False
        try:
            extension = load_extension()
        except RuntimeError as exc:
            report.update(status="unavailable", reason=str(exc))
            write_report(args.report, report)
            return 2
        cfg = Config(args.dim, args.heads, args.key_dim, args.value_dim, args.loops, args.conv_size)
        report["configuration"] = asdict(cfg)
        report["environment"] = {"torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
            "fla": fla_metadata(dtype=args.dtype), "torch_tf32": torch_tf32,
            "native_binding_api_version": extension.binding_api_version(),
            "native_extension_file": getattr(extension, "__file__", None),
            "native_extension_sha256": (hashlib.sha256(Path(extension.__file__).read_bytes()).hexdigest()
                if getattr(extension,"__file__",None) and Path(extension.__file__).is_file() else None),
            "fla_internal_precision": "FLA Triton kernels choose their own dot/solve precision; torch flags do not override it"}
        device = torch.device(args.device)
        rng = torch.Generator(device=device).manual_seed(args.seed)
        storage_dtype = getattr(torch,args.dtype)
        base_params = make_flat_parameters(cfg, device=device, dtype=storage_dtype, seed=args.seed)
        names = ["fla"] + args.variants
        schedule_keys = frozenset(("chunk_size", "window_size", "state_stride", "batch_tile"))
        selected_plans = {}
        tuning_objective = ("training" if any(p in args.phases for p in ("backward", "forward_backward"))
                            else "prefill" if "prefill" in args.phases else "decode")
        if args.autotune_objective != "auto": tuning_objective = args.autotune_objective
        report["autotune_selection_objective"] = "forward_backward" if tuning_objective == "training" else tuning_objective
        report["phase_plan_contract"] = "One selected plan is reused across requested phases; only the stated objective is optimized."

        def options(name):
            result = dict(gemm="cublas", parallel_recurrence=True, cache_weights=False,
                        prewarm_weights=False, stage_weights=False, overlap=False,
                        allow_tf32=args.allow_tf32, matmul_precision=args.matmul_precision, recurrence="recurrent", wy_chunk_size=args.wy_chunk_size,
                        wy_precision=args.wy_precision, wy_core_precision=args.wy_core_precision, parallel_param_grads=args.parallel_param_grads,
                        parallel_shell=args.parallel_shell,
                        wy_tensor_backward=args.wy_tensor_backward, wy_tensor_boundary=args.wy_tensor_boundary,
                        wy_parallel_solve=args.wy_parallel_solve,
                        wy_value_tile=args.wy_value_tile, wy_tensor_warps=args.wy_tensor_warps,
                        param_grad_rows=args.param_grad_rows,
                        wy_min_tokens=args.wy_min_tokens, l2_fraction=args.l2_fraction,
                        l2_window_bytes=args.l2_window_bytes, l2_offset_bytes=args.l2_offset_bytes) | VARIANTS.get(name, {})
            result.update({key: value for key, value in selected_plans.get(name, {}).items() if key not in schedule_keys})
            if name == "oracle":
                result.update(allow_tf32=False, matmul_precision="fp32", recurrence="recurrent", wy_precision="fp32", wy_core_precision="bf16x6",
                              parallel_param_grads=False, parallel_shell=False, wy_tensor_backward=False,
                              wy_tensor_boundary=False, wy_parallel_solve=False, wy_value_tile=0, wy_tensor_warps=1, param_grad_rows=256)
            return result

        def scope(name, p):
            return nullcontext(None) if name == "fla" else WeightCacheSession(p, **options(name))

        def schedule(name, decode=False):
            result = dict(chunk_size=args.chunk_size, state_stride=args.state_stride, batch_tile=args.batch_tile,
                          window_size=args.window_size if name.startswith("native_window_") or name == "native_batch_serial" else 0)
            result.update({key: value for key, value in selected_plans.get(name, {}).items() if key in schedule_keys})
            if name in AUTOTUNED_ABLATIONS and tuning_objective == "decode" and not decode:
                # The singleton winner was not calibrated for prompt prefill.
                # Retain a finite prompt capacity, while keeping session/backend
                # options identical to the selected decode plan.
                result.update(chunk_size=args.chunk_size, window_size=args.window_size, state_stride=args.state_stride)
            if decode:
                result.update(chunk_size=1, window_size=1)
            return result

        def outer_window(name, decode=False):
            return schedule(name, decode)["window_size"]

        def run(name, session, x, p, s, decode=False):
            if name == "fla":
                return fla_loop(x, p, cfg, initial=s, mode="decode" if decode else "chunk", chunk_size=args.fla_chunk_size)
            if x.ndim == 3 and name in ("oracle", "native_batch_serial"):
                # Independent original full-module calls are the oracle and
                # explicitly labelled serial-batch performance control.
                outputs, states = [], []
                for sample in range(x.shape[0]):
                    y, final = native_forward(x[sample].contiguous(), p, cfg,
                        initial=s[:, sample].contiguous(), chunk_size=1 if decode else args.chunk_size,
                        window_size=outer_window(name,decode), state_stride=args.state_stride,
                        session=session, **options(name))
                    outputs.append(y); states.append(final)
                return torch.stack(outputs), torch.stack(states,dim=1)
            return native_forward(x, p, cfg, initial=s, session=session, **schedule(name, decode), **options(name))

        def metrics(actual, expected, label, gradient=False, fp64=False):
            atol, rtol = tolerances(args, gradient, fp64)
            return tensor_metrics(torch, actual, expected, atol, rtol, label=label)

        def collect(name, x, initial, dy, ds, need_grad):
            dtype = torch.float64 if name == "oracle" else storage_dtype
            state_dtype = torch.float64 if name == "oracle" else torch.float32
            xx, pp, ii = (value.detach().to(kind).clone().requires_grad_(need_grad)
                          for value,kind in ((x,dtype),(base_params,dtype),(initial,state_dtype)))
            with scope(name, pp) as session:
                with torch.set_grad_enabled(need_grad):
                    y, state = run(name, session, xx, pp, ii)
                    values = {"outputs": y.detach(), "cache": state.detach()}
                    if need_grad:
                        grads = torch.autograd.grad((y, state), (xx, pp, ii), (dy.to(dtype), ds.to(state_dtype)))
                        values.update(zip(("dx", "dparams", "dinitial"), (g.detach() for g in grads)))
            return values

        def collect_decode(name, prefix_cache, decode_x):
            dtype = torch.float64 if name == "oracle" else storage_dtype
            state_dtype = torch.float64 if name == "oracle" else torch.float32
            pp, state, tokens = (value.detach().to(kind).clone()
                                 for value,kind in ((base_params,dtype),(prefix_cache,state_dtype),(decode_x,dtype)))
            with scope(name, pp) as session, torch.no_grad():
                # Continue each implementation's OWN validated prefill cache.
                # Reuse the untimed prefix result; do not repeat the FP64 prefix.
                rows, states = [], []
                token_axis = 1 if tokens.ndim == 3 else 0
                for token in tokens.split(1, dim=token_axis):
                    y, state = run(name, session, token, pp, state, True)
                    rows.append(y.detach().clone()); states.append(state.detach().clone())
                return {"outputs": torch.cat(rows,dim=token_axis), "cache": torch.stack(states)}

        def comparisons(actual, expected, name, fp64=False, decode=False):
            return {key: metrics(value, expected[key], name+" "+("decode " if decode else "")+key,
                                 key in ("dx", "dparams", "dinitial"), fp64)
                    for key, value in actual.items()}

        def policy_comparisons(actual, baseline, oracle):
            return fla_comparable_results(torch, actual, baseline, oracle,
                {kind:dict(zip(('atol','rtol'),tolerances(args,gradient,True)))
                 for kind,gradient in (('forward',False),('gradient',True))},
                parameter_slices=parameter_gradient_slices(cfg), policy=args.accuracy_policy)

        for batch_size in args.batch_sizes:
            for length in args.lengths:
                xshape = (length,cfg.dim) if batch_size == 1 else (batch_size,length,cfg.dim)
                cshape = cache_shape(cfg) if batch_size == 1 else cache_shape(cfg,batch_size)
                x = torch.randn(xshape, device=device, generator=rng, dtype=storage_dtype)*.3
                initial = torch.zeros(cshape, device=device, dtype=torch.float32)
                dy = torch.randn(x.shape, device=device, generator=rng, dtype=storage_dtype)*.1
                ds = torch.randn(initial.shape, device=device, generator=rng, dtype=torch.float32)*.05
                decode_shape = (args.decode_steps,cfg.dim) if batch_size == 1 else (batch_size,args.decode_steps,cfg.dim)
                decode_x = torch.randn(decode_shape, device=device, generator=rng, dtype=storage_dtype)*.3
                token_axis = 0 if batch_size == 1 else 1
                train_check = any(p in args.phases for p in ("backward", "forward_backward"))
                selected_plans.clear()
                report["gpu_execution_attempted"] = True
                if any(name in AUTOTUNED_ABLATIONS for name in args.variants):
                    from .autotune import autotune
                    tune_start = time.perf_counter()
                    tuning = {"variant": "native_window_autotuned", "batch_size": batch_size, "length": length,
                              "objective": tuning_objective, "reused_for_phases": list(args.phases),
                              "fixed_plan_reused_across_phases": True, "status": "starting",
                              "cotangent_policy": "benchmark_same_dy_ds" if tuning_objective == "training" else "inference_no_cotangents"}
                    report["autotuning"].append(tuning)
                    tune_x, tune_initial = x, initial
                    try:
                        if tuning_objective == "decode":
                            # Build a representative prefix before opening any
                            # tuning session, and release its session ownership.
                            with scope("native_window_autotuned", base_params) as session, torch.no_grad():
                                prefix_output, tune_initial = run("native_window_autotuned", session, x, base_params, initial)
                                del prefix_output
                            tune_x = next(iter(decode_x.split(1, dim=token_axis))).contiguous()
                        plan = autotune(tune_x, base_params, cfg, tune_initial, phase=tuning_objective,
                                        cotangents=(dy, ds) if tuning_objective == "training" else None,
                                        base_options=options("native_window_autotuned") | schedule("native_window_autotuned", tuning_objective == "decode"),
                                        budget_bytes=None if args.autotune_budget_mib is None else int(args.autotune_budget_mib*2**20),
                                        max_candidates=args.autotune_max_candidates, warmup=args.autotune_warmup,
                                        repeats=args.autotune_repeats, cache_path=args.autotune_cache,
                                        allow_tensor_core=args.autotune_tensor_core, accuracy_policy=args.accuracy_policy,
                                        tune_overlap=False, fixed_window=args.autotune_fixed_window,
                                        finalist_count=args.autotune_finalists, finalist_rounds=args.autotune_finalist_rounds,
                                        finalist_repeats=args.autotune_finalist_repeats, min_improvement=args.autotune_min_improvement,
                                        fla_chunk_size=args.fla_chunk_size)
                        selected_plans.update(frozen_ablation_plans(plan.options))
                        tuning.update(status="selected", selected_options=selected_plans["native_window_autotuned"], calibration=plan.report,
                                      frozen_ablations={n:selected_plans[n] for n in args.variants if n in AUTOTUNED_ABLATIONS},
                                      overlap_calibrated=False, fixed_window=args.autotune_fixed_window,
                                      calibration_tokens=tune_x.shape[-2], prompt_prefill_window=args.window_size if tuning_objective == "decode" else None)
                        del plan
                    except Exception as exc:
                        tuning.update(status="failed", error=str(exc), calibration=getattr(exc, "report", None))
                        raise
                    finally:
                        tuning["startup_wall_ms"] = (time.perf_counter()-tune_start)*1e3
                        del tune_x, tune_initial
                    write_report(args.report, report)
                preflight_start = time.perf_counter()
                oracle_start = time.perf_counter()
                oracle = collect("oracle", x, initial, dy, ds, train_check)
                oracle_decode = collect_decode("oracle", oracle["cache"], decode_x) if "decode" in args.phases else None
                torch.cuda.synchronize()
                oracle_ms = (time.perf_counter()-oracle_start)*1e3
                reference = collect("fla", x, initial, dy, ds, train_check)
                reference_decode = collect_decode("fla", reference["cache"], decode_x) if oracle_decode is not None else None
                fla_fp64 = comparisons(reference, oracle, "fla", True)
                fla_decode_fp64 = comparisons(reference_decode, oracle_decode, "fla", True, True) if oracle_decode is not None else {}
                baseline_metrics = list(fla_fp64.values())+list(fla_decode_fp64.values())
                baseline_valid = all(m["valid"] for m in baseline_metrics)
                baseline_passed = baseline_valid and all(m["passed"] for m in baseline_metrics)
                report["gpu_executed"] = True
                report["oracle_checks"].append({"batch_size": batch_size, "length": length, "oracle_wall_ms": oracle_ms,
                    "fla_vs_fp64": fla_fp64, "fla_decode_vs_fp64": fla_decode_fp64,
                    "baseline_accuracy_passed": baseline_passed, "baseline_valid": baseline_valid})
                accuracy_rows = {}
                for name in names:
                    checked = reference if name == "fla" else collect(name, x, initial, dy, ds, train_check)
                    peer = comparisons(checked, reference, name)
                    precise = fla_fp64 if name == "fla" else comparisons(checked, oracle, name, True)
                    accuracy = {"variant": name, "batch_size": batch_size, "length": length, "outputs": peer["outputs"],
                                "cache": peer["cache"], "vs_official_fla": peer, "vs_fp64": precise,
                                "baseline_accuracy_passed": baseline_passed}
                    if name in AUTOTUNED_ABLATIONS:
                        accuracy.update(native_options=options(name), native_schedule=schedule(name), tuning_objective=tuning_objective)
                    if train_check:
                        accuracy["gradients"] = {key: peer[key] for key in ("dx", "dparams", "dinitial")}
                    flat_peer, flat_precise = dict(peer), dict(precise)
                    policy_metrics = (policy_comparisons(checked, reference, oracle)
                                      if args.accuracy_policy in ('fla_comparable','fla_distribution') and name != 'fla' else {})
                    flat_policy = dict(policy_metrics)
                    if policy_metrics: accuracy[args.accuracy_policy] = policy_metrics
                    if oracle_decode is not None:
                        decoded = reference_decode if name == "fla" else collect_decode(name, checked["cache"], decode_x)
                        decode_peer = comparisons(decoded, reference_decode, name, decode=True)
                        decode_precise = fla_decode_fp64 if name == "fla" else comparisons(decoded, oracle_decode, name, True, True)
                        accuracy["decode"] = {"vs_official_fla": decode_peer, "vs_fp64": decode_precise}
                        accuracy["decode_checked_tokens"] = args.decode_steps
                        flat_peer.update({"decode_"+key: value for key,value in decode_peer.items()})
                        flat_precise.update({"decode_"+key: value for key,value in decode_precise.items()})
                        if args.accuracy_policy in ('fla_comparable','fla_distribution') and name != 'fla':
                            decode_policy = policy_comparisons(decoded, reference_decode, oracle_decode)
                            accuracy['decode'][args.accuracy_policy] = decode_policy
                            flat_policy.update({'decode_'+key:value for key,value in decode_policy.items()})
                        del decoded
                    del checked
                    if name == "fla":
                        accuracy.update(passed=baseline_passed, valid=baseline_valid,
                                        timing_allowed=baseline_valid, native_accuracy_passed=None,
                                        fla_agreement_passed=True,
                                        status="baseline_passed" if baseline_passed else "baseline_accuracy_failed")
                    else:
                        accuracy.update(classify_accuracy(flat_precise, flat_peer, gate=args.accuracy_gate))
                        accuracy["timing_allowed"] = accuracy["passed"]
                        if args.accuracy_policy in ('fla_comparable','fla_distribution'):
                            qualified = (accuracy['valid'] and bool(flat_policy) and
                                all(m['valid'] and m['passed'] for m in flat_policy.values()) and
                                (args.accuracy_gate != 'both' or accuracy['fla_agreement_passed']))
                            accuracy.update(strict_gate_passed=accuracy['passed'],
                                passed=qualified, timing_allowed=qualified, policy_accuracy_passed=qualified,
                                status=args.accuracy_policy+('_passed' if qualified else '_failed'))
                    accuracy['accuracy_policy'] = args.accuracy_policy
                    accuracy_rows[name] = accuracy
                    report["accuracy_preflight"].append(accuracy)
                    write_report(args.report, report)
                # Only scalar diagnostics survive preflight. In particular the FP64
                # output/cache/gradient tensors must not inflate any timing peak.
                del oracle, oracle_decode, reference, reference_decode
                torch.cuda.synchronize()
                report["oracle_checks"][-1]["preflight_wall_ms"] = (time.perf_counter()-preflight_start)*1e3
                failed = [name for name,row in accuracy_rows.items() if not row["timing_allowed"]]
                if failed:
                    report.setdefault("failed_preflight_cases",[]).append(dict(batch_size=batch_size,length=length,variants=failed))
                    report["failed_preflight_variants"] = failed
                    write_report(args.report, report)
                    if not args.diagnostic_timing:
                        raise AssertionError("Accuracy gate rejected timing for B=%d N=%d: %s. Full per-tensor diagnostics are in accuracy_preflight." % (batch_size, length, ", ".join(failed)))
                for name in names:
                    accuracy = accuracy_rows[name]
                    if not accuracy["valid"]:
                        report.setdefault("skipped_nonfinite",[]).append(dict(variant=name,batch_size=batch_size,length=length))
                        continue
                    if not accuracy["fla_agreement_passed"]:
                        print("FLA_MISMATCH %s B=%d N=%d: selected accuracy gate %s; FLA agreement remains failed in report." %
                              (name,batch_size,length,"passed" if accuracy["passed"] else "failed (diagnostic only)"), flush=True)
                    if name == "fla" and not baseline_passed:
                        print("DIAGNOSTIC FLA B=%d N=%d: baseline failed FP64 budget; no strict accuracy-qualified speedup will be reported." % (batch_size,length), flush=True)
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
                                    prompt_output, prompt_cache = run(name, session, xx, pp, ii)
                                    del prompt_output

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
                                        for token in decode_x.split(1,dim=token_axis):
                                            y, state = run(name, session, token, pp, state, True)
                                        return y, state
                                return inference

                            call = prepare(); result = call(); torch.cuda.synchronize()
                            setup_ms = (time.perf_counter()-setup_start)*1e3
                            del result, call
                            for _ in range(args.warmup):
                                call = prepare(); result = call(); torch.cuda.synchronize(); del result, call
                            wall, event, peaks, increments, resident = [], [], [], [], []
                            steady_counter_samples = []
                            for _ in range(args.repeats):
                                call = prepare()
                                torch.cuda.synchronize()
                                allocated = torch.cuda.memory_allocated(); resident.append(allocated)
                                torch.cuda.reset_peak_memory_stats()
                                before_stats = session.stats() if session is not None else {}
                                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                began = time.perf_counter(); start.record()
                                result = call()
                                end.record(); torch.cuda.synchronize()
                                wall.append((time.perf_counter()-began)*1e3); event.append(start.elapsed_time(end))
                                after_stats = session.stats() if session is not None else {}
                                steady_counter_samples.append({key:after_stats[key]-value for key,value in before_stats.items()
                                    if type(value) is int and type(after_stats.get(key)) is int and
                                    (key.endswith("_calls") or key.endswith("_payload_bytes"))})
                                peak = torch.cuda.max_memory_allocated(); peaks.append(peak); increments.append(max(0, peak-allocated))
                                del result, call
                            stats = session.stats() if session is not None else None
                        median = statistics.median(wall)
                        tokens = batch_size*(args.decode_steps if phase == "decode" else length)
                        row = {"variant": name, "phase": phase, "dtype": args.dtype, "state_dtype": "float32", "matmul_precision": args.matmul_precision if name!="fla" else "official", "batch_size": batch_size, "length": length,
                               "batch_tile": schedule(name, phase == "decode")["batch_tile"],
                               "effective_batch_tile": None if name == "fla" else (1 if name == "native_batch_serial" else min(batch_size,schedule(name, phase == "decode")["batch_tile"] or batch_size)),
                               "total_tokens": tokens,
                               "decode_step_ms": median/args.decode_steps if phase == "decode" else None,
                               "setup_and_first_call_ms": setup_ms,
                               "host_ms_median": median, "host_ms_p10": percentile(wall, .1),
                               "host_ms_p90": percentile(wall, .9), "event_ms_median": statistics.median(event),
                               "tokens_per_second": tokens*1000/median, "ms_per_token": median/tokens,
                               "peak_torch_allocated_bytes": max(peaks), "incremental_torch_peak_bytes": max(increments),
                               "baseline_torch_allocated_bytes": max(resident), "session_stats": stats,
                               "steady_counter_samples": steady_counter_samples,
                               "counter_scope": "per timed call only; logical payload is not measured DRAM; backward preparation excluded",
                               "samples_host_ms": wall, "samples_event_ms": event,
                               "native_options": options(name) if name != "fla" else None,
                               "native_schedule": schedule(name, phase == "decode") if name != "fla" else None,
                               "native_prompt_schedule": schedule(name, False) if name != "fla" else None,
                               "autotuning_objective": tuning_objective if name in AUTOTUNED_ABLATIONS else None,
                               "native_execution": native_execution_metadata(args.dtype, options(name), stats) if name != "fla" else None,
                               "accuracy_gate": args.accuracy_gate, "accuracy_policy": args.accuracy_policy,
                               "accuracy_passed": accuracy["passed"],
                               "policy_accuracy_passed": accuracy.get("policy_accuracy_passed"),
                               "baseline_valid": baseline_valid,
                               "native_accuracy_passed": accuracy["native_accuracy_passed"],
                               "fla_agreement_passed": accuracy["fla_agreement_passed"],
                               "baseline_accuracy_passed": baseline_passed,
                               "timing_classification": ("diagnostic_accuracy_failed" if not accuracy["timing_allowed"] else
                                   args.accuracy_policy+"_qualified" if accuracy.get("policy_accuracy_passed") else
                                   "accuracy_qualified" if baseline_passed else "diagnostic_baseline_accuracy_failed"),
                               "effective_window": None if name == "fla" else (outer_window(name,phase == "decode") or schedule(name,phase == "decode")["chunk_size"]),
                               "fla_chunk_size": args.fla_chunk_size if name == "fla" and phase != "decode" else None,
                               "wy_chunk_size": options(name)["wy_chunk_size"] if name.startswith("native_window_") else None}
                        report["results"].append(row)
                        update_comparisons(report)
                        print("%s %s B=%d N=%d: %.4f ms [%s]" % (name, phase, batch_size, length, median, row["configuration_label"]), flush=True)
                        write_report(args.report, report)
                        del xx, pp, ii, prompt_cache
        update_comparisons(report)
        report["native_accuracy_passed"] = all(r["native_accuracy_passed"] is not False for r in report["accuracy_preflight"])
        report["fla_agreement_passed"] = all(r["fla_agreement_passed"] for r in report["accuracy_preflight"])
        report["baseline_accuracy_passed"] = all(r["baseline_accuracy_passed"] for r in report["oracle_checks"])
        report["status"] = ("passed_with_fla_mismatch" if not report["fla_agreement_passed"] or not report["baseline_accuracy_passed"] else "passed")
        if args.accuracy_policy in ('fla_comparable','fla_distribution'):
            report['policy_accuracy_passed'] = all(r.get('policy_accuracy_passed',True) for r in report['accuracy_preflight'])
            report['status'] = args.accuracy_policy+'_passed'
        if report.get("failed_preflight_cases"):
            report["status"] = "diagnostic_accuracy_failed"
        write_report(args.report, report)
        return 1 if report.get("failed_preflight_cases") else 0
    except Exception as exc:
        report.update(status="failed", error=str(exc), traceback=traceback.format_exc())
        write_report(args.report, report)
        print(report["traceback"], file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
