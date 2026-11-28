# Explicit precision policies (ABI 10)

`strict` remains the default. Its FP32/BF16 FP64-oracle tolerances and strict
control comparison are unchanged. Direct BF16 kernels are additional candidates,
not an implicit replacement for compensated BF16x6.

`accuracy_policy="fla_comparable"` is an explicitly different contract for a
speed-first application willing to accept accuracy comparable to installed
**official FLA**. It requires real FLA; no fallback or package installation is
performed. Native and FLA use the same stored inputs, shared weights, initial
cache and output/state cotangents. The independent native recurrent FP64 oracle
promotes those exact stored values; it is not an independent model proof.

For each element, version 1 requires

```
abs(native - fp64) <= max(atol + rtol * abs(fp64), 1.10 * abs(fla - fp64))
```

The unchanged dtype-specific engineering budget supplies the absolute/relative
floor. FLA's error at one element cannot raise the allowance at another element.
Each tensor and each named parameter-gradient slice must also satisfy

```
RMSE(native - fp64) <= max(RMS(atol + rtol * abs(fp64)), 1.10 * RMSE(fla - fp64))
```

The fixed 1.10 factor defines "comparable" for this policy; it was not fitted to
a failing case. This is not a promise that every direct candidate qualifies.
Nonfinite data, incompatible shapes/devices or missing references fail closed.
Original strict native/FLA errors and pass/fail fields remain in the report.
Passing this policy does **not** turn a previous strict failure into a strict
pass. The benchmark retains `speedup_vs_fla` for the original strict gate and
reports `policy_speedup_vs_fla` separately for this new policy.

Autotune measures only candidates qualifying under the selected policy, then
chooses the fastest synchronized host median. It does not pay a required speed
penalty for extra precision. The 56-candidate default is a hard bounded search,
not an exhaustive optimum. Cached plans include policy version, budgets, device,
native build, FLA source/version/environment identity and are revalidated on the
current input. The same plan is fixed through forward, recompute and backward.
The FLA reference runs the whole batch, preserving BF16 leaf-gradient rounding;
its memory estimate and measured peak are reported against the calibration cap.
Decode uses official recurrent inference without requesting a decode VJP.

Example on a machine with the existing CUDA/PyTorch/FLA environment:

```bash
python3 -m shared_gdn_cuda.torch.benchmark \
  --dtype bfloat16 --matmul-precision bf16 \
  --accuracy-policy fla_comparable \
  --variants native_window_autotuned \
  --batch-sizes 1 8 --lengths 2048 8192 \
  --autotune-max-candidates 56 --warmup 5 --repeats 20 \
  --report reports/bf16_fla_comparable.json
```

No tolerance override is needed or implied. Direct A/B controls are
`native_window_wy_local_bf16`, `native_window_wy_grad_bf16`,
`native_window_wy_boundary_bf16`, `native_window_wy_core_bf16`, and
`native_window_wy_all_bf16`. Their compensated controls explicitly force
`wy_core_precision=bf16x6` even when a CLI core precision is supplied. Reported
launch counters confirm requested dispatch, not hardware utilization: MMA,
occupancy, spilling, bandwidth and speed must still be measured on the GPU.

Host suites exercise policy arithmetic, actual autotune/benchmark control flow,
reference phases/cotangents and cache invalidation. They do not validate CUDA,
FLA, GPU rounding or performance. This host has no installed torch/FLA/CUDA.
