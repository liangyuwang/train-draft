# CPU binding schedule check

Run with the installed C++17 compiler; no PyTorch, CUDA or new packages are needed:

```sh
python3 tests/check_binding_schedule.py
```

The test extracts `forward_typed` and `backward_typed` directly from the current
PyTorch binding and compiles them with small host tensor views and the CPU
backend. The adapter contains no duplicate schedule implementation. It compares
training output, final cache, input/weight/initial-cache gradients, and inference
output/cache against the standalone recurrent CPU runtime. The recurrent path
requires exact equality; WY and automatic dispatch use explicit FP64 tolerances
(atol 2e-10, rtol 2e-9) because their reduction order differs. Cases cover zero tokens,
one-token decode, partial chunks, multiple loops, sparse replay, convolution
history, optional prefetch branches and workspace reuse after backward. It also covers
multiple WY microchunks inside each finite window, partial windows, all three
recurrence policies, and an automatic-dispatch tail that needs MORE scratch than
the full WY window. The test extracts and executes the Python option/schedule
helpers too, without importing PyTorch.

AddressSanitizer and UndefinedBehaviorSanitizer are enabled by default. If the
existing compiler lacks those runtimes, use `--no-sanitize`; the script never
installs a compiler or runtime. Set `CXX` to select an existing compiler.

This is a CPU schedule and memory-indexing check. It does **not** compile the
PyTorch extension or verify CUDA stream/event ordering, PyTorch allocator
lifetimes, cuBLAS, GPU numerical accuracy/performance, or cache residency. The
GPU tests under `shared_gdn_cuda/torch/` remain required on the target machine.

## CUDA WY body simulation

```sh
python3 tests/check_wy_cuda_schedule.py
```

This separately extracts the actual WY CUDA local-stage dispatcher and forward/
reverse boundary kernel bodies. A host adapter executes their jobs and barrier
phases, comparing FP32 and FP64 results to the independently invoked WY math
functions. It covers partial chunks, zero/weak decay, value tails, several value
tiles and grid-stride execution under ASan/UBSan. It does not compile CUDA or
simulate GPU memory ordering, warp scheduling, rounding or performance.

## Accuracy diagnostics and benchmark preflight

```sh
python3 tests/check_accuracy_metrics.py
python3 tests/check_benchmark_accuracy.py
```

These standard-library tests check actual diagnostic arithmetic, separate FP64
accuracy/FLA agreement gates, CLI validation and benchmark control flow. They
include a 2048-element tolerance tail, near-zero references, independent forward
and gradient budgets, invalid values, and true native failures. The adapters
exercise report/branch behavior only; they do not validate GPU accuracy or speed.

## Native batch and CUDA recurrent indexing

```sh
bash shared_gdn_cuda/build.sh batch-check
python3 tests/check_batch_binding_schedule.py
```

The batch math suite compares one native batch call to independent single-sample
calls, including nonzero recurrent/conv histories, full VJP, summed shared dW,
WY/recurrent dispatch, pitched row transfers and finite differences. The batch
binding test extracts the actual batched forward/backward scheduling functions;
it covers empty/singleton inputs, B=16/33 decode, batch groups, window tails,
sparse replay and overlap branches with independent CPU samples as reference.
The combined CUDA body test (`check_wy_cuda_schedule.py`) extracts actual
recurrent/WY forward/backward kernels and the pitched-copy fallback; it simulates
threads/barriers on the host and covers batched grids.
These remain host indexing/arithmetic tests, not CUDA execution or stream tests.

The benchmark control-flow adapter now checks multi-B sweeps, actual batched
FLA/native calls versus the explicitly serial control, per-sample FP64 oracle,
non-retained FP64 tensors and correct aggregate token/step timing units. No
GPU speed or accuracy is inferred from synthetic control-flow outputs.

## Mixed precision without a GPU

```sh
bash shared_gdn_cuda/build.sh mixed-check
python3 tests/check_mixed_binding_schedule.py
python3 tests/check_mixed_gemm_schedule.py
python3 tests/check_fla_precision_contract.py
```

`mixed-check` verifies BF16 round-to-nearest-even encoding, independent sample
execution, FP32 cache/adjoints/shared dW, chunk continuation and an independent
state-transition VJP. It does not finite-difference discontinuous BF16 casts.
The mixed binding check extracts the actual BF16/FP32 schedule and uses typed
host buffers to check two-byte hidden tape versus four-byte cache/dW, batch
tiling, replay, decode and gradient accumulation. The GEMM helper check extracts
the actual CUDA helper code, replacing launch syntax and cuBLAS calls with host
adapters. It checks dtype/compute arguments, strides, rounding boundaries and
scratch guards, including odd matrix shapes. It does not emulate hardware TF32,
cuBLAS algorithm choice, CUDA events, Tensor Cores or GPU performance.

FLA contract checks validate dispatch and metadata only; real official FLA
BF16 accuracy and timing require `torch.test_mixed_precision` and `benchmark`
on the GPU. Existing FP32 budgets remain unchanged. The new BF16 engineering
budgets and the native/FLA internal rounding differences are explicit in reports.

## Startup autotuning and explicit kernel configurations

```sh
python3 tests/check_autotune.py
python3 tests/check_binding_schedule.py
python3 tests/check_benchmark_accuracy.py
python3 tests/check_wy_tensor_schedule.py
python3 tests/check_parameter_reduce.py
python3 tests/check_optimization_dispatch.py
```

The autotune test executes the real search/cache controller with deterministic
host measurements. It verifies rejection of accuracy/capacity failures, strict
SIMT fallback, joint C64/warp exploration even when C32 loses, unchanged
precision policies, corrupt/stale cache handling and immutable plan options.
It does not simulate GPU performance. Binding tests also execute actual option
parsers/session comparisons/workspace queries and model plan installation.

The WMMA host adapter extracts both one-warp and 2/4-warp CUDA kernel bodies,
with logical-warp threads and real host CTA barriers. It verifies shared A
decomposition counts, partial columns/K tails, batches and exceptional-operand
fallback. This is not nvcc compilation, GPU racecheck or hardware MMA rounding.
Parameter reduction/dispatch tests include all 128/256/512 row tile choices.

On the real GPU, force the same tile options through existing FP64/strict/FLA
suites without changing tolerances:

```sh
python -m shared_gdn_cuda.torch.test_autotune --report reports/autotune_contract.json
python -m shared_gdn_cuda.torch.test_wy --wy-precision bf16x6 \
    --wy-tensor-warps 4 --wy-value-tile 8 --param-grad-rows 128
python -m shared_gdn_cuda.torch.test_mixed_precision --wy-precision bf16x6 \
    --wy-tensor-warps 4 --wy-value-tile 8 --param-grad-rows 128
```

Repeat the manual configuration checks for the selected tuning winner and any
other variant to be deployed. The oracle/strict control retain default tiles
and serial nonmatrix reduction. Benchmark `native_window_autotuned` runs its
selected configuration through the existing official FLA/FP64 preflight before
steady timing; failed numeric gates remain failures.

## Cooperative shell and loss-aligned tuning

`python3 tests/check_shell_schedule.py` executes the actual new CUDA phase
bodies through a host warp/shuffle adapter, comparing isolated phases and full
forward/VJP results with original FP32/BF16 and FP64 paths. Odd feature widths,
batches, full CTA mapping and workspace boundaries run with ASAN/UBSAN. It is
not a substitute for nvcc, GPU shuffle/race checks or actual speed measurements.

Use `--parallel-shell` on test_wy/test_mixed_precision to force GPU coverage;
strict/oracle controls remain off. The startup policy tests cover dtype-specific
budgets without changing numbers, joint tile/batch exploration, late batch
revisits, memory-gated checkpoint stride1 and detailed reference failures.
Benchmark tests verify that provided dy/ds are the exact same VJP cotangents
used by calibration, preflight and timed native/FLA backward. No probe is
rescaled after failure. The generic API retains its original unit probes.

## Independent WY core Tensor Core kernels (ABI 9)

```sh
bash shared_gdn_cuda/build.sh wy-backward-tensor-check
python3 tests/check_wy_backward_tensor_schedule.py --with-boundary
python3 tests/check_wy_boundary_tensor.py
python3 tests/check_wy_cuda_schedule.py
```

The new backward adapter executes the actual fused three-product WMMA kernels
with host scalar fragments and CTA barriers for 1/2/4 warps. It covers batch/grid
strides, K/V/tail padding, provisional dk ownership, dead-W reuse, FP32 epilogues
and exceptional-operand fallback. The boundary adapter executes actual causal
chunk loops and six compensated contractions with shared live FP32 state.
The existing WY CUDA-body adapter now also executes the real cooperative solve
using lane shuffles and per-warp barriers, under its original roundoff budget.
These checks test indexing, equations and host synchronization; they do not
compile CUDA or emulate hardware MMA rounding, GPU races, occupancy or speed.

GPU: rebuild ABI 10, then run `python -m shared_gdn_cuda.torch.test_wy_core`.
It separately validates independent/combined routes against same-input FP64
recurrence and strict WY, including full VJP, prefill, decode exclusion, batch,
odd tails and N=8193 windows. Original accuracy budgets are used, with no CLI
tolerance override. Official FLA comparisons remain in `test_wy`,
`test_mixed_precision` and `benchmark`; add the independent core flags or use
the explicit benchmark variants documented in the root README.

## Direct BF16 throughput and explicit FLA-relative policy (ABI 10)

The original strict thresholds remain unchanged. Direct operand rounding is a
separate mode; host tests compare it against independent BF16-rounded dot
arithmetic while keeping FP32 state and reductions. These adapters are not
NVCC compilation or a model of hardware Tensor Core reduction order.

```bash
python3 tests/check_wy_precision_dispatch.py
python3 tests/check_wy_tensor_schedule.py
python3 tests/check_wy_boundary_tensor.py
python3 tests/check_wy_backward_tensor_schedule.py --with-boundary
python3 tests/check_accuracy_metrics.py
python3 tests/check_autotune.py
python3 tests/check_benchmark_accuracy.py
python3 tests/check_decode_vjp_contract.py
```

On the GPU rebuild ABI 10 and run:

```bash
python -m shared_gdn_cuda.torch.test_wy_core --dtype bfloat16 \
  --precision direct --accuracy-policy fla_comparable \
  --report reports/wy_direct_bf16_accuracy.json
```

This exercises independent stages and combinations, 1/2/4 warps, odd/tail
shapes, batch, long windows, output/cache/full VJP, and prefill→decode. Official
FLA fused recurrent decode is inference only; FLA training VJPs use chunk.
Strict diagnostics remain in the new-policy report. Per-element FLA envelopes
and per-parameter RMSE prevent a global relative-L2 score hiding local errors.
Failure is not converted to a pass or an increased tolerance.


## Activation IO, frozen A/B plans and staged size experiments

```bash
bash shared_gdn_cuda/build.sh activation-io-check
python3 tests/check_activation_io.py
python3 tests/check_binding_schedule.py
python3 tests/check_batch_binding_schedule.py
python3 tests/check_mixed_binding_schedule.py
python3 tests/check_autotune.py
python3 tests/check_benchmark_accuracy.py
python3 tests/check_experiment_matrix.py
python3 tests/check_native_traffic.py
```

These check real binding bodies, deferred copy lifetimes, capacity planning,
accuracy/measurement gates and synthetic profiler schemas on the host. They
cannot validate CUDA execution, actual copy overlap or hardware traffic.
The new native activation routing requires rebuilding the extension even though
the public binding ABI remains 10. Run `test_activation_io` on the GPU before
[the staged matrix](../shared_gdn_cuda/torch/EXPERIMENT_MATRIX.md).
[Profiler replay](../shared_gdn_cuda/torch/NATIVE_PROFILE.md) uses the measured
FLA/native row, with source/runtime checks and separate uninstrumented timings.


## 分布精度、梯度诊断与稳定调优

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tests/check_accuracy_metrics.py
PYTHONDONTWRITEBYTECODE=1 python3 tests/check_gradient_diagnostics.py
PYTHONDONTWRITEBYTECODE=1 python3 tests/check_autotune.py
PYTHONDONTWRITEBYTECODE=1 python3 tests/check_benchmark_accuracy.py
PYTHONDONTWRITEBYTECODE=1 python3 tests/check_experiment_matrix.py
PYTHONDONTWRITEBYTECODE=1 python3 tests/check_native_traffic.py
```

新 `fla_distribution` 是显式独立政策，旧 strict 与逐元素政策不变。测试覆盖误差位置交叉、分布/极值恶化、具名参数组、非有限值、报告资格隔离。梯度诊断验证原始扩展 API/布局与最终 cast 合同接线；没有用 fake tensor 验证真实 GPU 舍入。

Autotune 测试使用可控噪声和轮次顺序验证 finalist 复测、成对比较、预算及精度失效；固定矩阵和 profiler 测试验证单开关匹配、source/hash、缺失工具和诊断标签。所有这些都是 host 控制流/算术测试，不是真实 GPU 性能、显存、overlap 或 DRAM/L2 测量。
