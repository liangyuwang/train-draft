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
