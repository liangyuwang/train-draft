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
