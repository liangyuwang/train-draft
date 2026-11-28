# CPU binding schedule check

Run with the installed C++17 compiler; no PyTorch, CUDA or new packages are needed:

```sh
python3 tests/check_binding_schedule.py
```

The test extracts `forward_typed` and `backward_typed` directly from the current
PyTorch binding and compiles them with small host tensor views and the CPU
backend. The adapter contains no duplicate schedule implementation. It compares
training output, final cache, input/weight/initial-cache gradients, and inference
output/cache exactly against the standalone CPU runtime. Cases cover zero tokens,
one-token decode, partial chunks, multiple loops, sparse replay, convolution
history, optional prefetch branches and workspace reuse after backward.

AddressSanitizer and UndefinedBehaviorSanitizer are enabled by default. If the
existing compiler lacks those runtimes, use `--no-sanitize`; the script never
installs a compiler or runtime. Set `CXX` to select an existing compiler.

This is a CPU schedule and memory-indexing check. It does **not** compile the
PyTorch extension or verify CUDA stream/event ordering, PyTorch allocator
lifetimes, cuBLAS, GPU numerical accuracy/performance, or cache residency. The
GPU tests under `shared_gdn_cuda/torch/` remain required on the target machine.
