# Benchmark backends

[torch.py](torch.py) validates device names without loading Torch. An explicit
trial resolves the target, binds completion and isolates module initialization.
CUDA event timing and allocator observations require a resolved accelerator.
CPU trials do not query CUDA.

Keep hardware calls and device checks here. The [runner](../runner.py) owns
sample order and comparison policy. Workload owners supply inputs, reference
semantics and metrics. See the [CUDA dependency map](../../../docs/cuda_dependencies.md).
