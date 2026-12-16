# Benchmark backends

[torch.py](torch.py) validates device names without loading Torch. An explicit
trial resolves the target, binds completion and isolates module initialization.
CUDA event timing and allocator observations require a resolved accelerator.
CPU trials do not query CUDA.

[torch_distributed.py](torch_distributed.py) borrows an initialized process
group. It resolves placement for control packets and validates the measurement
device under a rank vote. The [group runner](../groups.py) owns trial agreement,
validation and diagnostic selection. Callers keep ownership of the group.

Keep hardware calls and device checks here. The [runner](../runner.py) owns
sample order and comparison policy. Workload owners supply inputs, reference
semantics and metrics. See the [CUDA dependency map](../../../docs/cuda_dependencies.md).
