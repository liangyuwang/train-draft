# RMS normalization

This directory implements the `norm` slot in the
[component registry](../README.md). The mathematical family is
`x * rsqrt(mean(x^2, last_dim) + eps) * weight`, without centering or bias.

| File | Entries and responsibility |
| --- | --- |
| [rms.py](rms.py) | `rms_norm` reference, `torch_rms_norm` native PyTorch implementation and `liger_rms_norm` external kernel adapter |
| [benchmark.json](benchmark.json) | Declare RMSNorm comparisons for the benchmark suite |
| [__init__.py](__init__.py) | RMSNorm factory exports |

Compare implementations with the same inputs, epsilon and scale parameters.
The reference explicitly reduces in FP32; other implementations retain their
declared arithmetic and casting behavior, so matching the formula does not imply
bitwise equality. These modules have no communication or persistent buffers.

The registrations specify modes, precision combinations, dependencies and
backend constraints. The Liger adapter also validates local tensor requirements
through [shared helpers](../utils.py). See
[component backends](../../../../../docs/component_backends.md) and
[precision contracts](../../../../../docs/precision.md) for selection and binding.

## Compare RMSNorm implementations

Run the [RMSNorm workload](../../../../../benchmarks/workloads/rms_norm.py)
directly from the repository root.

```python
from benchmarks.workloads.rms_norm import rms_norm_candidates, rms_norm_case
from tierweave.benchmarking import run_benchmark

case = rms_norm_case(shape=(2, 16, 128), eps=1e-5, dtype="float32", device="cpu", mode="training")
report = run_benchmark(case, rms_norm_candidates(), warmup=2, repeats=5)
for result in report.results:
    print(result.candidate, result.status, result.seconds, result.checks)
```

The case discovers registrations declaring `rms_norm.v1`. Each implementation
must accept the same scale-vector schema and declare a matching local precision
contract for the selected mode and device. All candidates get copies of the same
seeded input and scale. Training also uses a shared upstream gradient and checks
the output, input gradient and scale gradient against `rms_norm`. Its reference
reduction follows the implementation's FP32 convention. Override `rtol` and
`atol` to set experiment-specific acceptance bounds.

Training samples cover one forward and the two first-order gradients.
`prefill` and `decode` measure a single module forward with gradients disabled.
Shapes are `(batch, query, hidden)`, with query length one for decode. CUDA
samples synchronize the selected device at the timing boundaries. Run on an
idle target to limit interference. CPU-only runs report CUDA-only registrations
as inapplicable. The report includes the actual precision contract, device and
dependency versions. Peak allocator usage is unmeasured in this case.
