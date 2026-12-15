# RMS normalization

This directory implements the `norm` slot in the
[component registry](../README.md). The mathematical family is
`x * rsqrt(mean(x^2, last_dim) + eps) * weight`, without centering or bias.

| File | Entries and responsibility |
| --- | --- |
| [rms.py](rms.py) | `rms_norm` reference, `torch_rms_norm` native PyTorch implementation and `liger_rms_norm` external kernel adapter |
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

Filter registrations by `rms_norm.v1` and bind the local precision contract
for the required mode. Use matching inputs and scale. Training also requires
the same upstream gradient. See the [RMSNorm comparison guide](../../../../../docs/benchmarking.md#compare-rmsnorm-implementations)
for output and gradient checks.
