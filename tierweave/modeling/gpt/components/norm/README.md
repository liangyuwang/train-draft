# RMS normalization

This directory implements the `norm` slot in the
[component registry](../README.md). The mathematical family is
`x * rsqrt(mean(x^2, last_dim) + eps) * weight`, without centering or bias.

| File | Entries and responsibility |
| --- | --- |
| [rms.py](rms.py) | `rms_norm` reference, `torch_rms_norm` native PyTorch implementation and `liger_rms_norm` external kernel adapter |
| [__init__.py](__init__.py) | RMSNorm factory exports |

## Tensor and parameter formats

For GPT, call `module(hidden)` with floating activations `[B, T, H]`.
Each token is normalized independently over its last dimension
`H = config.hidden_size`. The output keeps the input shape.

| Entry | Format | Meaning |
| --- | --- | --- |
| `weight` | `[H]` | The only `state_dict` key, a direct scale vector shared across batch and token positions |
| `config.norm_eps` | Positive finite scalar | Added to the mean square before the reciprocal square root, outside the parameter state |

The parameter schema is `rms_norm.weight.v1` and the layout recipe is
`norm.rms.direct.v1`. These modules have no bias, communication or persistent
buffers. The reference computes the reduction and normalization in FP32,
casts the normalized activations back to the input dtype, then applies
`weight`. Backend reductions and casts can change rounding.

The registrations specify modes, precision combinations, dependencies and
backend constraints. The Liger adapter also validates local tensor requirements
through [shared helpers](../utils.py). See
[component backends](../../../../../docs/component_backends.md) and
[precision contracts](../../../../../docs/precision.md) for selection and binding.

## Compare RMSNorm implementations

The [built-in declaration](../README.md#declare-a-built-in-comparison) on
`rms_norm` defines `rms_norm_training` for workload `norm.rms`. Candidates
`torch_rms_norm` and `liger_rms_norm` inherit it through `rms_norm.v1`.
The Liger implementation requires matching input and weight dtypes on CUDA.

The manifest accepts `batch_size`, `sequence_length`, `hidden_size`, `dtype`
and `mode`. The default uses FP32 `[2, 8, 64]` in training. The input
factory uses `eps=1e-5`, configurable through `case(eps=...)` in Python.
`rms_norm_formula` supplies the independent reference equation.

Training compares output and gradients for `hidden` and `weight` using
the same upstream gradient. Prefill and decode compare forward outputs
only. Decode requires `sequence_length=1`. See the
[RMSNorm comparison guide](../../../../../docs/benchmarking.md#compare-rmsnorm-implementations).
