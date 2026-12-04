# Attention components

This directory implements the `attention` slot in the
[component registry](../README.md). Its two files represent different
mathematical families; equivalence comparisons stay within a family and use
matching configurations, weights and logical input layouts.

| File | Main entries and responsibility |
| --- | --- |
| [softmax.py](softmax.py) | `eager_attention`, `sdpa_attention`, FlashAttention factories, native CP/TP, official PyTorch TP/SP and Transformer Engine CP |
| [gated_delta.py](gated_delta.py) | `gated_delta_attention` reference recurrence and `fla_gated_delta_attention` chunk-kernel implementation |
| [__init__.py](__init__.py) | Public attention factories |

Softmax attention projects Q/K/V, applies causal attention and projects the
output. Parallel implementations declare parameter and activation layouts;
callers provide process groups and partition CP/SP inputs. Local FlashAttention
factories do not provide CP. Consult the file's implementation index and each
registration for the selected mode, precision and group requirements.

Gated DeltaNet uses its own recurrence, gates and per-head normalization. The
reference and FLA paths implement the same subset without short convolution;
each call starts with zero state. Neither attention family currently provides
incremental decoding with a persistent cache.

See [module parallelism](../../../../../docs/module_parallelism.md) for layout
and group ownership, [component backends](../../../../../docs/component_backends.md)
for implementation requirements, and [fused operations](../../../../../docs/fused_operations.md)
for complete forward/backward communication protocols.
