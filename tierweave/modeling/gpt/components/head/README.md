# Vocabulary head

This directory implements the `head` slot in the
[component registry](../README.md).

| File | Entry and responsibility |
| --- | --- |
| [linear.py](linear.py) | `linear_head`, `flashinfer_{fp8,nvfp4}_head` and corresponding `_quantized_head` factories: bias-free projections from hidden states to vocabulary logits |
| [__init__.py](__init__.py) | Factory export |

Floating-weight factories create an independent complete direct weight; model
composition may explicitly tie it to the token embedding table. Forward returns logits; the caller
owns loss and
sampling. A fused projection/loss implementation needs an explicit computation
and training boundary rather than silently changing this factory's output.

Select `use_components(head="flashinfer_fp8")` or `"flashinfer_nvfp4"` for
prefill/decode projections with unchanged FP16/BF16 input, weight and output
contracts. The shared prepared-linear helper requests an inference-bound kernel.
Backend alignment and output cropping keep the logical vocabulary and checkpoint
shape unchanged. A tied embedding table remains in the original dtype; only the
head GEMM uses the derived low-precision copy. See the
[backend guide](../../../../../docs/component_backends.md#flashinfer-low-precision-projections)
for native requirements and resource ownership.

`flashinfer_fp8_quantized` and `flashinfer_nvfp4_quantized` instead declare
physical payload/scale parameter slots with the
[shared encoding conventions](../README.md). Hidden width must be divisible by
128; physical vocabulary rows are padded to 128 and returned logits retain the
logical vocabulary width. `output_dtype` selects FP16/BF16 logits (default BF16).
`input_dtype` independently selects FP16/BF16 or the encoded payload dtype. An
encoded call supplies `input_scale`, plus `input_global_scale` for packed NVFP4.
These physical weight slots cannot be tied to the ordinary floating embedding
table, and the default GPT does not automatically encode activations.

Read the registration for supported modes and precision combinations. See
[GPT composition](../../../../../docs/gpt.md) for model wiring and
[parameter layouts](../../../../../docs/parameter_layouts.md) for storage contracts.

The baseline `linear` head accepts a call-scoped prepared computation through
the existing component-kernel binding. Without a binding its mathematics and
training gradients remain ordinary PyTorch Linear; ordinary `torch.compile`
keeps that same mathematical path. Inference can prepare explicit vocabulary
projection shapes through `gpt_adapter(head_graph_shapes=...)`. Capturing this
projection leaves Attention, cache transactions and sampling with their current
owners. See [native graph execution](../../../../../docs/native_graphs.md) for
preparation, fallback, memory accounting and the initial scope.
