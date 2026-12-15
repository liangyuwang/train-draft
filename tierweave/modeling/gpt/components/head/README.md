# Vocabulary head

This directory implements the `head` slot in the
[component registry](../README.md).

| File | Entry and responsibility |
| --- | --- |
| [linear.py](linear.py) | `linear_head`, `flashinfer_{fp8,nvfp4}_head` and corresponding `_quantized_head` factories: bias-free projections from hidden states to vocabulary logits |
| [__init__.py](__init__.py) | Factory export |

## Tensor and parameter formats

`GPTComponents(head="linear")` selects operation `linear_head.v1`.
For batch size `B`, sequence length `T`, hidden size `H` and vocabulary size
`V`, the bias-free projection maps `[B, T, H]` to logits `[B, T, V]` via
`hidden @ weight.T`. The caller owns loss and sampling.

The following local state keys use `P = 128 * ceil(V / 128)` for padded
vocabulary rows. Prequantized heads require `H` divisible by 128.

| Storage | `weight` | `weight_scale` | `weight_global_scale` |
| --- | --- | --- | --- |
| Floating | `[V, H]` | — | — |
| FP8 quantized | E4M3 `[P, H]` | FP32 `[1]` | — |
| NVFP4 quantized | Packed uint8 `[P, H/2]` | E4M3 `[P, H/16]` | FP32 `[1]` |

The floating weight starts independent. Model composition can tie it to
[`token.weight`](../embedding/README.md#tensor-and-parameter-formats).
Prequantized slots cannot share that floating table.

## Compare vocabulary projections

The [declaration](linear.py) on `linear` defines `lm_head_training` for
workload `head.linear`. The `functional` reference multiplies the input
by the transposed weight. A separate CPU linear projection checks all
logits. Training also checks input and weight gradients. The default uses
FP32 `[B, T, H] = [2, 8, 64]` with `vocab_size=128`. Set `mode` to `prefill`
or single-token `decode` for forward only.

The measured projection has an independent floating weight. Tied-weight
updates, loss, sampling and adapter-prepared kernels have separate boundaries.

## Prepared projections

Select `use_components(head="flashinfer_fp8")` or `"flashinfer_nvfp4"` for
prefill/decode projections with unchanged FP16/BF16 input, weight and output
contracts. The shared prepared-linear helper requests an inference-bound kernel.
Backend alignment and output cropping keep the logical vocabulary and checkpoint
shape unchanged. A tied embedding table remains in the original dtype. Only the
head GEMM uses the derived low-precision copy. See the
[backend guide](../../../../../docs/component_backends.md#flashinfer-low-precision-projections)
for native requirements and resource ownership.

`flashinfer_fp8_quantized` and `flashinfer_nvfp4_quantized` crop logits to
`V` and use `output_dtype` (FP16 or BF16, default BF16). `input_dtype`
defaults to the output dtype. Floating inputs take no scales. For encoded
inputs, callers supply the payload and keyword arguments required by the
[projection backend](../../../backends/flashinfer_linear.py).

- FP8 uses E4M3 `[B, T, H]` and FP32 `input_scale` shaped `[1]`.
- NVFP4 uses packed uint8 `[B, T, H/2]`, E4M3 `input_scale` shaped
  `[B*T, H/16]` and FP32 `input_global_scale` shaped `[1]`.

Default GPT does not automatically encode activations.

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
