# Vocabulary head

This directory implements the `head` slot in the
[component registry](../README.md).

| File | Entry and responsibility |
| --- | --- |
| [linear.py](linear.py) | `linear_head`, `flashinfer_fp8_head`, `flashinfer_nvfp4_head`: bias-free projections from hidden states to vocabulary logits |
| [__init__.py](__init__.py) | Factory export |

Factories create an independent complete direct weight; model composition may
explicitly tie it to the token embedding table. Forward returns logits; the caller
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

Read the registration for supported modes and precision combinations. See
[GPT composition](../../../../../docs/gpt.md) for model wiring and
[parameter layouts](../../../../../docs/parameter_layouts.md) for storage contracts.
