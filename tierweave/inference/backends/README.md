# Inference backends

These adapters prepare tensor cache views and external kernel resources for
[inference](../README.md). Request admission, page assignments and valid lengths
remain in the cache owner; model computation consumes the small
[shared state protocol](../../core/model_state.py). Device selection, memory
pools and completion reuse [runtime backends](../../runtime/backends/README.md).

| Source | Responsibility |
| --- | --- |
| [torch.py](torch.py) | Runtime-backed KV storage, per-call tensor geometry, mutation guards and paged computation views |
| [flashinfer.py](flashinfer.py) | Prepared optional FlashInfer workspace, wrappers and paged attention execution |
| [low_precision.py](low_precision.py) | `FlashInferLinearBackend`: internal FP8/NVFP4 projections, version-bound derived weights and native capability checks |
| [moe.py](moe.py) | `FlashInferMoEBackend`: local FP8/NVFP4 fused SwiGLU expert computation, prepared expert weights/scales and native capability checks |
| [__init__.py](__init__.py) | Inert package entry |

Backend constructors own resource options, defaults and validation. The
[GPT adapter](../adapters/gpt.py) forwards its copied `backend_options` mapping
directly to the selected constructor; attention components carry no workspace
budget. FlashInfer's `workspace_bytes` defaults to 32 MiB for each of its prefill
and decode workspaces, shared by compatible layers in one prepared adapter.

Attention, FFN and head low-precision projections keep FP16/BF16 input, original
weight and output boundaries. Their shared backend owns internal alignment,
conversion/GEMMs and one derived weight copy per prepared projection, including
padding in `nbytes` after first use. FlashInfer's
per-stream GEMM workspaces remain library-owned overhead and are not released by
adapter close. See the [capability guide](../../../docs/component_backends.md#flashinfer-low-precision-projections)
for the exact admitted release/hardware and the
[inference lifecycle](../../../docs/inference_design.md#internal-low-precision-computation)
for cache identity, invalidation, bounds and retained references.

The [fused MoE backend](../../../docs/component_backends.md#flashinfer-low-precision-moe)
uses BF16 boundaries and prepares one quantized expert group per weight version.
Its `nbytes` deduplicates retained weight/scale storage. Routing and activation
preparation remain per-call; native temporary workspace and JIT resources belong
to the library. No persistent runner retains current router IDs or gates. This
local backend does not provide distributed inference communication.

Prepare metadata once per invocation on its execution lane. Persistent backend
resources have explicit ownership and byte accounting; retired views do not
retain page tensors. Follow the [development guide](../../../docs/development/README.md)
and [inference contract](../../../docs/inference_design.md) when adding a backend.
