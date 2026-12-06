# Prepared computation backends

These files adapt external kernels for model computation. They own native
device checks, quantization and physical operand layouts, without depending on
requests, KV pages, an inference engine or runtime device-operation objects.
Constructors take an explicit device; optional libraries load only when a
selected backend is constructed.

| Source | Responsibility |
| --- | --- |
| [flashinfer_linear.py](flashinfer_linear.py) | `FlashInferLinearBackend`: FP8/NVFP4 projections, encoded tensor/scale layouts and prepared weight copies |
| [flashinfer_moe.py](flashinfer_moe.py) | `FlashInferMoEBackend`: complete routed SwiGLU expert groups, native weight preparation and fused expert/combine calls |
| [__init__.py](__init__.py) | Inert backend package entry |

Code ownership and instance ownership are separate. The
[inference GPT adapter](../../inference/adapters/gpt.py) currently constructs
these backends, shares compatible instances, binds the current weight lease and
model version, counts `nbytes` and calls `close()` after runtime completion.
Model components consume call-scoped kernel bindings. They do not retain an
active request, weight lease or hidden backend instance. Other callers must
provide the same explicit ownership and completion guarantees.

Floating-source paths prepare one quantized weight copy. Prequantized paths
borrow native-ready payload/scale slots for the current call or retain only a
required native-layout conversion. Source references are weak and observable
tensor-version changes invalidate prepared storage. Current activations, routing
IDs and gates remain call-local. FlashInfer's temporary GEMM/MoE workspace and
JIT/tactic caches are separate library overhead.

The [MoE component](../gpt/components/ffn/moe.py) defines the router, selected-top-k
softmax and expert parameter schema. Its backend is separate from the projection
backend because complete expert groups have different packed weight/scale
layouts and preparation. Neither backend schedules requests or implements EP.
Their existing prefill/decode and precision declarations remain unchanged;
placing their source in modeling does not add training backward support.

Paged Attention differs: the
[inference FlashInfer backend](../../inference/backends/flashinfer.py) translates
current page tables, lengths and phase into native plans and manages their
workspace. That cache-specific adaptation stays with inference.
See the [capability guide](../../../docs/component_backends.md) for exact
library/hardware requirements and the
[resource lifecycle](../../../docs/inference_design.md#internal-low-precision-computation)
for binding, accounting and retirement.
