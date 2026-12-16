# Native computation backends

These files adapt external kernels for model computation. They own native
device checks, quantization and physical operand layouts, without depending on
requests, KV pages, an inference engine or runtime device-operation objects.
Calls receive explicit tensor, dimension, device and communication bindings as
needed; optional libraries load only when the selected implementation is prepared.
These implementations do not depend on GPT configuration or own execution policy.

| Source | Responsibility |
| --- | --- |
| [device.py](device.py) | Kernel placement and CUDA architecture by concrete ordinal and provider. A bounded process-local cache holds up to 128 static readings. Ambient device selection and current streams remain dynamic. |
| [flash_attention.py](flash_attention.py) | FlashAttention 2 and 4 native admission, packed QKV calls and result contracts |
| [fla.py](fla.py) | FLA chunk Gated DeltaNet binding, device requirements and output checks |
| [liger.py](liger.py) | Liger RMSNorm and SwiGLU kernels with native precision and layout checks |
| [flashinfer_linear.py](flashinfer_linear.py) | `FlashInferLinearBackend`: FP8/NVFP4 projections, encoded tensor/scale layouts and prepared weight copies |
| [flashinfer_moe.py](flashinfer_moe.py) | `FlashInferMoEBackend`: complete routed SwiGLU expert groups, native weight preparation and fused expert/combine calls |
| [transformer_engine.py](transformer_engine.py) | `TransformerEngineCPBackend`: TE CP core construction, precision/device guards and complete Attention calls with auxiliary-stream ordering |
| [local_moe.py](local_moe.py) | ScatterMoE and SonicMoE bindings for local experts. SonicMoE reads the current stream on each call. |
| [flash_comm.py](flash_comm.py) | Borrowed EP context checks and the fused FlashComm expert calls. Backward invokes the component's differentiable replay. |
| [deep_gemm.py](deep_gemm.py) | `DeepGEMMGroupedLinear`: BF16 grouped GEMMs, native alignment/contiguity and mathematical backward with FP32 reference weight gradients |
| [__init__.py](__init__.py) | Inert backend package entry |

Code ownership and instance ownership are separate. For FlashInfer, the
[inference GPT adapter](../../inference/adapters/gpt.py) admits implementations
and weight mappings; its [prepared computation backend](../../inference/backends/computation.py)
constructs these backends, shares compatible instances, binds the current weight lease and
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
layouts and preparation. `FlashInferMoEBackend.prepare_weight_group` encodes
one group of expert-major logical matrices for an open prequantized backend.
The component chooses the matrix order and assigns the returned tensors to its
checkpoint slots. Neither backend schedules requests or implements EP.
Their existing prefill/decode and precision declarations remain unchanged;
placing their source in modeling does not add training backward support.

FlashInfer Linear and MoE expose `operands(...)` and `calculate(*operands)`.
The former checks current source identities/versions and prepares native weight
layouts; the latter consumes only explicit tensor operands for activation
quantization and local computation. `borrowed_inputs` identifies the stable
read-only weight/scales, including shared scalar storage. Activation scales,
routing IDs, gates and optional bias remain current call inputs. Ordinary `run`
uses the same two methods. No graph or runtime object is owned by modeling.

Their inference-only component recipes declare `cuda_graph` for warmed,
preprepared mathematical bindings. The inference computation backend owns bounded
graph variants, weight-version binding, storage retention and retirement, under
the adapter's admitted contract. Native workspaces,
JIT and tuning caches remain external overhead. This declaration does not mark
Attention's request/KV operations or any EP communication capturable, and does
not allow weight preparation, autotuning or cache mutation inside capture.

The [TE Attention component](../gpt/components/attention/softmax.py) keeps QKV and
output parameters, the `core_attention` child, model composition and declared CP
layout. Its backend prepares and calls the native TE core without splitting TE's
internal compute/communication protocol. The
[training adapter](../../training/adapters/transformer_engine.py) still owns
invocation completion, retained resources and failure cleanup.

The [DeepEP/DeepGEMM MoE component](../gpt/components/ffn/moe.py) keeps routing,
expert parameters and dispatch/compute/combine composition. DeepGEMM's grouped
forward and input-gradient GEMMs and explicit per-expert FP32 weight-gradient
formula live here. The component interprets DeepEP's receive metadata and passes
the current padded row-to-expert layout explicitly; the backend does not retain
it. DeepEP's dispatch/combine adjoints remain in
[communication](../../communication/collectives/moe_routing.py); buffer retention
and training completion remain in its
[training adapter](../../training/adapters/deep_ep.py). Native mathematical
autograd is model computation; retain/recompute scheduling is training policy.
These helpers do not require FlashInfer's weight-cache lifecycle or a common
backend base class. Their existing component modes and precision limits remain
authoritative; this separation does not add cached inference support.

Paged Attention differs: the
[inference FlashInfer backend](../../inference/backends/flashinfer.py) translates
current page tables, lengths and phase into native plans and manages their
workspace. That cache-specific adaptation stays with inference.
See the [capability guide](../../../docs/component_backends.md) for exact
library/hardware requirements and the
[resource lifecycle](../../../docs/inference_design.md#internal-low-precision-computation)
for binding, accounting and retirement.
