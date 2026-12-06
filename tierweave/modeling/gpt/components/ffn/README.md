# Feed-forward components

Dense MLP and routed MoE share this functional directory and the `mlp` selection
slot. The [component source map](../README.md) explains registration and layout
contracts; each file's opening index identifies its implementations.

| File | Main entries and responsibility |
| --- | --- |
| [dense.py](dense.py) | `gelu_mlp`, `swiglu_mlp`, `tensor_parallel_{gelu,swiglu}_mlp`, `liger_swiglu_mlp`, `flashinfer_{fp8,nvfp4}_{gelu,swiglu}_mlp` and corresponding `_quantized_` factories; dense projections with activation or gating |
| [moe.py](moe.py) | `build_expert_parallel_moe`, `build_replicated_expert_parallel_moe`, `build_scattermoe`, `build_sonicmoe`, `build_deep_ep_deepgemm_moe`, `build_flash_comm_moe`, `flashinfer_fp8_moe`, `flashinfer_nvfp4_moe`; routing, expert computation and combine |
| [__init__.py](__init__.py) | Dense and MoE factory exports |

Dense backend comparisons require matching activation, gating, widths, bias and
parameters. MoE additionally requires matching top-k routing, expert definitions
and global expert identities. The routing family applies softmax to selected
top-k logits and sums weighted expert outputs; it does not add an auxiliary
loss or drop tokens.

`tensor_parallel_gelu` and `tensor_parallel_swiglu` shard up/gate rows and down
columns over an explicit native TP group. Tokens and output activations remain
replicated (`parallel_token_layout="replicated"`); SP and CP are unsupported.
The down bias is added once after output SUM. Backward sums input-gradient
contributions while preserving independent parameter shard gradients, with the
same output cotangent supplied on every rank. Existing communication bindings
own collective implementations and completion; canonical parameter declarations
describe checkpoint coordinates. These variants support training, chunked
prefill and decode. The intermediate width must divide evenly across the group.

`use_components(mlp="flashinfer_fp8_gelu")` selects an inference-only variant;
`flashinfer_fp8_swiglu`, `flashinfer_nvfp4_gelu` and `flashinfer_nvfp4_swiglu` use
the same selection path. These preserve the matching reference's parameter
schema and FP16/BF16 boundary dtypes. The component declares its projection
requirement; the inference adapter binds the optional
[modeling backend](../../../backends/flashinfer_linear.py) and owns derived
weight resources. Internal quantization does not become a framework precision
control. Exact dependency, device and width limits are in the registrations and
[backend guide](../../../../../docs/component_backends.md#flashinfer-low-precision-projections).

`flashinfer_{fp8,nvfp4}_quantized_{gelu,swiglu}` use separate physical payload/scale
schemas, with ordinary non-trainable tensor parameters. See the
[shared component guide](../README.md) for scale layouts and dtype declarations.
Hidden and intermediate widths must be divisible by 128. Factories accept
independent `input_dtype` and `output_dtype` choices; floating output defaults to
BF16. For explicit FP8 input, call `mlp(payload, input_scale=scale)`; for packed
NVFP4 also pass `input_global_scale`. Those scales reach the gate/up projections,
while activation, gating and the down-projection input stay in output dtype.
The component performs no input encoding; custom Block/Model composition must
provide the declared payload and scales.

`flashinfer_fp8_moe` and `flashinfer_nvfp4_moe` select fused local SwiGLU expert
computation for prefill/decode, with BF16 boundaries, no bias and aligned expert
widths. The component computes the router and selected-top-k softmax; the prepared
[modeling backend](../../../backends/flashinfer_moe.py) performs expert computation
and combine. Defaults are eight experts and top-k two, configurable through a
bound factory. Expert quantization is prepared
once per leased model version; routing and activation preparation remain per-call.
The [MoE backend guide](../../../../../docs/component_backends.md#flashinfer-low-precision-moe)
records the supported subset and library-managed workspace. These implementations
do not add training or EP inference support.

Local grouped-compute implementations and EP implementations have different
communication requirements. Consult their registrations before comparing them.
Caller-owned groups and external buffers remain explicit. Expert packs describe
physical weight views while preserving logical optimizer parameters; planned
training binds those views, while standalone paths may pack weights.

`replicated_expert_parallel` is the native forward-only EP choice for cached
prefill/decode. It partitions replicated token rows, dispatches each token once
to selected experts, and gathers outputs back into replicated order. Empty token
owners still participate. Global expert parameter names and explicit ownership
declarations preserve complete matrices; the inference adapter admits standalone
EP or same-group TP/EP with SP disabled. The existing `expert_parallel` retains
its independent-token training behavior. See
[expert routing](../../../../../docs/module_parallelism.md#expert-routing).

`deep_ep_deepgemm` composes router/expert parameters and EP routing here. Its
[DeepGEMM backend](../../../backends/deep_gemm.py) owns BF16 grouped computation,
native alignment/contiguity and forward/input-gradient GEMMs with explicit FP32
reference weight gradients. This component translates DeepEP receive metadata
into the current padded row-to-expert layout. DeepEP dispatch/combine and their adjoints remain in
[communication](../../../../communication/collectives/moe_routing.py), while its
[training adapter](../../../../training/adapters/deep_ep.py) retains buffers and
adapts completion. Moving native computation does not change registered modes,
buffer ownership or the inference engine's admitted parallel implementations.

Compute/communication fusion stays inside the complete MoE implementation.
See [component backends](../../../../../docs/component_backends.md),
[parameter layouts](../../../../../docs/parameter_layouts.md), and
[module parallelism](../../../../../docs/module_parallelism.md) for capabilities,
storage contracts and the corresponding training adapters.
