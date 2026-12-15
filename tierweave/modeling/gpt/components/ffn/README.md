# Feed-forward components

Dense MLP and routed MoE share this functional directory and the `mlp` selection
slot. The [component source map](../README.md) explains registration and layout
contracts. Each file's opening index identifies its implementations.

| File | Main entries and responsibility |
| --- | --- |
| [dense.py](dense.py) | `gelu_mlp`, `swiglu_mlp`, `tensor_parallel_{gelu,swiglu}_mlp`, `liger_swiglu_mlp`, `flashinfer_{fp8,nvfp4}_{gelu,swiglu}_mlp` and corresponding `_quantized_` factories; dense projections with activation or gating |
| [moe.py](moe.py) | Local routing, native and fused expert parallelism, ScatterMoE, SonicMoE and FlashInfer experts with ordinary or prequantized weights |
| [__init__.py](__init__.py) | Dense and MoE factory exports |

## Tensor and parameter formats

In a GPT block, `mlp(hidden)` preserves shape `[B, T, H]`. Here `B` is batch
size, `T` sequence length, `H` hidden size and `I` intermediate size. MoE
also accepts `R` flattened token rows `[R, H]`. Let `E` be `num_experts` and
`K` be `top_k`, with `1 <= K <= E`.

| Declared `operation` | Registered `mlp` names | Per-token computation |
| --- | --- | --- |
| `gelu_ffn.v1` | `gelu` | `down(GELU(up(x)))` |
| `swiglu_ffn.v1` | `swiglu`, `liger_swiglu` | `down(SiLU(gate(x)) * up(x))` |
| `gelu_moe.v1` | `scattermoe` | Selected top-K mixture of GELU experts |
| `swiglu_moe.v1` | `sonicmoe` | Selected top-K mixture of SwiGLU experts |

These IDs group comparable implementations. Other registrations have their
own layout, precision or communication requirements.

For ordinary floating weights, read `state_dict()` keys relative to the module.
Linear weights use `[out_features, in_features]`.

| Key | Shape | Applies to |
| --- | --- | --- |
| `up.weight`, `up.bias` | `[I, H]`, `[I]` | Both dense families |
| `gate.weight`, `gate.bias` | `[I, H]`, `[I]` | SwiGLU only |
| `down.weight`, `down.bias` | `[H, I]`, `[H]` | Both dense families |
| `router.weight` | `[E, H]` | MoE only, always bias-free |

Projection biases exist only with `config.bias=True`. For standard MoE
experts, prefix dense keys with `experts.<global_id>.`. Each rank stores its
own experts. The router produces `[R, E]` logits, selects `[R, K]` logits
and expert IDs, then applies softmax over those K logits. The weighted sum
returns one vector per token without token dropping or an auxiliary loss.

Packed layouts retain the logical expert keys. For `L` local experts, the
canonical SwiGLU packs are `gate_up.weight [L, 2I, H]` in gate-then-up order
and `down.weight [L, H, I]`. ScatterMoE packs up and down separately.
Use the declared [compute permutation](../../../../../docs/parameter_layouts.md)
when interpreting kernel views.

## Compare dense and routed FFNs

Each [built-in comparison](../README.md#declare-a-built-in-comparison) fixes
one activation and uses FP32 training with `[B, T, H] = [2, 8, 64]` and
`bias=True` by default. Change `intermediate_size` and `bias` to test other
geometries. Both `prefill` and single-token `decode` measure forward only.

| Experiment | Workload | Reference | Candidates | Default intermediate size |
| --- | --- | --- | --- | --- |
| `dense_ffn_gelu` | `ffn.dense.gelu` | `functional` | `gelu` | 256 |
| `dense_ffn_swiglu` | `ffn.dense.swiglu` | `functional` | `swiglu`, `liger_swiglu` | 256 |
| `moe_gelu` | `ffn.moe.gelu` | `all_experts` | `routed`, `scattermoe` | 128 |
| `moe_swiglu` | `ffn.moe.swiglu` | `all_experts` | `routed`, `sonicmoe` | 128 |

[Dense](dense.py) compares functional projections against registered
implementations. The independent equation uses explicit affine maps with
the error function or a sigmoid gate.

[MoE](moe.py) defaults to `num_experts=4` and `top_k=2`. The measured
reference computes all experts and gathers the selected outputs. The
independent equation builds a dense gate matrix. The local candidate
`routed` uses `build_local_moe` with one contract-bound dense module per
expert. It is a comparison name, separate from GPT component selection.
Training checks router and expert gradients, including zeros for unused
experts. The timing includes routing, combination and any standalone packing.

### Check a parallel FFN against the full reference

Use the same dense or MoE workload with the complete input, logical weights
and optional output gradient. Pass the matching `intermediate_size`, `bias`
and, for MoE, `num_experts` and `top_k` to `reference_outputs`. Use FP32
or FP64 for the reference. The MoE router computes the selected softmax
in FP32 as declared by its precision contract.

The [projection helpers](../../../../benchmarking/projection.py) work with
the caller's local module. Load `project_parameters(module, weights)` into
the local module before running it. Apply `project_reference(module, outputs)`
to the named tensors returned by `reference_outputs` after the complete
logical computation.

- [Dense TP](../../../../../tests/test_tensor_parallel_cached_components.py)
  retains the full token sequence. Parameter declarations select the local
  up and gate rows, down columns and complete down bias. For a separate
  sequence-sharded comparison, `tokens` selects positions on axis one.
- [Expert parallelism](../../../../../tests/test_parallel_experts.py)
  uses globally numbered experts. Represent flattened rows as `[1, R, H]`
  and pass `tokens=slice(start, stop)` for the local source rows, including
  an empty interval. Each owned expert's gradient covers all source rows.
  Sum the candidate router gradients across replicas before comparing them.
  With replicated inputs, omit `tokens` to check the complete output.

Projection runs outside timing and never enters a collective. The caller
owns every group, communication step and synchronization boundary.

## Parallel and encoded variants

`tensor_parallel_gelu` and `tensor_parallel_swiglu` require nonempty
`[B, T, H]` inputs. They shard up/gate rows and down columns over a native
TP group of size `P`, replacing `I` with `I/P` in the table. Tokens and output
activations remain replicated (`parallel_token_layout="replicated"`). SP and
CP are unsupported.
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

`flashinfer_{fp8,nvfp4}_quantized_moe` stores all experts together.
[`_flashinfer_moe`](moe.py) builds `w13_weight` in up-then-gate order and
`w2_weight` for the down projections. Both `H` and `I` must be multiples of
128. The router remains BF16. NVFP4 packs two values per byte along the last axis.

| Key | FP8 | NVFP4 |
| --- | --- | --- |
| `w13_weight` | E4M3 `[E, 2I, H]` | uint8 `[E, 2I, H/2]` |
| `w2_weight` | E4M3 `[E, H, I]` | uint8 `[E, H, I/2]` |
| `w13_scale` | FP32 `[E, 2I/128, H/128]` | E4M3 `[E, 2I, H/16]` |
| `w2_scale` | FP32 `[E, H/128, I/128]` | E4M3 `[E, H, I/16]` |
| `w13_global_scale`, `w2_global_scale` | — | FP32 `[E, 2]` and `[E]` |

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

## Distributed comparisons

`parallel_dense_gelu` and `parallel_dense_swiglu` measure complete TP FFNs.
The input and cotangent are replicated. The intermediate width must divide
evenly across the group. Use `ffn.dense.parallel.gelu` or
`ffn.dense.parallel.swiglu` for Python lookup.

`parallel_moe_gelu` and `parallel_moe_swiglu` measure routing, dispatch,
expert computation and combination together. They use global expert IDs and
require an equal number of whole experts per rank. Python workloads are
`ffn.moe.parallel.gelu` and `ffn.moe.parallel.swiglu`.

* By default the global batch and sequence flatten into independent rows in
  rank order. Remainders go to the first ranks. For GELU prefill or one-token
  decode, `replicated=True` selects the replicated EP boundary instead.
* `routing="spread"` assigns consecutive global tokens to successive ranks
  in round-robin order through the real router. Only the first K local
  experts are active on each destination. Use at least one token and hidden
  channel per rank, with more than K experts per rank to leave some idle.
* `routing="hot"` routes all tokens to the first K experts, exercising idle
  experts. Native EP supports empty ranks. FlashComm requires nonempty
  sources and destinations.
* The two fused SwiGLU implementations need BF16, NCCL and application-owned
  resources. Pass `case(resources={"buffer": ep_buffer, "kernels": kernels})`
  with the live DeepEP buffer, FlashComm kernels or both. The application
  retains ownership and must keep them exclusive during the comparison.

The timed `functional` baseline reconstructs full operands from disjoint
tiles and evaluates the dense or all-expert function. Training includes
backward and the native EP router gradient sum. Each local output, input
gradient and owned parameter gradient is checked against the complete CPU
reference. Idle expert gradients have zero contribution.
