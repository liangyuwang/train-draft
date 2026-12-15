# Component backends and kernel capabilities

Each component implementation registers its factory and immutable capabilities
with `@register_component`. The implementation stays in the corresponding file
under `modeling/gpt/components/`. Registration, selection resolution and catalogue
queries import neither PyTorch nor optional kernel libraries. Selected factories or their explicit execution adapters load dependencies
when preparing that implementation. There is no automatic installation or
performance-based selection. The default `auto` Attention explicitly permits
setup-time backend selection; fixed selections and execution failures never
silently switch implementation.

`tierweave.modeling.gpt.components` is the common public entry point: its
`__init__.py` exports component factories, registration, `use_components` and
capability queries.
`registry.py` owns name resolution; each component file owns its implementations.
`GPTComponents` selects names or bound factories, and `GPTBuilder.component`
constructs them. `@use_components(...)` applies local overrides to a Block or
Model factory through that same configuration and resolution path; see
[construction scopes and precedence](gpt.md#compose-blocks-and-models).
No additional component dispatcher or base class is required.
Functional directories group the components; each mathematical family keeps its
reference and optional implementation factories in one file:

| Functional directory | Mathematical family and source | Implementations |
| --- | --- | --- |
| `attention/` | [softmax attention](../tierweave/modeling/gpt/components/attention/softmax.py) | Auto, SDPA, eager, FlashInfer cached attention, FP8/NVFP4 projection variants, FlashAttention-2/4, native CP, native or PyTorch DTensor TP/SP and TE CP |
| `attention/` | [Gated DeltaNet](../tierweave/modeling/gpt/components/attention/gated_delta.py) | PyTorch reference and FLA chunk recurrence |
| `ffn/` | [dense feed-forward](../tierweave/modeling/gpt/components/ffn/dense.py) | GELU, SwiGLU, Liger SwiGLU and FlashInfer FP8/NVFP4 inference variants |
| `ffn/` | [mixture of experts](../tierweave/modeling/gpt/components/ffn/moe.py) | Native EP, ScatterMoE, SonicMoE, DeepEP + DeepGEMM, FlashComm and FlashInfer FP8/NVFP4 inference |
| `norm/` | [RMS normalization](../tierweave/modeling/gpt/components/norm/rms.py) | Reference, PyTorch and Liger RMSNorm |
| `embedding/` | [learned embeddings](../tierweave/modeling/gpt/components/embedding/learned.py) | Token and absolute-position embeddings with explicit offsets or position IDs |
| `head/` | [linear projection](../tierweave/modeling/gpt/components/head/linear.py) | Reference and FlashInfer FP8/NVFP4 vocabulary projections |

`GPTComponents.mlp` and catalogue `kind="mlp"` remain the selection interface for
both dense FFN and MoE. Shared component guards and prepared-projection helpers
stay in `components/utils.py`. Native FlashInfer computation, TE Attention and
DeepGEMM grouped-GEMM integration live in
[modeling backends](../tierweave/modeling/backends/README.md); training completion
adapters remain in `training/adapters`.
Future mathematical families can add files within the appropriate functional
directory. Head counts, activation choices and backend names do not create
further directory levels.

For source navigation, start with the file map at the top of
[`components/__init__.py`](../tierweave/modeling/gpt/components/__init__.py).
The [component format guide](../tierweave/modeling/gpt/components/README.md#tensor-and-parameter-formats)
links each family's forward signature, logical shapes and local state keys.
Each functional package maps its family files, and each implementation file opens
with a compact implementation index: registered name, factory symbol, backend,
modes and integration-critical limits such as communication or input layout.
Search for the named factory instead of reading the whole file;
indices use symbols rather than line numbers. `registry.py` and `utils.py` list
their helper entry points in the same place. Update the package maps and file
index alongside each implementation. Only implemented entries belong in these
indices; planned backends are not capability declarations. Dependency names,
precision contracts and constraints are in `register_component` records, available
through the catalogue queries below. Exact release/source pins and build
requirements also appear in each backend's documentation.

Alternative backends for the same operation are mathematically equivalent when
their configuration, parameters and input/output layout mappings agree. Different
floating-point arithmetic, reduction orders and casting recipes can still produce
different results; mathematical equivalence does not promise bitwise equality.
GELU and SwiGLU remain distinct configured operations within the dense FFN family.
The [built-in comparisons](../tierweave/modeling/gpt/components/README.md#declare-a-built-in-comparison)
come from the operation's registration. The [benchmark examples](../examples/benchmarking/README.md)
also use operation IDs to select candidates for composed workloads.
[Embedding](../tierweave/modeling/gpt/components/embedding/README.md#compare-learned-embeddings) ·
[Attention training](../tierweave/modeling/gpt/components/attention/README.md#compare-attention-training-implementations) ·
[Gated DeltaNet](../tierweave/modeling/gpt/components/attention/README.md#compare-gated-deltanet-implementations) ·
[Dense FFN and MoE](../tierweave/modeling/gpt/components/ffn/README.md#compare-dense-and-routed-ffns) ·
[RMSNorm](../tierweave/modeling/gpt/components/norm/README.md#compare-rmsnorm-implementations) ·
[Vocabulary head](../tierweave/modeling/gpt/components/head/README.md#compare-vocabulary-projections)

The defaults are learned embeddings, `auto` Attention, GELU MLP, RMSNorm and a
linear head. Auto Attention retains the SDPA training calculation; its optional
cached inference selection is described below.
LayerNorm and `liger_layer_norm` are no longer provided. The optional backends
below use existing community kernels.

## Declared properties

`ComponentInfo` exposes the following fields:

| Property | Meaning |
| --- | --- |
| `kind` | `embedding`, `attention`, `mlp`, `norm` or `head`. MoE occupies the MLP slot. |
| `name` | Registered implementation name, usable in `GPTComponents`. |
| `operation` | Optional mathematical operation identifier used to discover comparable implementations. The workload fixes configuration, logical operands and acceptance criteria. |
| `benchmark` | Optional `ComponentBenchmark` shared by registrations with the same kind and operation. Its `name` selects the default experiment, `workload` identifies the comparison and `reference` names the registered or functional baseline. `to_dict()` exports the settings without the input factory. |
| `modes` | One or more of `training`, `prefill`, `decode`. |
| `backend` | Implementation provider, such as `torch`, `flash_attn`, `liger` or `scattermoe`. |
| `dependencies` | Distribution requirements, such as `flash-attn>=2.5.5,<3`; these are not import-module names. |
| `devices` | Declared device types. Empty means unspecified, not universally supported. |
| `dtypes` | Legacy display summary of kernel/input dtypes. It does not specify parameter/output dtype or valid combinations; empty means unspecified. |
| `contracts` | Complete named mode/precision/communication combinations. `None` means unknown; every builtin has explicit contracts. |
| `constraints` | Shape, layout, precision, autograd and required construction-argument restrictions. |
| `parameter_schema` | A parameter recipe identifier. Matching dimensions, flags and subfactories are still required for compatible weights. |
| `parameter_layout_kind` | `direct`, `packed` or `unknown`. Every builtin explicitly declares its default layout. Unknown does not imply direct compatibility. |
| `parameter_layout_recipe` | Versioned recipe for a known layout. The constructed module resolves a complete `ParameterLayoutContract`, including direct parameters and any packs; [layout planning](parameter_layouts.md) checks it and binds packs to storage/autograd. |

Modes describe the component's calculation, not availability of an engine:

- `training`: supports forward and backward under the implementation's stated
  restrictions. This does not promise higher-order derivatives or repeated
  backward over a graph whose private temporaries are reused.
- `prefill`: can perform the corresponding full-prompt computation. This does
  not imply cache allocation/population, chunked prefill or request scheduling.
- `decode`: can perform the corresponding token-step computation with the
  required input/state contract. Token-local Norm, MLP and Head components may
  support this without implementing any cache themselves.

Auto/SDPA/eager support explicit cached prefill/decode as well as their original
full-sequence training path. Learned embeddings accept explicit absolute positions
and support decode. FlashInfer is prefill/decode-only. FlashAttention-2/4 and
parallel attention still have full-sequence contracts; TE CP is training-only.
Calling a full-sequence-only kernel with one token does not make it an incremental
decoder. Mode tags do not change `nn.Module.training` or autograd. See the
[inference guide](inference_design.md) for the actual cache contract and engine.

## FlashInfer cached attention

`GPTComponents()` defaults to `attention="auto"`. Training and calls without a
prepared integrated attention state retain the same SDPA math, parameter layout
and RNG behavior. During local inference setup, `gpt_adapter` prefers FlashInfer
when its backend admits the execution device, matching FP16/BF16 query and KV
dtypes, cache geometry and installed public interfaces. The model consumes the
explicit state's optional `supports_attention` capability; it does not probe the
environment, import inference or replace its modules. CPU, unavailable libraries
and other known ineligible configurations select ordinary SDPA before execution.
Auto selection currently covers local engines and independent DP replicas;
compiled modules and model-parallel TP/EP/PP compositions retain explicit
implementation selection. It does not enable low-precision projections or MoE.

Set `GPTComponents(attention="sdpa")` to keep SDPA on every device. To require
FlashInfer, select `GPTComponents(attention="flashinfer")` or decorate a Block/Model factory
with `@use_components(attention="flashinfer")`. The component retains the same
QKV/projection parameter schema and declares
its cache-kernel requirement. The implementation is bound by the inference adapter
to [its backend](../tierweave/inference/backends/flashinfer.py).
It requires an external compatible `flashinfer-python` installation on NVIDIA
CUDA, FP16/BF16 weights and activations, eval mode, disabled gradients and explicit
state implementing the component's attention-kernel contract. It does not support
backward or CP. Importing the catalogue
does not import FlashInfer; adapter preparation loads the selected backend and
never silently falls back to SDPA. With `auto`, only setup admission can select
SDPA; capture, planning and execution failures still propagate.

Eligible local dense GPT models can replay the entire single-token decode
forward once per batch. Pass `decode_graph_batch_sizes=()` to `gpt_adapter`
for ordinary FlashInfer execution. Exact shapes, automatic
capacity limits, memory accounting and parallel scope are specified in
[native computation graphs](native_graphs.md#flashinfer-decode-and-prepared-computation).

The adapter reuses the public
[`append_paged_kv_cache`](https://docs.flashinfer.ai/generated/flashinfer.page.append_paged_kv_cache.html),
[`BatchPrefillWithPagedKVCacheWrapper`](https://docs.flashinfer.ai/generated/flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper.html)
and [`BatchDecodeWithPagedKVCacheWrapper`](https://docs.flashinfer.ai/generated/flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper.html)
interfaces. Page indices, indptr and last-page lengths are int32; callers allocate
and reserve pages before append. Causal prefill aligns appended queries with the
end of each sequence's K/V history. Decode appends one token per request.

Configure workspace in inference with
`gpt_adapter(model, backend_options={"flashinfer": {"workspace_bytes": 64 << 20}})`.
Options are copied when adapting the model, automatic graph shapes are resolved
against serving capacity, and concrete options reach the backend constructor at
preparation. The backend owns validation and the workspace default of
32 MiB per phase/geometry; attention carries no workspace budget. Workspace is zero-initialized once and held
by a runtime pool owned by the prepared backend; wrapper-internal allocations
are additional backend overhead. Cache capacity also bounds the backend's
preallocated planning metadata. Wrappers reference these owned buffers rather
than retaining request tensors. Compatible layers share a plan within a call;
a generation guard prevents reuse after another batch changes that plan.
Backend `nbytes` counts supplied workspace and planning metadata, separately from
`PagedKVCache.nbytes`. No kernel source is vendored and no workspace budget tuner
is provided. Decode graph preparation reuses the runtime mechanism described
above. The optional CUDA numerical test requires the installed backend;
CPU metadata/reference tests alone do not validate GPU execution or performance.

Capabilities are declarations, not evidence that a package is installed or a
GPU kernel has been validated on this machine. Querying them does not probe the
environment. See [validation](validation.md) for separate execution evidence.

## FlashInfer low-precision projections

Attention projections, dense FFNs and vocabulary heads provide prefill/decode-only
selections that share one prepared projection backend:

| Slot | Selection | Low-precision computation |
| --- | --- | --- |
| `attention` | `flashinfer_fp8`, `flashinfer_nvfp4` | QKV and output projection GEMMs |
| `mlp` | `flashinfer_fp8_gelu`, `flashinfer_nvfp4_gelu` | GELU up/down projection GEMMs |
| `mlp` | `flashinfer_fp8_swiglu`, `flashinfer_nvfp4_swiglu` | SiLU gate/up/down projection GEMMs |
| `head` | `flashinfer_fp8`, `flashinfer_nvfp4` | Hidden-to-vocabulary projection GEMM |

Select through `GPTComponents` or decorate a Block/Model factory, for example
`@use_components(attention="flashinfer_fp8", mlp="flashinfer_fp8_gelu", head="flashinfer_fp8")`.
Each preserves the matching reference's parameter names, shapes and optional biases.
Inputs, original weights and outputs all retain the selected FP16/BF16 dtype;
internal conversion and accumulation are implementation details. These factories
require eval mode, disabled gradients/autocast and prepared projection bindings
from `gpt_adapter`. They do not silently run reference math when a binding is
missing.

The attention variants use `attention_backend="sdpa"` by default; a bound factory
with `attention_backend="flashinfer"` selects the existing paged attention kernel.
This option changes attention-core execution, independently of projection
precision:

```python
from functools import partial
from tierweave.modeling.gpt import GPTComponents
from tierweave.modeling.gpt.components import flashinfer_fp8_attention

components = GPTComponents(attention=partial(flashinfer_fp8_attention,
                                            attention_backend="flashinfer"))
```

Attention-core arithmetic is unchanged, and KV storage retains its original dtype.
These selections do not quantize norm or embedding implementations. MoE has
[separate fused selections](#flashinfer-low-precision-moe).
If model composition ties a head to its embedding table, only the head's GEMM
uses a derived quantized copy; the shared original weight and embedding lookup
remain FP16/BF16. These selections do not add training support.

The [modeling projection backend](../tierweave/modeling/backends/flashinfer_linear.py) admits
`flashinfer-python>=0.7.6,<0.7.7` on a supported NVIDIA GPU. Positive projection widths
need not be aligned: the backend pads N/K to multiples of 128 before quantization
and crops the output to logical N. Parameter shapes, checkpoint layouts and
vocabulary size remain unchanged. Optional dependencies and
device checks run only when preparing that selected backend. Catalogue queries
and model construction do not import FlashInfer or initialize CUDA.
The optional dependency set is available with
`pip install -e '.[flashinfer-low-precision]'` in a compatible CUDA environment.

FP8 uses per-tensor E4M3 data and FP32 scales with the public
[`bmm_fp8`](https://docs.flashinfer.ai/generated/flashinfer.gemm.bmm_fp8.html)
CUTLASS backend. Scaling, clamping and conversion use Torch arithmetic. NVFP4 uses
[`nvfp4_quantize`](https://docs.flashinfer.ai/generated/flashinfer.quantization.nvfp4_quantize.html)
with block size 16, 128x4 scale layout, no shuffle, the CUDA backend and explicit
`nvfp4_4over6=None`; this prevents ambient 4over6 settings from changing the
recipe. The public
[`mm_fp4`](https://docs.flashinfer.ai/generated/flashinfer.gemm.mm_fp4.html)
CUTLASS path consumes the packed operands and scales. Scale calculations use
FP32 and retain device tensors, without host scalar reads. Quantized scales and
padding retain the upstream representation.
Per-tensor activation scales depend on the current batch/chunk contents. Compare
chunked and full-sequence results with numerical tolerances; this path does not
promise batch-invariant or bitwise-identical outputs.

Only weight conversion is reused. It occurs on first leased use and its derived
payload/scales, including alignment padding, are owned and counted by the adapter;
current activations are quantized on every call. The existing FP16/BF16 weight store is retained, so this
path adds a derived copy rather than reducing total weight memory. The
[inference contract](inference_design.md#internal-low-precision-computation)
specifies sharing, invalidation, weak references and completion-safe retirement.

The reviewed public GEMM APIs also allocate FlashInfer-owned workspaces per
precision and CUDA stream; their size is determined by the installed library.
They expose no caller workspace argument. Those caches and upstream JIT resources
are additional library overhead: they are not
included in `adapter.nbytes` and are not freed by adapter close. No private-cache
patching or workspace-ownership claim is made. Dynamic activation conversion and
kernel calls still contribute per-call cost. CPU/mock tests do not establish
native accuracy or throughput; consult [validation](validation.md) for actual
hardware evidence.

Prequantized selections use real parameter slots instead of retaining the
floating weights above. This follows the physical weight/scale registration in
[SGLang](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/quantization/modelopt_quant.py)
and [vLLM](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/fp8.py).
Checkpoint scale conventions and kernel layouts still require explicit format
adaptation to the schemas below.

| Slot | Selection |
| --- | --- |
| `attention`, `head` | `flashinfer_fp8_quantized`, `flashinfer_nvfp4_quantized` |
| `mlp` | `flashinfer_fp8_quantized_gelu`, `flashinfer_nvfp4_quantized_gelu`, `flashinfer_fp8_quantized_swiglu`, `flashinfer_nvfp4_quantized_swiglu` |

These factories take `output_dtype="bfloat16"` and optional `input_dtype` strings
through `partial`; omitted input dtype equals the output dtype. FP16 and BF16
inputs/outputs are independently selectable. FFN/head also admit encoded inputs;
attention accepts only floating inputs and keeps its existing SDPA/FlashInfer
attention-core selection. Composition must connect compatible ports; no implicit
graph-wide cast or quantization is inserted.

For logical weight `[N,K]`, K must be a multiple of 128 and `Np=ceil(N/128)*128`.
Each projection declares the following physical parameter schema:

| Slot | FP8 | NVFP4 |
| --- | --- | --- |
| `weight` | E4M3 `[Np,K]` | uint8 `[Np,K/2]`, E2M1 codes packed low nibble first |
| `weight_scale` | FP32 `[1]` dequantization multiplier | E4M3 `[Np,K/16]` linear block dequantization scales |
| `weight_global_scale` | absent | FP32 `[1]` global dequantization multiplier |
| `bias`, when enabled | output dtype `[N]` | output dtype `[N]` |

Logical output size stays N; the backend crops padded rows. NVFP4 values decode
as E2M1 value times block scale times global scale. `prepare_weight()` on a
prepared quantized projection backend converts a floating logical matrix into
these named tensors for an offline format adapter; generic weight loading never
does this conversion. The format adapter must supply padding and this declared
encoding, not just a checkpoint's arbitrary FP8/FP4 tensor. Avoid `model.to(dtype)`
on mixed encoded slots: `gpt_adapter(dtype=...)` casts ordinary parameters while
preserving the component's declared physical payload/scale types.

An encoded FP8 input has shape `[...,K]` plus `input_scale` FP32 `[1]`; NVFP4
has uint8 `[...,K/2]`, `input_scale` E4M3 `[M,K/16]` in linear order and
`input_global_scale` FP32 `[1]`, where M is the flattened row count. These are
explicit call kwargs owned by the component/kernel contract. They do not persist
as module request state. Outputs remain ordinary FP16/BF16 tensors. Floating
inputs are dynamically quantized per call; encoded inputs are used directly.

Prequantized FP8 weight/scales are borrowed from the current lease. NVFP4 retains
only an interleaved scale copy for the kernel; payload and global scale stay in
`WeightStore`. Extra retained bytes enter `adapter.nbytes`; weight-store bytes
are not counted again. Native workspaces remain the external overhead described
above. An encoded head cannot alias an ordinary floating embedding table;
floating-source head selections still support their original shared parameter.

## FlashInfer low-precision MoE

`use_components(mlp="flashinfer_fp8_moe")` or `flashinfer_nvfp4_moe` selects
local, prefill/decode-only SwiGLU experts. Both factories default to eight
experts and top-k two; use `partial` to select other expert counts and top-k.
Inputs, original weights and outputs are BF16. The admitted subset requires
`bias=False`, NVIDIA GPU, hidden/intermediate widths divisible by 128 and
`flashinfer-python>=0.7.6,<0.7.7`. Unlike dense projections, this backend does not
pad logical expert widths. It adds no backward, EP communication, token dropping
or auxiliary loss.

The component retains the ordinary router and complete per-expert gate/up/down
parameters. It computes router logits in BF16, selects top-k in FP32 and applies
softmax over those selected logits. Expert IDs and FP32 routing weights go to
the [modeling MoE backend](../tierweave/modeling/backends/flashinfer_moe.py), which adapts
FlashInfer's public weight/activation preparation and fused expert/combine APIs.
FP8 uses `TrtllmFp8BlockConfig` with DeepSeek-style block scaling; NVFP4 uses
`TrtllmFp4Config`. The public
[`trtllm_fp8_block_scale_routed_moe`](https://docs.flashinfer.ai/generated/flashinfer.fused_moe.trtllm_fp8_block_scale_routed_moe.html)
and
[`trtllm_fp4_block_scale_routed_moe`](https://docs.flashinfer.ai/generated/flashinfer.fused_moe.trtllm_fp4_block_scale_routed_moe.html)
perform the fused computation. This replaces the complete expert computation,
not individual expert linears. The router remains at the model boundary precision.

This complete expert-group adaptation lives in its own modeling backend because
its physical weight/scale layout and preparation differ from a single dense
projection. It consumes tensors and an explicit device, independently of request
or cache state. Inference adapters own prepared instances, weight-version
binding and completion-safe retirement. The model component owns the router and
expert definitions; no inference EP or training backward is introduced.

Preparation builds one packed expert group from the live leased weights and
retains only the quantized payload/scales. The shared
[computation-resource lifecycle](inference_design.md#internal-low-precision-computation)
governs ownership, invalidation and retirement. Byte accounting deduplicates
storage shared by prepared weight views. Current routing and activations are
prepared per call and are not cached. The flat fused functions avoid retaining a
`MoELayer` runner and its call-specific routing tensors. Native temporary
workspace is library-managed per call; JIT resources remain additional library
overhead. NVFP4 preparation reads FlashInfer's ambient 4over6 setting, so the
backend rejects an enabled setting at construction and execution and passes
explicit `nvfp4_4over6=None` to the kernel; it does not mutate the environment.
CPU/mock coverage does not establish GPU accuracy or throughput.

`flashinfer_fp8_quantized_moe` and `flashinfer_nvfp4_quantized_moe` keep the same
local BF16 routing/input/output contract and aligned H/I requirements, but declare
one physical expert group. With E experts, hidden width H and intermediate width
I, `w13_weight` stores `[up, gate]` rows and `w2_weight` stores down weights:

| Slot | FP8 | NVFP4 |
| --- | --- | --- |
| `w13_weight`, `w2_weight` | E4M3 `[E,2I,H]`, `[E,H,I]` | uint8 `[E,2I,H/2]`, `[E,H,I/2]` |
| `w13_scale`, `w2_scale` | FP32 `[E,2I/128,H/128]`, `[E,H/128,I/128]` | E4M3 `[E,2I,H/16]`, `[E,H,I/16]` |
| `w13_global_scale`, `w2_global_scale` | absent | FP32 `[E,2]` in `[up,gate]` order, `[E]` |

FP8 scales are 128x128 block dequantization multipliers. NVFP4 uses the same
linear group-16 scale/global multiplier semantics and nibble order as the dense
representation. FP8 groups are passed directly from the lease; NVFP4 groups are
reordered/shuffled once through public FlashInfer layout helpers, without
re-quantizing the checkpoint. Only those derived allocations are backend-owned.
Routing and activation preparation remain per-call; this does not add inference
EP or an encoded-input MoE interface.

FlashInfer provides the complete local fused path needed here. Other libraries
remain distinct implementations: [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM#interfaces)
offers FP8 grouped kernels and a separate Mega MoE interface with communication
resources; its current TierWeave binding uses BF16. The reviewed
[SonicMoE binding](https://github.com/Dao-AILab/sonic-moe/blob/0.1.2/sonicmoe/functional/__init__.py)
also remains FP16/BF16. Transformer Engine's
[`GroupedLinear`](https://docs.nvidia.com/deeplearning/transformer-engine/api/pytorch.html#transformer_engine.pytorch.GroupedLinear)
provides low-precision grouped computation with its own recipe and weight-cache
lifecycle. These capabilities do not make the existing bindings quantized or
provide an inference communication adapter automatically.

## Precision and communication contracts

Each builtin declares canonical combinations through `ComponentContract`. A record
describes one correlated choice, with the fields below. Records can cover more
than one mode when their calculation and precision are identical.
[`components/contracts.py`](../tierweave/modeling/gpt/components/contracts.py)
defines the records; leaf registrations call the metadata-only builders in
[`precision_recipes.py`](../tierweave/modeling/gpt/components/precision_recipes.py).
The explicit training bridge is
[`training/adapters/component.py`](../tierweave/training/adapters/component.py).

| Field | Meaning |
| --- | --- |
| `name` | Selection identifier, usually `bfloat16`, `float16`, `float32` or `float64`; embeddings use names such as `int64-bfloat16`. |
| `modes` | Supported subset of the implementation's modes. Every declared mode has at least one record. |
| `forward` | Core `AdapterComputePrecision`: versioned `recipe`, typed `inputs`/`outputs`, and named internal `guarantees`. |
| `backward` | Separate computation declaration, required for training. Its arithmetic can differ from forward. |
| `communication` | Tuple of logical group requirements and phase payloads. An empty tuple explicitly declares local computation. |
| `constraints` | Conditions on this combination in addition to the implementation's overall constraints. |
| `autocast` | Declared autocast policy. All builtin records currently use `disabled`. |

Forward's standard ports are `inputs["activation"]`, `inputs["weight"]` and
`outputs["activation"]`. The weight port identifies the payload representation;
mixed encoded components additionally declare scale, global-scale, bias or router
ports. Physical names/shapes remain in the component's parameter schema.
Backward declares `output_gradient`, the
saved `activation` and `weight` inputs, and `input_gradient`/`weight_gradient`
outputs. Learned embeddings take integer token IDs at the activation input,
produce floating activations and have no input-gradient port. Their eight
combinations pair int32/int64 IDs with four floating table dtypes.

Ordinary floating records describe matching activation/parameter/output dtypes
with autocast disabled; quantized inference records select these ports
independently. These are explicit supported subsets, not an exhaustive
enumeration of every direct-call or autocast combination accepted by PyTorch or
an optional backend. In particular, the FlashAttention wrappers can still accept
autocast projections outside these bound contracts. Registering the subset does
not change their execution behavior. Float64 records describe standalone module
ports; they do not extend the training store's supported weight-storage dtypes.

`guarantees` names internal facts rather than deriving them from input dtype.
For example, eager attention converts Q/K and softmax scores to float32 even
with float64 input; reference RMSNorm also normalizes in float32 before casting
back. Reference Gated DeltaNet retains float64 state for float64 input and uses
float32 state for lower dtypes. DeepGEMM's wrapper uses float32 weight-gradient
operands and temporaries, but PyTorch matmul policy still determines the actual
arithmetic. The FLA and DeepGEMM kernel accumulation guarantees are
`backend_defined`. Neither `unknown`, `backend_defined`, nor an omitted guarantee
means float32 accumulation. A versioned recipe identifies the complete casting
and arithmetic policy; these summaries are not a per-operation graph or a
numerical-equivalence test.

Each `ComponentCommunication` names a logical `group` slot, required `adapter`,
supported `backends`, forward/backward protocol IDs, phase payloads and
constraints. Payloads reuse `AdapterCommunicationPrecision`: channel name,
wire dtype, versioned codec, optional scale schema, reduction operation and
reduction precision. Backend-owned route/control encodings stay in constraints
when their wire dtype is not guaranteed; DeepEP's `topk_idx_t` is one example.
No tensor value, native handle or dynamic quantization scale is serialized.

| Implementation | Logical slot | Adapter | Process-group backends |
| --- | --- | --- | --- |
| `context_parallel` | `cp` | `native` | Gloo, NCCL |
| `tensor_parallel`, `torch_tensor_parallel` | `tp` | `native` | Gloo, NCCL |
| `tensor_context_parallel` | `tp_cp` (TP rows and CP columns) | `native` | Gloo, NCCL |
| `expert_parallel`, `replicated_expert_parallel` | `ep` | `native` | Gloo, NCCL |
| `te_context_parallel` | `cp` | `transformer_engine` | NCCL |
| `deep_ep_deepgemm` | `ep` | `deep_ep` | NCCL |
| `flash_comm` | `ep` | `flash_comm` | NCCL |
| Other builtins | None | Local computation | None |

The logical slot is not a communicator name or rank set. Explicit binding maps
it to the caller's actual `GroupSpec`; the module separately retains its native
`process_group` handle. Existing adapters validate that live binding and own
communication completion. These declarations never create groups or buffers.
Parameter-replica reductions remain caller-declared and are separate from the
component's internal TP/CP/EP traffic.

`contracts=None` for a custom registration means its precision and communication
are unknown, including whether it is local. It is different from a known
contract with `communication=()`. Native EP's registered contracts describe its
default GELU experts. Supplying an arbitrary `expert_factory`, including a
SwiGLU factory, marks that constructed module's contracts unknown; binding the
default contract is rejected. That module can keep the existing unbound execution
path; replacing its `ComponentInfo` alone does not remove the unknown marker.
Declared precision for custom experts requires a dedicated custom implementation
with its own verified contracts and adapter obligations.

## List or inspect implementations

```python
from tierweave.modeling.gpt import get_component_info, list_components

for info in list_components("attention", mode="training"):
    print(info.name, info.backend, info.modes)

info = get_component_info("norm", "liger_rms_norm")
properties = info.to_dict()  # JSON-safe copies of immutable nested declarations.
record = info.get_contract("bfloat16", mode="training")
print(record.forward.inputs, record.forward.guarantees)

matches = info.find_contracts(
    mode="training", inputs={"activation": "bfloat16", "weight": "bfloat16"},
    outputs={"activation": "bfloat16"},
)
selected = list_components(
    "mlp", mode="decode", input_dtype="bfloat16",
    output_dtype="bfloat16", weight_dtype="bfloat16",
)
```

Use `to_dict()` for JSON/export instead of `dataclasses.asdict`: the contracts
contain immutable mapping proxies. All query conditions must match the **same
record**. The query does not take a cross product of independently supported
input, weight or output dtypes. A precision-filtered query excludes unknown
contracts; an unfiltered catalogue can still show them. `list_components`
selects implementations while retaining each implementation's full
metadata; use `info.find_contracts(...)` to retrieve only its matching records.

The catalogue contains:

| Slot | Names | Modes |
| --- | --- | --- |
| Embedding | `learned` | training, prefill, decode |
| Automatic/reference Attention | `auto`, `sdpa`, `eager` | training, prefill, decode |
| Full-sequence Attention | `flash_attn`, `flash_attn4`, `context_parallel`, `tensor_context_parallel` | training, prefill |
| TP Attention | `tensor_parallel`, `torch_tensor_parallel` | training, prefill, decode (cached calls require SP disabled) |
| Cached/low-precision Attention | `flashinfer`, `flashinfer_fp8`, `flashinfer_nvfp4` | prefill, decode |
| Prequantized Attention | `flashinfer_fp8_quantized`, `flashinfer_nvfp4_quantized` | prefill, decode |
| TE CP Attention | `te_context_parallel` | training |
| Gated DeltaNet | `gated_delta`, `fla_gated_delta` | training, prefill |
| Dense FFN (`mlp` slot) | `gelu`, `swiglu`, `liger_swiglu`, `tensor_parallel_gelu`, `tensor_parallel_swiglu` | training, prefill, decode |
| Low-precision dense FFN (`mlp` slot) | `flashinfer_fp8_gelu`, `flashinfer_fp8_swiglu`, `flashinfer_nvfp4_gelu`, `flashinfer_nvfp4_swiglu` | prefill, decode |
| Prequantized dense FFN (`mlp` slot) | `flashinfer_fp8_quantized_gelu`, `flashinfer_fp8_quantized_swiglu`, `flashinfer_nvfp4_quantized_gelu`, `flashinfer_nvfp4_quantized_swiglu` | prefill, decode |
| MoE (`mlp` slot) | `expert_parallel`, `scattermoe`, `sonicmoe`, `deep_ep_deepgemm`, `flash_comm` | training, prefill, decode |
| Replicated EP MoE (`mlp` slot) | `replicated_expert_parallel` | prefill, decode |
| Low-precision MoE (`mlp` slot) | `flashinfer_fp8_moe`, `flashinfer_nvfp4_moe` | prefill, decode |
| Prequantized MoE (`mlp` slot) | `flashinfer_fp8_quantized_moe`, `flashinfer_nvfp4_quantized_moe` | prefill, decode |
| Norm | `rms_norm`, `torch_rms_norm`, `liger_rms_norm` | training, prefill, decode |
| Head | `linear` | training, prefill, decode |
| Low-precision Head | `flashinfer_fp8`, `flashinfer_nvfp4` | prefill, decode |
| Prequantized Head | `flashinfer_fp8_quantized`, `flashinfer_nvfp4_quantized` | prefill, decode |

`context_parallel` needs explicit `group` (`GroupSpec`) and `process_group`
(native handle); `expert_parallel` and `replicated_expert_parallel` additionally
need `num_experts`.
Bind them with `partial` as in [module parallelism](module_parallelism.md).
`te_context_parallel` uses the same pair and requires the TE training adapter.
Catalogue membership does not imply every factory can be invoked with config
alone or with arbitrary combinations of arguments.

`build_replicated_expert_parallel_moe` retains native GELU expert computation
and complete expert parameter ownership. It partitions replicated token rows
before dispatch and gathers outputs back to the replicated boundary, including
empty local token owners during decode. Its contracts declare forward-only
communication, eval and disabled gradients. The inference adapter admits this
recipe alone or with TP on the same group with SP disabled. Independent-token
`expert_parallel`, DeepEP and FlashComm remain outside cached inference's
admitted EP layouts. See [expert routing](module_parallelism.md#expert-routing)
for ownership declarations and the unchanged independent-token training path.

## Official PyTorch TP/SP Attention

Select the registered `torch_tensor_parallel` implementation with a bound
`build_torch_tensor_parallel_attention(config, group, process_group, ...)`
factory. Its interface and canonical parameter schema match the native
`tensor_parallel` implementation. Both default to SP and support causal MHA
training/prefill with `dropout=0`, complete heads per rank, and a head count
divisible by TP size. With `sequence_parallel=False`, both also accept explicit
positions and local-head KV state for chunked prefill and incremental decode.
GQA and cached SP/CP composition are outside this wrapper's contract.

The backend requires `torch>=2.5` and uses its public DTensor, DeviceMesh,
`parallelize_module`, `ColwiseParallel` and `RowwiseParallel` interfaces.
`PrepareModuleInput/Output` perform synchronous layout redistribution, retaining
official autograd and joining communication to the current stream. It wraps
current local parameter storage for execution and leaves the canonical QKV/O
shard coordinates available to TierWeave's storage and optimizer planners.
The temporary QKV DTensor uses rank-major output rows; canonical parameters
retain `[Q_all; K_all; V_all]` ordering. This avoids changing Muon's global
matrix boundary or repacking weights for each forward. Projection bias is added
after output reduction, with the same replica-gradient rules as the native path.
Inputs and injected parameters must be ordinary local tensors on the execution
device. Mismatched devices and meta placeholder weights are rejected before
weight wrapping, preventing DTensor's implicit device transfer behavior.
When called under `inference_mode`, both TP backends execute inside an ordinary
`no_grad` scope so older PyTorch process-group workers can write collective
outputs. This preserves cached inference's no-gradient semantics without tensor copies.

`tensor_parallel_gelu` and `tensor_parallel_swiglu` shard the dense FFN's
intermediate dimension: up/gate rows and down columns, with output bias added
after SUM. They use replicated token boundaries and the same bound native
communication/autograd reductions as attention. All parameter regions are
explicit `ParameterShardingContract` declarations. The existing training adapter
and [inference adapter](inference_design.md#tensor-parallel-cached-execution)
consume those facts independently; neither component imports engine policy.

The existing native communication adapter binds either implementation as a
whole forward/backward protocol. No additional package is installed or vendored.
The standard interfaces are available in the existing PyTorch 2.5.1 validation
environment; supported hardware and measured execution remain separate from
the catalogue declaration. Using official TP APIs does not by itself establish
communication/computation overlap or throughput on a supported NVIDIA GPU.

See [TP/SP construction and training](module_parallelism.md#attention-tp-with-default-sp),
the [PyTorch TP API](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html),
and its [Transformer tutorial](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html).

## Gated DeltaNet reference and FLA

`attention/gated_delta.py` is a separate mathematical family from softmax
attention. It provides `gated_delta` (PyTorch reference) and `fla_gated_delta`
(FLA chunk kernel) with the same parameters, initialization and pre/postprocessing.
Both start each complete sequence from a zero state. For each head, define
normalized SiLU query/key projections, SiLU values, learned negative log decay
`g = -exp(A_log) * softplus(a_proj(x) + dt_bias)` and
`beta = sigmoid(b_proj(x))`. The recurrence is:

```text
D_t = exp(g_t) * S_(t-1)
S_t = D_t + beta_t * outer(k_t, v_t - k_t.T @ D_t)
o_t = scale * q_t.T @ S_t
```

The output applies per-head RMSNorm, a SiLU output gate and a linear projection.
Q/K normalization uses `x / sqrt(sum(x*x) + qk_norm_eps)` in the wrapper, so
the FLA call disables its internal normalization. `scale` defaults to
`head_dim**-0.5`. The reference preserves FP64 for checking derivatives and uses
FP32 recurrence accumulation for lower input dtypes. Floating-point reduction
and chunking differences are expected.

This first subset omits short convolution, grouped value heads, padding masks,
packed sequences, CP and persistent decode state, and requires `dropout=0`.
It is not a drop-in checkpoint loader for an upstream full GatedDeltaNet layer.
The two TierWeave implementations exchange weights directly when configuration
and factory kwargs match. Future automatic precision alignment remains unimplemented.

```python
from functools import partial
from tierweave.modeling.gpt import GPTComponents, build_gpt
from tierweave.modeling.gpt.components import (
    gated_delta_attention, fla_gated_delta_attention,
)

reference = build_gpt(config, GPTComponents(attention="gated_delta"))
accelerated = build_gpt(config, GPTComponents(attention="fla_gated_delta"))
accelerated.load_state_dict(reference.state_dict())
# Optional matching widths/normalization/scale can be bound on either factory:
selected = partial(fla_gated_delta_attention, head_dim=64, value_head_dim=128,
                   qk_norm_eps=1e-6)
```

FLA requires a separately installed `flash-linear-attention` CUDA environment
providing `fla.ops.gated_delta_rule.chunk_gated_delta_rule`. The reviewed
[upstream source pin `4be5978`](https://github.com/fla-org/flash-linear-attention/tree/4be5978b2636e0d59d364931fb790b88c71ff3ec)
uses `[B,T,H,D]` tensors and no `head_first` argument. Its CUDA extra specifies
PyTorch ≥2.7, Triton ≥3.3 and Transformers ≥5.6.2,<6; follow its installation
instructions outside this repository. The adapter supports compatible NVIDIA GPUs, FP16/BF16 and key/value head widths in `{16,32,64,128}` on the current
CUDA device. Inputs and all parameters use explicit matching dtypes; autocast
is rejected. There is no dependency download, fallback, cache or inference engine.

## Additional MoE backends

These adapters call separately installed upstream libraries. No dependency
source, binary, submodule or installation hook is included in TierWeave. The
new dependencies below are documented rather than added to the base install or
new packaging extras. Importing the catalogue still imports none of them.

| Name | Computation and supported subset | Training binding |
| --- | --- | --- |
| `sonicmoe` | SonicMoE's public router/top-k/experts autograd function; local SwiGLU experts, FP16/BF16, NVIDIA GPU, optional expert bias, widths divisible by 16 | Ordinary functional adapter; no EP communication |
| `deep_ep_deepgemm` | DeepEP V2.6 expanded dispatch/combine plus DeepGEMM grouped BF16 forward and input-gradient GEMMs; weight gradients use per-expert FP32 PyTorch matmul; bias-free SwiGLU, widths divisible by 128 | `make_deep_ep_invocation_factory()` and `deep_ep_fused_implementations()` |
| `flash_comm` | FlashComm fused dispatch/FC1 and FC2/combine **forward**; backward explicitly replays native all-to-all and PyTorch experts; single-node BF16, NVIDIA GPU, bias-free SwiGLU, widths divisible by 128 | `make_flash_comm_invocation_factory()` and `flash_comm_fused_implementations()` |

All three select top-k logits and softmax over those selected logits. There is
no implicit auxiliary loss, capacity-based token dropping or full-expert
softmax. Top-k one has zero router gradient. Their reference is
`build_expert_parallel_moe(..., expert_factory=swiglu_mlp,
expert_signature="torch.swiglu_mlp.v1")` with matching expert count, top-k and
bias. Native EP defaults to GELU, so its default weights are **not** interchangeable
with these SwiGLU variants. Global expert IDs and complete two-dimensional
`router`, `experts.<id>.gate`, `up`, `down` weights are preserved. With a
[physical parameter layout plan](parameter_layouts.md), functional calls use
autograd-connected views of the already arranged weight storage and submit
packed gradients. Standalone calls and legacy plans retain differentiable
packing on each forward. Both paths preserve functional weight injection and
complete Muon matrix units. ScatterMoE supports the same layout mechanism for
its GELU expert weights and optional biases.
Casting/gate placement and reduction orders differ across implementations.

DeepEP's [shared routing implementation](../tierweave/communication/collectives/moe_routing.py)
provides the dispatch/combine adjoints. The
[DeepGEMM backend](../tierweave/modeling/backends/deep_gemm.py) supplies grouped
forward/input-gradient GEMMs, native alignment/contiguity and the explicit FP32 reference
weight-gradient formula; raw DeepGEMM out-parameter GEMMs do not provide autograd.
The component retains router/expert parameters and dispatch/compute/combine
composition, including conversion of DeepEP receive metadata into the per-call
row-to-expert layout; its training adapter retains buffer lifetime and completion.
This path does not use FP8/FP4
or claim a quantized recipe is numerically interchangeable with BF16. FlashComm
does not provide autograd for `EPOverlapKernels`; the wrapper's native backward
is deliberate and has extra compute/communication cost. It is not the older
`triton_dist.function.nvidia.ep_moe_fused` API, which has a separate global
context and different restrictions. None of these adapters promises an
end-to-end speedup; packing, reference gradients and control synchronization
must be included in benchmarks.

The reviewed dependency interfaces are:

| External dependency | Reviewed source/build requirements |
| --- | --- |
| `sonic-moe` (import `sonicmoe`) | [0.1.2 public API](https://github.com/Dao-AILab/sonic-moe/blob/0.1.2/sonicmoe/functional/__init__.py), `moe_TC_softmax_topk_layer`; [release requirements](https://github.com/Dao-AILab/sonic-moe/blob/0.1.2/pyproject.toml) include Python ≥3.12, PyTorch ≥2.7.1 and ≤2.9.1, CUTLASS DSL 4.4.2 and quack ≥0.3.11. The release reports `0.1.2.post1`; later main uses newer dependencies despite a similar version string. |
| `deep-ep` (import `deep_ep`) | [V2.6 source pin `091d508`](https://github.com/deepseek-ai/DeepEP/tree/091d508330867de3e77c00c2c1afda14bb6e1219), `EPBuffer`; this generation requires a supported NVIDIA GPU, CUDA ≥13.1, PyTorch ≥2.10 and NCCL ≥2.32.3/NCCL Gin. The old V1 `Buffer` API is not supported. |
| `deep-gemm` (import `deep_gemm`) | [2.9.4 source pin `09e7d8e`](https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf), `m_grouped_bf16_gemm_nt_contiguous` and `get_mk_alignment_for_contiguous_layout`; use the upstream DeepJIT/CUDA build on a supported NVIDIA GPU. |
| `flash-comm` (import `flash_comm`) | [Triton-distributed source pin `5faca68`, FlashComm subtree](https://github.com/ByteDance-Seed/Triton-distributed/tree/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/FlashComm); build its separate CUDA/CuTeDSL extension and use `flash_comm.ep_overlap.EPOverlapKernels`. Installing `triton` alone is insufficient. Follow that source revision's build requirements. |

Install each backend in an upstream-compatible environment; these constraints
are not a single environment lock. In particular, the reviewed SonicMoE release
and DeepEP V2.6 have different PyTorch requirements. Changing upstream revisions
requires rechecking their public API and rerunning GPU validation.

Local selection needs no distributed setup:

```python
from functools import partial
from tierweave.modeling.gpt import GPTComponents
from tierweave.modeling.gpt.components import build_sonicmoe

components = GPTComponents(mlp=partial(build_sonicmoe, num_experts=8, top_k=2))
```

For DeepEP, the application first initializes the matching native NCCL group,
sets its CUDA device and collectively creates the buffer. For example, with
an existing `ep_group: GroupSpec`, `ep_process_group` and bias-free `config`:

```python
import deep_ep
from functools import partial
from tierweave.modeling.gpt import GPTComponents, build_gpt, bind_component_contract
from tierweave.modeling.gpt.components import build_deep_ep_deepgemm_moe
from tierweave.training.adapters import (
    gpt_invocations, make_deep_ep_invocation_factory, deep_ep_fused_implementations,
)

buffer = deep_ep.EPBuffer(
    ep_process_group, num_max_tokens_per_rank=4096,
    hidden=config.hidden_size, num_topk=2, use_fp8_dispatch=False,
    explicitly_destroy=True,
)
components = GPTComponents(mlp=partial(
    build_deep_ep_deepgemm_moe, group=ep_group, process_group=ep_process_group,
    buffer=buffer, num_experts=8, top_k=2, max_tokens_per_rank=4096,
))
invocation_factory = make_deep_ep_invocation_factory()
implementations = deep_ep_fused_implementations()
model = build_gpt(config, components)
for block in model.blocks:
    bind_component_contract(block.mlp, "bfloat16", groups={"ep": ep_group})
calls = gpt_invocations(model, invocation_factory=invocation_factory)
# Configure matching BF16 ParameterSpecs; pass implementations to TorchBackend.
# Other components remain unbound until their recipes are selected explicitly.
# After every task/saved handle has retired and the engine/backend are drained:
# buffer.destroy()
```

FlashComm follows the same explicit setup pattern with caller-owned
`EPOverlapKernels`, matching `max_m`, `hidden`, `topk`, `num_experts`,
`local_world_size` and `ep_group`. Bind it via
`partial(build_flash_comm_moe, group=ep_group, process_group=ep_process_group,
kernels=kernels, num_experts=8, top_k=2)` and select the FlashComm adapter pair.
All ranks finalize `kernels` collectively only after work is drained.
Use `expert_alignment=EPOverlapKernels.cluster_tile_m` and
`num_worst_tokens=-1` (dynamic count polling). This wrapper supports at most
1024 experts and int32 upstream routing metadata; it converts top-k indices
at the kernel boundary. Each rank must supply at least one local token, and
each destination rank must receive at least one routed token. Collective checks
reject unsupported empty source/destination ranks before fused launches;
individual unused experts are allowed. Positive fixed `num_worst_tokens` is
rejected because under-allocation in that upstream mode can overrun storage.
The source and destination checks add collective/control overhead.

Both distributed adapters declare completion-ordered whole forward/backward
protocols, including recomputation. They retain borrowed contexts and check
identity, group and device bindings. DeepEP calls explicitly join communication
to the calling stream before returning; FlashComm includes the post-push barrier
and reduce. Failed training phases drain the CUDA device before releasing
retained state. Direct module calls outside these adapters do not provide that
failure cleanup. They do not create groups, destroy resources or recover failed
distributed operations. The native-only adapter rejects their declarations.

One atomic execution unit uses one declared group and the selected adapter's
supported backend(s). Native modules can share that group; mixing DeepEP,
FlashComm and TE inside one atomic unit requires a dedicated combined adapter
or separate execution units. Calls sharing external buffers must not overlap
across engines/streams. Reserve their persistent memory outside TierWeave's
parameter arenas and include it in available-memory planning. Router gradients
require SUM over router replicas; expert gradients reduce only across replicas
of the same global expert. Retain/recompute and first-order backward are
supported; autocast, tensor subclasses and `torch.compile` are rejected.

## Initial optional integrations

| Registered name | Actual implementation | Preserved parameter recipe and limits |
| --- | --- | --- |
| `attention/flash_attn` | FlashAttention-2 public packed-QKV autograd API | Same `qkv` and `projection` names and initialization as SDPA. NVIDIA GPU, FP16/BF16 projections, head dimension at most 256; dimensions above 192 require dropout zero. This wrapper has no CP or cache. |
| `attention/flash_attn4` | FlashAttention-4 public CuTe autograd API | Same QKV/projection recipe. NVIDIA GPU, FP16/BF16, head dimension 8..128 divisible by 8, dropout zero, input on current CUDA device. No CP or cache in this local wrapper. |
| `attention/te_context_parallel` | Transformer Engine 2.21 public `DotProductAttention` | Complete QKV/projection parameters. Explicit NCCL group, DualChunkSwap shards, FP16/BF16, dropout zero; `p2p`, `all_gather` or `a2a`. Dedicated completion adapter; no FP8 or inference. |
| `norm/torch_rms_norm` | Installed PyTorch `nn.RMSNorm` | Same scale parameter as reference RMSNorm. Native reduction/casting can differ; whether PyTorch uses a fused kernel is version/device dependent. |
| `norm/liger_rms_norm` | Liger RMSNorm with Llama casting, unit scale initialization and zero offset | Same scale parameter. Requires matching input/weight dtype. `in_place=False` prevents overwriting the incoming gradient. |
| `mlp/liger_swiglu` | Liger SiLU-and-multiply autograd Function between ordinary Linear layers | Same `gate`, `up`, `down` parameters and initialization. Fuses activation/multiply; it does not fuse all three GEMMs. Backward may reuse private gate/up intermediates. |
| `mlp/scattermoe` | ScatterMoE 0.3 route layout and grouped expert linear functions | Same selected-top-k softmax, GELU experts and global expert IDs as the single-rank EP reference. No auxiliary loss, token dropping or EP communication. Matching explicit input/parameter dtypes; no CUDA autocast. |

The `flash_attn` and `flash_attn4` registrations select local FA2 and FA4 wrappers;
neither automatically enables CP. The standard upstream
[FA2](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_interface.py)
and [FA4](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/interface.py)
entry points do not take a process group or orchestrate cross-rank communication.
Existing integrations can supply that orchestration: Transformer Engine's
[FlashAttention backend](https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/pytorch/attention/dot_product_attention/backends.py)
routes supported configurations through CP with an explicit group and
communication policy. `te_context_parallel` uses this public TE dispatcher:
TE chooses an installed compatible FlashAttention or cuDNN implementation.
It does not promise FA4 specifically, mutate backend environment switches, or
fall back to the repository's reference CP. See [TE CP setup](module_parallelism.md#transformer-engine-cp).

FA4's reviewed [public training API](https://github.com/Dao-AILab/flash-attention/blob/fa4-v4.0.0.beta28/flash_attn/cute/interface.py)
has no dropout argument and returns `(output, logsumexp)`. The wrapper validates
that return contract and forwards PyTorch's deterministic setting. The supported
subset is intentionally narrower than all upstream hardware/head-size variants.
TE is restricted to the reviewed 2.21 release family for its communication and
completion contracts. Quantized initialization, FP8 execution and calibration
contexts are rejected instead of adding hidden precision state.

TE's core has no trainable parameters or registered buffers in this mode, but
retains upstream dispatch metadata and an empty `core_attention._extra_state`
checkpoint entry. QKV/projection parameter compatibility does not imply identical
full `state_dict` keys. ParameterStore still owns only the complete parameters;
the wrapper neither caches weights nor introduces KV state.

The [native TE backend](../tierweave/modeling/backends/transformer_engine.py)
owns optional loading, native core construction, precision/device checks and
the complete TE call with auxiliary-stream ordering. The component retains the
`core_attention` child, QKV/output parameters, model shape checks and CP layout
declarations. Training invocation/recompute, resource retention and completion
remain in the [TE adapter](../tierweave/training/adapters/transformer_engine.py).
The source separation leaves the registered capability and fused CP protocol
unchanged.

All external backends reject unsupported local/distributed tensor inputs instead
of invoking implicit DTensor communication. They use the ordinary functional
parameter-injection path with complete parameters and no persistent weight caches;
TE CP additionally uses its explicit communication/completion adapter. Optional
libraries with asynchronous communication, mutable precision state or different
buffer semantics require dedicated adapters.

Liger wrappers require nonempty strided tensors and validate the configured
normalization width before launching a kernel. They currently declare first-order
autograd with one backward per forward, matching retain/recompute execution.

ScatterMoE keeps every expert matrix as a separate complete two-dimensional
optimizer unit. Each forward differentiably packs these matrices for the
grouped kernels; recompute packs the currently injected weights again. This
preserves Muon's complete-matrix boundary and prevents stale packed weights
after updates/offload. Packing adds memory traffic and allocation, so the wrapper
does not promise an end-to-end speedup. Its default expert count is four with
top-k two; use `partial(build_scattermoe, num_experts=..., top_k=...)` to change it.
At top-k one the selected softmax equals one, retaining the reference's zero
router-gradient behavior.

The implementation interfaces are based on the upstream
[FlashAttention packed-QKV API](https://github.com/Dao-AILab/flash-attention),
[Liger RMSNorm](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/transformers/rms_norm.py),
[Liger SwiGLU](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/swiglu.py)
and [ScatterMoE functional expert API](https://github.com/shawntan/scattermoe/blob/2d15f319232892ce9389c437fc7c045dd9bc68d4/scattermoe/parallel_experts.py).
Selected dependencies must provide those APIs; an import/ABI failure preserves
its original cause and never silently selects a baseline.

## Select and train

Optional extras are separate from the base installation:

```sh
pip install -e '.[flash-attn,liger]'
# Or, separately:
pip install -e '.[scattermoe]'
```

Additional optional installations (use a CUDA/PyTorch combination supported by
the upstream packages):

```sh
pip install -e '.[flash-attn4]'
pip install -e '.[transformer-engine]'
```

The FA4 distribution is `flash-attn-4`, distinct from FA2's `flash-attn`;
upstream also provides a `[cu13]` extra for CUDA 13 installations.

Install/build them in an appropriate CUDA environment following upstream
requirements. These factories do not select a device, move weights or create
process groups; optional library imports may perform their own initialization.
ParameterStore still owns compute-weight dtype,
residency, master weights and optimizer state.

```python
from tierweave.modeling.gpt import GPTComponents, build_gpt

model = build_gpt(config, GPTComponents(
    attention="flash_attn", norm="liger_rms_norm", mlp="liger_swiglu",
))
```

This selection uses the RMSNorm/SwiGLU architecture. To compare implementations,
use the same architecture with `attention="sdpa"`, `norm="rms_norm"`,
`mlp="swiglu"`, and load the same matching weights. Changing GELU to SwiGLU
changes the model; selecting a different kernel for the same operation does not
establish bitwise identity across precision/reduction recipes.

## Bind a precision recipe before training

Construction attaches the registered `ComponentInfo`; it does not select a
precision contract. Select contracts before creating `gpt_invocations`, using
the intended execution/storage precision instead of examining the freshly
initialized parameters. This example selects BF16 for a default local model:

```python
from tierweave.modeling.gpt import build_gpt, bind_component_contract
from tierweave.training.adapters import gpt_invocations

model = build_gpt(config)
bind_component_contract(model.embedding, "int64-bfloat16", mode="training")
for block in model.blocks:
    for component in (block.attention_norm, block.attention, block.mlp_norm, block.mlp):
        bind_component_contract(component, "bfloat16", mode="training")
bind_component_contract(model.head.norm, "bfloat16", mode="training")
bind_component_contract(model.head.projection, "bfloat16", mode="training")
calls = gpt_invocations(model, activation_policy="recompute")
# Supply int64 token IDs; configure each ParameterSpec(dtype="bfloat16").
# ParameterStore owns the eventual compute weights and their placement.
```

`bind_component_contract` returns a `BoundComponentContract` containing the
selected record, mode and actual group mapping. It does not call `.to()`, enable
autocast, change `module.training`, initialize communication or run a precision
comparison. It intentionally does not infer a record from construction-time
parameters: the eventual ParameterStore compute weights can have a different
dtype from the model's initial tensors. Direct module execution still requires
the caller to supply compatible tensors and parameters.

For a communicating component, pass the actual group explicitly, for example
`bind_component_contract(block.mlp, "bfloat16", groups={"ep": ep_group})`.
The bound `GroupSpec` must match the one already attached by its factory. The
native process-group handle stays on the module; it is not passed as a contract
field. Omitting `groups` can reuse the component's single existing group, but
does not create one. Choose the corresponding invocation/completion adapter as
shown above for DeepEP, or in [module parallelism](module_parallelism.md) for
native CP/EP and TE.

Training adapters carry selected recipes into their precision profile and plan
identity. They check storage/parameter-gradient declarations and runtime injected
weight dtypes, the selected autocast policy, and relevant communication bindings.
When the component itself is an execution boundary, they also validate its
activation/output-gradient inputs and forward/input-gradient outputs. Within a
larger composite invocation, component facts are namespaced; the adapter does
not infer the composite's hidden activation dataflow. Only outermost selected
components contribute when a selected component contains another selection.
Changing a selection after adapter construction requires rebuilding the adapter
and plan. Unselected components retain the existing adapter behavior; they are
not assigned a guessed contract.

These declarations provide queryable precision choices. The caller selects and
binds a contract. Numerical evidence for a particular implementation, workload
and device comes from running a comparison under the
[benchmark rules](development/optimization.md#benchmark-comparison-rules).

## Register another implementation

Start with the [extension rules](development/design.md#register-extensions-with-their-owners)
and the nearest [family file](../tierweave/modeling/gpt/components/README.md#family-file-format).
The local example below preserves the existing slot interface. For changes
to the objective or participant groups, see the
[MoE and Attention examples](#when-a-registration-needs-companion-changes).

```python
from tierweave.core.precision import AdapterComputePrecision
from tierweave.modeling.gpt import ComponentContract, register_component

bf16 = ComponentContract(
    name="bfloat16", modes=("training", "prefill", "decode"),
    forward=AdapterComputePrecision(
        "my_kernels.rms.forward.v1",
        inputs={"activation": "bfloat16", "weight": "bfloat16"},
        outputs={"activation": "bfloat16"},
        guarantees={"normalization_arithmetic": "backend_defined"},
    ),
    backward=AdapterComputePrecision(
        "my_kernels.rms.backward.v1",
        inputs={"output_gradient": "bfloat16", "activation": "bfloat16", "weight": "bfloat16"},
        outputs={"input_gradient": "bfloat16", "weight_gradient": "bfloat16"},
        guarantees={"normalization_arithmetic": "backend_defined"},
    ),
    communication=(), autocast="disabled",
    constraints=("Matching BF16 activation/parameter dtype; autocast disabled.",),
)

@register_component(
    "norm", "my_norm", modes=("training", "prefill", "decode"),
    backend="my_kernels", dependencies=("my-kernels",),
    devices=("cuda",), dtypes=("bfloat16",),
    contracts=(bf16,),
    parameter_schema="rms_norm.weight.v1",
    constraints=("Local tensors; first-order backward only.",),
)
def my_norm(config):
    from my_kernels import make_norm
    return make_norm(config.hidden_size, eps=config.norm_eps)
```

The decorator preserves the callable and never constructs a module. The old
two-argument form still works and conservatively declares training only, with
`contracts=None`. A registration with explicit contracts must cover every mode;
each training record must include backward computation and backward protocols
for its communicating groups. State only guarantees the implementation provides.
`get_component_info(kind, partial(registered_factory, ...))` exposes the original
declaration; explicit bound arguments still have to satisfy its constraints.
Aliases with identical declarations remain usable as callables. Conflicting
capabilities on aliases require selection by name. Unregistered callables remain
usable and have unknown metadata rather than inferred capabilities.

`GPTBuilder.component()` attaches the selected declaration to the module.
`gpt_invocations` checks it, including nested/per-layer components and custom
invocation factories, and rejects declarations that omit training. Direct calls
to factories preserve their original behavior and do not automatically attach
this construction metadata; a hand-built module can explicitly attach the
registered info as `_tierweave_component_info` before selecting a contract.
Hand-built or unregistered modules retain their author's adapter obligations.
Neither `.eval()` nor a prefill tag can substitute
for an explicit inference interface.

Larger fusions such as residual+norm and norm+MLP belong in the existing Block
factory. Linear+cross-entropy needs an explicit head/loss training boundary.
Ring/USP and unsupported distributed variants still need explicit completion
and group adapters; these are not implied by registering a library name.
TE CP, DeepEP and FlashComm have dedicated adapters for the subsets documented
above. The initial local [inference engine](inference_design.md) has its own
explicit cache contract and does not reuse these training communication adapters.

## When a registration needs companion changes

These two examples describe how to develop new components. The proposed
variants are not built-ins.

### MoE with a load-balancing loss

Register the factory with `@register_component("mlp", ...)` in `ffn/`. Start
from the [MoE family](../tierweave/modeling/gpt/components/ffn/moe.py). Document
the routing probabilities, tokens counted, normalization and coefficient.
Give a training comparison that includes the new objective its own operation
ID, even if the hidden states match an existing implementation.

The default `mlp` slot returns one hidden-state tensor. Returning a pair
would break the residual addition and the
[functional training adapter](../tierweave/training/adapters/functional.py).
Use a compatible [Block and Model](gpt.md#compose-blocks-and-models) and
explicitly carry the differentiable contribution through the training adapter
to the objective. Training owns the weighting and accumulation. Count each
contribution once across microbatches and recomputation. Avoid a mutable
module-level loss accumulator.

If the loss needs global token statistics, declare the reduction and
[trace its group](#trace-a-components-communication-groups).
Check the loss and router gradients against an independent reference.
Include cases with a zero coefficient and with recomputation.

### Attention with a new parallel layout

Register `@register_component("attention", ...)` alongside
[softmax Attention](../tierweave/modeling/gpt/components/attention/softmax.py)
when the equation is unchanged. For a new mathematical family, add a sibling
file in `attention/`. Specify local input and output layouts, global positions,
parameter shards and how backward combines contributions. Declare cached
inference support separately. For example, a different K/V exchange over
the same CP ranks can reuse the group while changing the protocol signature.

### Trace a component's communication groups

For **any component that communicates**, record which groups it uses and
which setup and binding sites change. Follow the group from declaration to use.

1. **Declare the protocol.** In [`ComponentContract.communication`](#precision-and-communication-contracts),
   give each logical group slot its adapter, payloads and versioned forward
   protocol. For training, include backward and account for communication
   repeated during recomputation.
2. **Resolve the participants.** Reuse a group if its membership, rank order
   and roles match. Otherwise update the caller's topology and supply the same
   complete `GroupRegistry` on every rank before `ProcessGroups.create`.
   Determine parameter replica groups and optimizer partitions separately.
3. **Bind during construction.** Pass the `GroupSpec` and native handle to the
   factory. See `training_topology` and `build_local_model` in the
   [training example](../examples/training/distribution.py). Expose the
   [module declarations](module_parallelism.md#module-communication-declarations).
   `bind_component_contract` checks the logical mapping. Group creation stays
   outside `forward`.
4. **Check execution.** The [native training adapter](../tierweave/training/adapters/parallel.py)
   accepts one outer participant group per atomic invocation. Split independent
   groups into separate invocations or supply a dedicated adapter when needed.
   Reuse existing collectives where possible. Verify ordering and completion
   across ranks, rejection of incorrect bindings, and agreement of outputs and
   gradients with the reference.
