# Inference adapters

Adapters translate model computations to the inference engine's explicit
execution contract. Models do not implement an engine or depend on its cache
allocator. Start with [gpt.py](gpt.py) for the reference GPT or
[functional.py](functional.py) for another Torch model.

| File | Responsibility |
| --- | --- |
| [functional.py](functional.py) | `TorchModelAdapter`: prepared parameter/buffer injection, explicit cached calls and optional computation-resource ownership |
| [guards.py](guards.py) | Internal `PreparedModelGuards`: model structure/configuration/layout snapshots, attribute-access plans and warm checks |
| [gpt.py](gpt.py) | `gpt_adapter`: GPT limits, component precision admission and cache/computation backend selection |
| [pipeline.py](pipeline.py) | `gpt_pipeline_adapter`: explicit local GPT stage admission, global pipeline schema and hidden-boundary width |
| [__init__.py](__init__.py) | Public adapter factories without eager tensor or optional-kernel imports |

The [shared injection mechanism](../../runtime/backends/module.py) preserves
ordinary module hooks and restores tensor slots after failures. Training uses
the same mechanism with its own gradient, replay and mode policies. Inference
adapters accept fixed eval models and frozen computation buffers. Instances of
[inference cache backends](../backends/README.md) and
[modeling computation backends](../../modeling/backends/README.md) enter adapter
`nbytes` and close only after engine completion. External-library caches are
documented separately.

`TorchModelAdapter(..., supports_score_full=True)` also accepts a complete
batch starting at position zero. Its `call_kwargs` receives `positions=None`
and `cache=None`. A score-only model can declare `cache_specs=()` and run on
an `InferenceEngine` with `num_pages=0`. The adapter skips the cache-backend
factory for that capacity and still prepares model computation resources.
GPT declares this capability for stages whose attention components support
uncached forward, including native TP attention. Explicit paged-only FlashInfer
attention requires the cached `score` entry point.

An optional `prepare_weights(lease)` setup hook consumes already loaded real
weights. `TorchModelAdapter` forwards it to prepared compute resources through
runtime's device-bound preparation helper; the engine confirms completion before
releasing its probe lease. After the empty KV cache exists, an optional
`prepare_decode(lease, cache)` call prepares model graphs against both real
resources. Failure to confirm completion retains the owner and lease. GPT's `compute_graph_rows`
prepares bounded FlashInfer Linear/MoE math variants with borrowed weight/scale
storage. Native math remains in modeling; the adapter owns a
[prepared computation backend](../backends/computation.py) that manages native
graph resources and delegates CUDA capture/replay mechanics to runtime.

The engine first calls optional
`resolve_execution(device_operations, num_pages=..., page_size=..., max_batch_size=...)`.
It resolves automatic implementations without allocating native resources and
returns an immutable tuple for setup agreement. GPT delegates native eligibility
checks to its backend, freezes the choice for that capacity, then prepares only
the selected resources. A changed device or capacity requires another adapter;
this hook never runs on warm invocations. Direct preparation callers resolve
GPT cache backend choices before calling `prepare`, including explicit choices.

`memory_requirements(num_pages=..., page_size=...)` supplies byte counts or
`None` before resource preparation. Frozen buffers use their target dtype and
are counted once per identity. A custom `describe_memory` callback can declare
additional prepared backend storage; absent declarations for custom preparation
hooks remain unknown. Names must be distinct and nonempty, and counts must be
nonnegative integers. A `host.` prefix declares persistent CPU placement;
other entries describe execution-device storage. The callback performs no tensor allocation, native-device
query or optional-kernel loading. It runs only for setup/inspection, never in
forward or warm guards. Before execution selection, automatic backend/graph
storage is explicitly unknown. Engine setup resolves the choice before enforcing
its memory budget, so selected buffers are counted before allocation.

Adapters that declare `memory_depends_on_batch_size = True` receive the plan's
`max_batch_size` in `memory_requirements`. This lets GPT preview the
[shared-prefix index capacity](../backends/README.md) before selection.
Direct inspection without this argument uses the resolved batch limit, or
the physical page count if selection is still pending. After preparation,
`engine.max_batch_size` is a read-only property backed by that plan.

GPT declarations deduplicate compatible cache geometries and prepared compute
instances. FlashInfer Attention uses the backend's own workspace/metadata sizing
functions for both preview and allocation. Native scratch and derived layouts
with no declared size stay unknown; prequantized FP8 computation borrowing its
canonical weight slots does not add a derived copy. These declarations feed
the [engine resource plan](../engine/README.md); runtime `nbytes` continues to
describe resources actually prepared by this adapter.

`parameter_dtypes` maps canonical model parameter names to their individual
physical dtypes, including packed weights and scales. The optional constructor
`dtype` supplies a default cast for ordinary FP16/BF16/FP32 parameters; explicit
per-parameter entries override it, and raw FP8/integer slots retain their dtype.
There is no global adapter dtype. `output_dtype` validates computation outputs and
`cache_dtype` selects KV storage independently. A single ordinary parameter dtype
can supply their defaults; multiple ordinary dtypes or no ordinary floating
parameters require explicit values. Frozen
buffers preserve their source dtypes unless `buffer_dtypes` explicitly overrides
their canonical names. GPT reads each quantized component's explicit storage
declaration to preserve its scales when configuring a dense default. Other
model adapters supply their own per-parameter overrides; no scale names are
inferred. Input/output representations and encoded-activation scale kwargs
remain component/kernel contracts, not a generic tensor-bundle protocol.

`prepare_compute(device_operations)` optionally returns a resource with
`bind(lease)`, `nbytes` and `close()`. The generic adapter supplies its live weight
lease during the call and owns cleanup, without discovering model-family kernels.
GPT creates `PreparedComputation` to bind selected attention, FFN and vocabulary-head
projections and complete fused MoE computation through `bind_component_kernels`.
Their native implementations live in `modeling/backends`; the computation
backend passes the prepared device to their constructors and owns their native
preparation and retirement. GPT retains model discovery, capability admission
and canonical weight mappings. Modeling declares requirements but does not import inference. Derived weight
preparation, sharing and invalidation follow the
[low-precision lifecycle](../../../docs/inference_design.md#internal-low-precision-computation).

Configure backend resources through the existing adapter entry point:
`gpt_adapter(model, backend_options={"flashinfer": {"workspace_bytes": 64 << 20}})`.
The adapter copies both mappings at construction, rejects options unrelated to
selected or automatically eligible backends, and shares compatible layers'
backend instances. The separate `decode_graph_batch_sizes` model option selects bounded shapes
against declared serving capacity before preparing backend wrappers. Workspace validation
and defaults remain in the backend; FlashInfer attention defaults to 32 MiB per
prefill/decode workspace.
Model components declare implementation and computation requirements only.

GPT's default `auto` Attention prefers FlashInfer for eligible local cached
execution and retains SDPA otherwise; explicit `sdpa` and `flashinfer` choices
remain fixed. The reference local dense eval model can declare complete single-token forward
capture with paged attention. The adapter checks its original composition,
activation precision, hooks, compilation and static schema, then requires a
selected FlashInfer backend for every layer. `decode_graph_batch_sizes=()`
disables the model graphs. An explicit component graph selection has its own
calculation boundary. The engine binds the store's weight residency before
selection. Whole-model graphs borrow resident weights, while a store with
temporarily retained weights uses ordinary execution. Compiled modules and
model-parallel automatic selection remain outside this policy. See the
[selection contract](../../../docs/component_backends.md#flashinfer-cached-attention)
and [graph options](../../../docs/native_graphs.md#flashinfer-decode-and-prepared-computation).

`gpt_adapter(..., head_graph_shapes=((batch, query_tokens), ...))` prepares a
bounded set of local baseline vocabulary-projection graphs before serving.
This reuses computation-kernel binding and runtime native replay; other shapes
use ordinary math. Each decode uses a single selected capture boundary.
Known buffers and unknown native graph allocation are separately reported.
See [native computation graphs](../../../docs/native_graphs.md) for restrictions
and lifecycle.

Distributed admission binds the model's explicit group, native process-group
handle, component communication signatures and
[`ParameterShardingContract`](../../core/parameter_sharding.py) declarations.
It keeps weight shards, input/output token layout and local KV-head geometry in
one prepared description. Native TP uses local weight/KV-head shards; EP uses
declared complete-expert ownership. Both preserve replicated tokens and logits
with complete sequence history, and can share one native group and handle.
SP and CP execution are rejected rather than converted implicitly. A local
`KVCacheSpec.num_heads` always describes the storage actually allocated on that
rank; a global head count must not be substituted for it.

One model call becomes an explicit completion-ordered fused runtime operation;
the engine executes its certified graph and owns cache publication. The native
completion implementation lives in the inference backend and covers only the
admitted synchronous/current-stream collective behavior. Other communication
libraries need their own completion adaptation. Inference does not reuse
training's autograd/replay adapter or import training code.

The guard owner in [guards.py](guards.py) captures the module snapshots,
explicit configuration requirements, hooks and layout declarations used by warm
checks. The adapter reuses those prepared layout records when binding physical
parameter packs. Parameter injection, frozen computation buffers and native
kernel resources keep their existing adapter/runtime owners. Guard preparation
and checking stay together; extracting the owner does not rediscover the model
on warm calls or cache a successful check indefinitely.

Adaptation discovers module declarations once. Warm guards still check binding
and process-group lifetime, while each engine call agrees current inputs and
admission with its peers. The same checks apply before a prepared whole-model
decode. Group ownership remains with the caller; rebuilding an
adapter is required when its group, layout or computation contract changes.
Canonical weight loading uses local parameter shapes and never infers checkpoint
resharding. See the [engine's collective-call contract](../README.md#distributed-execution)
for ordering, cache rollback and failure limits.

One prepared adapter belongs to one engine. Rebuild it after topology, parameter
schema, binding, layout, hook or guarded configuration changes. Ordinary module
calls use prepared slots; custom attribute implementations retain Torch's full
functional-call fallback.

`parallel=None` selects local execution. A model-specific adapter can supply
the immutable `DistributedExecution(group, process_group, rank, signature)`
to `TorchModelAdapter`; `gpt_adapter` prepares it from the model's explicit
component and parameter-sharding declarations. This native protocol admits
replicated token/logit boundaries and complete context, with each cache spec
describing the component's local head storage. The signature is rank-independent
computation/layout metadata, not a checkpoint content hash. Callers must load
shards and replicas of the same complete model version. EP additionally supplies
a rank-independent `schema` normalized from explicit expert ownership.

`gpt_pipeline_adapter` reuses GPT precision admission, kernel preparation and
parameter injection for the module returned by `build_pipeline_gpt`. Its
`PipelineExecution(layout, stage, hidden_size)` names the shared placement
contract; global schema agreement permits different local parameter/cache keys.
`TorchModelAdapter.output_width` defaults to the vocabulary size; PP uses the
hidden width on intermediate stages while preserving full-model token limits.
Output shape follows the explicit `[batch, query]` positions, so later stages
can consume hidden tensors. Guarded stage metadata and layout identity cannot
change after adaptation. There is no separate pipeline injection mechanism.

## Model guards

Configuration guards cover explicit computation and preparation requirements:
known Torch implementations' mathematical fields (for example RMSNorm epsilon,
Embedding renormalization and GELU approximation), declared forward-effect
attributes, cache identities/static declarations, and attributes selected by the
adapter. `gpt_adapter` additionally guards GPT configuration and admitted Liger
RMSNorm settings. Layout, binding, topology, mode, hooks, buffer mutation and
backend metadata retain their separate guards.

There is no blanket scan of scalar fields or public frozen dataclasses.
Diagnostic counters, log levels and unrelated immutable records may change.
Custom computations, including subclasses of known Torch modules, must name
their additional configuration through `guard_attributes`, for example
`guard_attributes=(("", "scale"), ("network", "config"))`. Empty paths address the
root module; other paths address registered submodules. The option is accepted
by both `TorchModelAdapter` and `gpt_adapter`. Values must be immutable scalars,
tuples or frozen dataclasses containing such values. Guards compare types and
values recursively through tuples. Frozen records must retain their identity
at every nesting level.

Attribute owners, current values and configuration comparison modes are resolved
at adapter construction. An
existing forward-effect declaration contributes its explicit attribute names,
even if its original RNG proof is no longer valid; inference does not reuse that
proof. Ordinary metadata and forward attributes use prepared instance/class
lookup plans. Shared guards check the relevant raw class attributes and method
resolution order; unchanged missing attributes need only direct dictionary
lookups. Class changes invalidate this access shortcut, then normal lookup
compares the effective value against the original expectation. They do not
automatically reject a model whose guarded values remain unchanged. Descriptors,
custom attribute handlers and registered-slot collisions retain normal lookup.

Python methods must retain both their function and their receiver. Repeated
lookups on the same instance are valid. Binding the same implementation to
another instance can change the weights it reads, so admission rejects that
change before ordinary execution or graph replay. Callable wrappers must also
keep their own identity and any declared method binding.

After successful local whole-model capture, a hook-free model with ordinary
Python attribute lookup can reuse a validated set of bindings. On supported
CPython/PyTorch builds the adapter checks dictionary revisions for the module
namespaces and registries, along with the current classes and hook maps.
A change sends the current call through full admission before it can touch
KV. Parameter geometry is checked separately because a tensor can change
shape without replacing its registry entry. Adapters with dynamic providers
or without a dictionary revision facility use the regular checks.

Each eligible adapter keeps one current set of binding checks. After ordinary
parameter injection restores the original references, a successful full check
records the new registry revisions. If the model passes validation but the
adapter can no longer establish reliable revision checks, subsequent calls use
full validation. The current call can still use its prepared decode graph if its
operands match. See the [proposed recovery after a serving transition](../../../docs/inference_design.md#proposed-recovery-of-fast-model-checks).

Static layout declarations reuse their prepared result while the declaration
reference and absence of a provider remain valid. Dynamic providers are queried
on every check. Empty registries and hook maps avoid temporary iterators, but
nonempty maps still check live order and object identity. Parameter shapes,
mode, guarded configuration and computation-buffer mutations remain checked;
these plans do not make all validation constant-time or cache a successful check
indefinitely. Weight versions, live leases and completion remain per-execution
contracts. Authors remain responsible for declaring custom computation settings
and not mutating unguarded math or weights; the adapter cannot infer arbitrary
Python forward semantics.

See the [parent guide](../README.md),
[inference contract](../../../docs/inference_design.md) and
[development rules](../../../docs/development/README.md).
