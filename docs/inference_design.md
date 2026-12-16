# Inference and explicit cache state

Cached GPT execution, TP/EP/PP serving and DP replica routing support retained sessions
for multi-turn agent inference. They reuse model computation, `WeightStore`, `PinnedPool`, `TorchBackend`
and `Executor`. Training and inference remain independent sibling consumers.

## Ownership

| Layer | Responsibility |
| --- | --- |
| Modeling | Declare cache contents/schema and state identities; implement position, mask and cache read/write semantics; compose producers and consumers across layers. |
| Inference | Own requests, sequence identities, valid lengths, page assignments, admission and batching; pass explicit views; commit or roll back after completion. |
| Runtime | Own compute-weight backing, readers and publication, physical buffers, streams, transfers and actual completion. It does not interpret tokens or decide prefix reuse. |

`WeightStore` manages computation weights. Master weights, gradients and optimizer
state remain training-owned. Inference can borrow an existing resident/retained
store; its default store snapshots the supplied model at version zero. The
caller's parameters, gradients, device and training flag are not changed.

The [inference source map](../tierweave/inference/README.md) organizes these
owners by function. `engine.execution` coordinates one cached call and its
completion/rollback; `engine.graph` constructs and certifies the shared runtime
graph. `state.cache` owns logical sequence/page state and append reservations.
`engine.resources` prepares local capacity accounting and an allocation-free
execution preview from the same graph builders.
`serving.scheduler` owns request/session scheduling, `serving.worker` executes
distributed leader commands, and `serving.routing` chooses DP replicas. Shared generation
records and handles live in `serving.generation`. Model admission and prepared
guards remain in `adapters`; native execution resources remain in `backends`.
Public imports use `tierweave.inference`; internal code imports these owning
leaf modules directly.

## Execute cached GPT

```python
import torch
from tierweave.modeling.gpt import GPTConfig, build_gpt
from tierweave.inference import InferenceEngine, gpt_adapter

# Random weights for an executable correctness example.
model = build_gpt(GPTConfig(vocab_size=128, max_seq_len=128)).eval()
with InferenceEngine(gpt_adapter(model), device="cpu", num_pages=64, page_size=16) as engine:
    engine.create("conversation")
    engine.prefill(("conversation",), torch.tensor([[1, 2, 3]], dtype=torch.long))
    logits = engine.prefill(("conversation",), torch.tensor([[4, 5]], dtype=torch.long))
    token = logits[:, -1].argmax(-1, keepdim=True)
    logits = engine.decode(("conversation",), token)
    engine.release("conversation")
```

Prefill and decode are two entries of one `InferenceEngine`, sharing state and
execution. It consumes an `InferenceAdapter`, not a GPT or Torch module.
`gpt_adapter` performs model/component admission; `TorchModelAdapter` can adapt
other modules with explicit limits and state declarations. Both take CPU int64 `[batch, query_length]` tokens and sequence IDs,
and return CPU `[batch, query_length, vocab]` logits after completion. Decode
requires query length one. Rows share a query length but may have different
committed history lengths. There is no inferred padding or sequence splitting.

Serving uses `engine.generation_step(sequence_ids, tokens, phase=..., rows=...)`.
`GenerationRows(greedy=(...), sample=(...))` gives increasing, disjoint batch
row indices. The leader receives int64 IDs for greedy rows and last-position
scores for stochastic rows as a pair of CPU tensors in the requested row
orders. Each empty part is `None`. All rows complete the model forward and
advance KV, including intermediate prefill rows that request no output.
Device argmax preserves first-index ties. A negative ID marks a nonfinite
greedy row, which serving rejects if the request is still live.

For token scoring, call `engine.score(sequence_ids, tokens, selection=..., phase="prefill")`.
A `ScoreSelection` specifies ordered `(batch_row, query_offset)` pairs within this
append. A position may appear more than once. The engine advances the same KV
transaction as ordinary prefill or decode. Each rank supplies the same
selection. The replica leader receives a `TokenScores` result on the host.

For a complete batch, `engine.score_full(tokens, selection=...)` gives each
row its own causal context starting at position zero. It uses the same
selection, output transfer and weight-version agreement as incremental
scoring. It runs without sequence IDs, cache writes or a reservation. Choose
`num_pages=0` when constructing a scoring-only engine to omit persistent KV
storage. The full forward still computes the keys and values needed for
attention and uses the configured batch-token and memory budgets.

| Selection for N positions | Returned values | Returned token IDs |
| --- | --- | --- |
| Positions only | Raw logits of shape `[N, vocab]` in the model output dtype | None |
| One token ID per position | FP32 log probability of each specified token, shape `[N]` | None |
| `top_k=k` | FP32 log probabilities, shape `[N, k]` | Corresponding int64 IDs |

Both log-probability modes normalize over the full vocabulary. The temperature
must be in the positive normal FP32 range. Raw logits use the default
temperature of one. For a causal LM,
to score token `x[t+1]` on a fresh sequence, select query position `t` and
request token ID `x[t+1]`. The model computes its usual logits on device.
Selection takes place there before host download. The
[on-policy distillation example](../examples/opd/README.md) uses this path
to request exactly one teacher score per student response token.

The model must already be in eval mode, with fixed structure and computation
settings throughout the engine lifetime. Cached execution enters
`torch.inference_mode` on the runtime worker. Direct engine calls require a serial
owner. CPU downloads and Python scheduling are deliberate first-stage limits.
Configuration guards target explicitly declared computation, layout and prepared
state; diagnostic counters and unrelated records are allowed to change. Custom
settings can be named with `guard_attributes`; see the
[adapter contract](../tierweave/inference/adapters/README.md).

For an existing store, pass `weights=store` and `model_version=version` to the
engine. Pass optional `parameter_names={unique_model_parameter_name: store_key}`
and per-parameter `parameter_dtypes` to `gpt_adapter`. Tied aliases retain
their identity. Physical shapes, each dtype, version and resident/retained availability are
checked; a live lease covers every computation and is released after completion.
Whole-model decode graphs require resident weights. A retained weight slot can
return to its pool between calls, so automatic selection uses ordinary model
execution when a supplied store includes such weights.
The model template can be on meta when externally supplied weights and its
buffers permit it. The optional `dtype` argument supplies an ordinary float32,
float16 or bfloat16 default cast for dense parameters; it is not a global engine
precision. `output_dtype` controls the logits contract and `cache_dtype` selects
floating KV storage independently. SDPA/eager can cast KV on append/read;
FlashInfer paged attention currently requires matching query/KV dtype. FP8/FP4
KV storage is not implemented. Buffers preserve their source dtype unless
`buffer_dtypes` explicitly overrides a canonical buffer name.

## Resource preparation and admission

`plan_inference` describes a local engine before it allocates computation weights,
KV storage or prepared kernel resources. It reads declared shapes and dtypes,
including meta model templates, and reuses the production task-graph builders
and `compiler.describe_execution_plan`. It does not construct an engine, inspect
free GPU memory, initialize a process group or import an optional kernel library.
The returned `InferencePlan` contains immutable metadata and no model, tensor,
native handle or action references.

Automatic backend and graph choices remain unknown in an unresolved preview.
Engine setup first calls the adapter's optional `resolve_execution` hook with
the prepared device and declared cache/batch capacity. Native eligibility probes
belong to that setup hook's backend, not `plan_inference`. The selected concrete
resources then enter the same budget calculation before allocation, and its
immutable selection participates in setup agreement. Resolution is fixed for
the adapter's lifetime; changing those capacities requires rebuilding it.

```python
from tierweave.inference import plan_inference

adapter = gpt_adapter(model)
capacity = dict(
    num_pages=64, page_size=16, max_batch_size=8, max_batch_tokens=256,
    memory_budget_bytes=512 << 20, reserve_bytes=64 << 20,
)
plan = plan_inference(adapter, device_type="cpu", **capacity)
print(plan.to_dict())
plan.require_budget()
with InferenceEngine(adapter, device="cpu", **capacity) as engine:
    assert engine.plan.accounted_bytes == plan.accounted_bytes
```

The example budget and reserve are illustrative; they are not measured bounds
for an arbitrary model. `plan_inference` returns an over-budget report with
`fits_budget=False`; `require_budget` raises `MemoryError`. Engine construction
runs the same calculation once and enforces it before model/cache/backend
allocation. Distributed engines first create their small control allocation so
local planning failures can join an all-rank setup vote before those allocations.
Local budgets and memory totals may differ across PP stages; common execution
limits, including `max_batch_tokens`, must agree.

The report distinguishes persistent payloads, bounded named per-call payloads,
host persistent staging/backing/transfers, and unknown costs. It includes computation weights, KV
pool storage, adapter-declared buffers/workspaces, distributed agreement storage,
input/logit payload capacity and PP boundary payloads. The base host output
capacity covers full logits or compact generation results. An explicit
`score` call also checks its selected rows, normalization and output payloads
against the configured budget at admission. Row selection and
finite-score reduction use additional temporary device workspace. A CUDA budget excludes
the separately reported host bytes; a CPU budget includes them. An owned CPU
`WeightStore` has separate backing and computation copies, so both count.
Canonical parameters and buffer identities follow their existing allocation
owners; compatible kernel instances are counted once.
Adapter declaration names beginning with `host.` populate the separate
`host_persistent_bytes` report. Other names describe execution-device storage;
the planner does not infer placement from a kernel name. Unknown host allocations
remain explicit and require their own host-memory allowance.

`accounted_bytes` includes known payload capacities plus the caller's
`reserve_bytes`. This is neither observed allocator usage nor a proof of total
peak memory. Model activations, dense history/index temporaries, native scratch,
layout padding and allocator overhead remain explicit unknowns where no bound
is declared. Lazy derived quantized weights are not reported as zero merely
because preparation has not happened. The caller's model/source tensors, extra
entries or spare capacity in a borrowed store, and serving command transport
are outside the engine plan. Allow for these separately; `fits_budget=True`
does not guarantee that a later kernel cannot exhaust device memory.

The report's execution preview describes the actual local task topology; its
plan ID identifies that graph description, not the surrounding memory budget.
Changing capacity requires rebuilding the engine. Resource preparation adds no
per-token report, model walk, byte aggregation or synchronization. The engine checks
`batch * query_length <= max_batch_tokens` before staging inputs or reserving KV.
The default is `max_batch_size * max_seq_len`, preserving previous direct-call
limits. Serving uses the smaller of its `token_budget` and this engine limit,
and keeps existing page admission and session ownership. Task granularity,
serial execution, weight residency and completion/rollback ordering are unchanged.

## Tensor-parallel cached execution

`gpt_adapter` admits the native `tensor_parallel` and PyTorch DTensor
`torch_tensor_parallel` attention implementations with `sequence_parallel=False`.
They can be combined with `tensor_parallel_gelu` or `tensor_parallel_swiglu`
FFNs through `GPTComponents` or `use_components`. Supply the same explicit
`GroupSpec` and caller-owned native process group to the selected factories.
The adapter binds these declarations; the engine does not discover model
structure or decide which projection axes to shard.

The layout is considered as one computation contract: QKV rows/output-projection
columns and FFN intermediate dimensions are TP-sharded; input tokens and output
logits are replicated. Each attention state stores only its rank's local KV
heads, with complete token history for its sequences. Its `KVCacheSpec` describes
this local storage. SP is disabled and CP has degree one. Sequence-sharded token
inputs, context-sharded caches and vocabulary-parallel sampling are not
implemented by this path. Serving can coordinate this collective engine through
one TP leader, and route requests across independent replicas.

Every process-group member calls `create`, `prefill`, `decode`, `release` and
`close` in the same order. Prefill/decode require identical sequence identities,
token values, phase, committed history lengths and model version across members.
Chunk boundaries can vary between invocations, and batch rows can have different
history lengths as long as all ranks agree. Each rank receives complete CPU
logits. Direct engine callers coordinate generation choices themselves.
`InferenceServing` on group-local rank zero can instead own request scheduling
and sampling for the group, with the other ranks in `run_serving_worker`.

The adapter freezes communication and layout descriptions during preparation.
Native control operations live in the inference backend, and model collectives
reuse `communication`. The whole model call is a completion-ordered
`FusedOpContract` in the certified runtime graph; no training adapter or state
manager is imported. Binding/lifetime guards remain active on subsequent calls.

Admission is collective before model execution. An input disagreement or a
rank-local reservation/weight-reader failure rejects the call on all members,
undoes acquired resources and leaves committed histories unchanged. Successful
execution is agreed before publishing appended lengths. A failure after
execution starts invalidates the engine, and rollback/release still wait for
confirmed runtime completion. Native group timeouts cover missing participants
and failures during a collective; there is no communicator recovery. Unconfirmed
completion keeps affected resources retained rather than returning their pages
or weights to reuse. The caller initializes and retires its process groups.

If the group rejects a `close()` vote while communication remains healthy,
the engine remains usable. Once members agree to close, the engine rejects
new work and individual sequence releases. A failure while closing the
adapter, KV cache, control buffers or pipeline can be retried with `close()`.
The engine resumes at the failed resource without repeating the vote or
restarting completed cleanup steps. If the runtime cannot confirm completion,
the engine retains the resources and reports the failure on later calls.

For a two-process CPU/Gloo example, save the following as `tp_inference.py` and
run `torchrun --standalone --nproc-per-node=2 tp_inference.py` from an environment
where TierWeave and Torch are available:

```python
from functools import partial
import torch
import torch.distributed as dist
from tierweave.core import GroupSpec
from tierweave.inference import InferenceEngine, gpt_adapter
from tierweave.modeling.gpt import (
    GPTConfig, build_gpt, build_sequential_gpt, use_components,
)
from tierweave.modeling.gpt.components import (
    build_tensor_parallel_attention, tensor_parallel_gelu_mlp,
)

dist.init_process_group("gloo")
try:
    group = GroupSpec("tp", "tensor", tuple(range(dist.get_world_size())))

    @use_components(
        attention=partial(build_tensor_parallel_attention, group=group,
                          process_group=dist.group.WORLD, sequence_parallel=False),
        mlp=partial(tensor_parallel_gelu_mlp, group=group, process_group=dist.group.WORLD),
    )
    def tp_model(builder):
        return build_sequential_gpt(builder)

    # Demonstration initialization: identical seeds keep replicated weights equal.
    torch.manual_seed(7)
    config = GPTConfig(vocab_size=32, max_seq_len=32, hidden_size=16,
                       num_heads=4, num_layers=2, intermediate_size=32)
    model = build_gpt(config, model_factory=tp_model).eval()
    with InferenceEngine(gpt_adapter(model), device="cpu", num_pages=16, page_size=2) as engine:
        engine.create("agent")
        engine.prefill(("agent",), torch.tensor([[1, 2]]))
        logits = engine.prefill(("agent",), torch.tensor([[3, 4]]))
        # Replicated logits and deterministic argmax choose the same next token.
        token = logits[:, -1].argmax(-1, keepdim=True)
        logits = engine.decode(("agent",), token)
        engine.release("agent")
        if dist.get_rank() == 0:
            print(logits.shape)
finally:
    dist.destroy_process_group()
```

This example initializes a random TP model. To run it with saved weights, use
a rank-local mapping or a global weight source as described under
[loading compute weights](#loading-compute-weights).

## Expert-parallel cached execution

`build_replicated_expert_parallel_moe` supplies the `replicated_expert_parallel`
FFN selection for prefill/decode. Each rank owns an equal contiguous range of
complete GELU experts, while router weights and token boundaries are replicated.
Flattened token rows are assigned to one rank before native all-to-all dispatch;
the matching combine and output all-gather restore their original order on every
rank. A rank with no assigned input rows still participates and executes its
selected experts, including single-token decode with more ranks than tokens.

This differs from the training `expert_parallel` component's independent input
token batches. Its forward/backward and gradient-reduction semantics are
unchanged. The inference variant requires eval and disabled gradients. It reuses
the shared expert computation and dispatch/combine implementation rather than
calling a training adapter.

In the initialized two-process example above, replace model construction with:

```python
from tierweave.core import GroupRegistry
from tierweave.modeling.gpt import (
    GPTComponents, build_replicated_expert_parallel_moe,
)

registry = GroupRegistry(dist.get_world_size(), (
    GroupSpec("experts", "ep", tuple(range(dist.get_world_size()))),
))
ep_group = registry.resolve("experts")
torch.manual_seed(7)
model = build_gpt(config, GPTComponents(mlp=partial(
    build_replicated_expert_parallel_moe, group=ep_group,
    process_group=dist.group.WORLD, num_experts=4, top_k=2,
))).eval()
# The same gpt_adapter(model), InferenceEngine and collective calls apply.
```

Native TP Attention may use this same `GroupSpec` and native handle with
`sequence_parallel=False`. Admission normalizes explicit expert ownership while
retaining local global-ID parameter names. All communicating components must
share that one execution group; separate TP and EP group grids, attention-DP
coupled to EP and inference DeepEP/DeepGEMM completion adaptation are not provided.
The current native path establishes correctness, not an optimized MoE serving
performance claim.

## Basic pipeline cached execution

PP reuses the shared `PipelineLayout`, group registry, P2P operations and runtime
execution/completion. Modeling constructs the explicitly placed computation;
inference owns forward stage order and cache transactions. Training's schedule,
backward and optimizer policy remain independent.

For the initialized two-process example, construct the stage and adapter as:

```python
from tierweave.core import GroupRegistry, ParallelTopology, PipelineLayout, PipelinePath
from tierweave.inference import gpt_pipeline_adapter
from tierweave.modeling.gpt import build_pipeline_gpt

pp_group = GroupSpec("pipeline", "pp", (0, 1))
topology = ParallelTopology(GroupRegistry(2, (pp_group,)),
                            (PipelinePath(pp_group.ranks, pp_group.name),))
layout = PipelineLayout(topology, chunks=(
    (("embedding", "blocks.0"),),
    (("blocks.1", "head"),),
))
stage = build_gpt(config, model_factory=partial(
    build_pipeline_gpt, layout=layout, rank=dist.get_rank(),
)).eval()
adapter = gpt_pipeline_adapter(stage, process_group=dist.group.WORLD)
with InferenceEngine(adapter, device="cpu", num_pages=16, page_size=2) as engine:
    engine.create("agent")
    engine.prefill(("agent",), torch.tensor([[1, 2]]))
    logits = engine.prefill(("agent",), torch.tensor([[3, 4]]))
    logits = engine.decode(("agent",), logits[:, -1].argmax(-1, keepdim=True))
    engine.release("agent")
```

Every rank holds only its declared stage weights and layer KV. The first stage
embeds token IDs, intermediate boundaries carry `[batch, query, hidden]` tensors,
and the last stage projects logits. Positions and local cache views remain
explicit. Direct prefill/decode broadcasts last-stage logits to every rank.
Generation and token scoring send the selected outputs from the last stage to the leader.
Weight loading retains
canonical `blocks.N` keys; a checkpoint recipe supplies only those local keys.

The initial adapter accepts one complete ordered path with one chunk per rank,
at least one GPT block per stage, the default block composition and registered
component names, including per-layer choices. Chunk IDs must cover `embedding`,
every `blocks.N`, then `head` exactly once. It rejects arbitrary custom factories,
cross-stage cache sharing and stage-local TP/EP. Cross-stage parameter tying,
virtual chunks, overlapped microbatch scheduling and distributed CP/SP history
are not implemented. A complete canonical model supplies local weight values;
stage construction does not automatically repartition a checkpoint.

The graph votes on stage preparation and payload allocation before matched
transfers. Native Work and payload lifetimes remain tracked by runtime. All
stages commit their local cache append only after the whole call succeeds;
confirmed failures roll back reservations. Native communication failure still
uses the existing fail-stop rules. This basic sequential schedule does not yet
hide pipeline bubbles or overlap stage compute with other requests.

## Loading compute weights

`inference.load_weights(adapter, source, device="cpu")` validates canonical
parameter tensors and returns a new runtime `WeightStore` at version zero.
For direct rank-local loading, `source` is a mapping from the adapter's unique model parameter names to dense,
nonempty CPU tensors, or a path to a Torch file containing exactly that
mapping. File loading uses `weights_only=True` and `map_location="cpu"`, with no
unrestricted-pickle fallback or automatic checkpoint-envelope detection.

A direct rank-local mapping must contain exactly the names in `adapter.parameters`, with matching
physical shapes. `adapter.parameter_names` maps those names to runtime storage
keys; `adapter.parameter_dtypes` declares every slot's storage dtype. All schema
and source-dtype validation precedes target store allocation. Ordinary floating
sources may convert to float32, float16 or bfloat16 targets. Raw FP8/int8/uint8
targets require the exact source dtype: loading never quantizes, repacks or
guesses scale semantics. Payloads and scales are separate real parameters and
receive the same versioned leases as other weights. The caller must keep source
tensors stable during loading; runtime makes independent backing/device copies.
The format adapter owns checkpoint envelopes, canonical names and encodings.
Components may use prequantized slots or prepare derived copies from floating weights. See
[low-precision computation](#internal-low-precision-computation).

For engine-owned loading, pass the normalized mapping directly:

```python
# A format adapter normally supplies these canonical values. This example
# snapshots the model already constructed above, without using state_dict aliases.
values = {name: tensor.detach().cpu() for name, tensor in model.named_parameters()}
with InferenceEngine(gpt_adapter(model), device="cpu", weight_values=values) as engine:
    engine.create("loaded")
    logits = engine.prefill(("loaded",), torch.tensor([[1, 2, 3]], dtype=torch.long))
```

`weight_values` is mutually exclusive with `weights=store`; an empty mapping is
an error, not a request to fall back to template values. Without either argument,
the engine copies the template parameters through the same loader. Stores created
by the engine are cleared after safe completion on close. A direct `load_weights`
call returns a caller-owned store: pass it as `weights=store`, and the engine will
borrow it without clearing it. Both new-store paths start at version zero;
borrowing an existing store retains the explicit `model_version` contract above.
Loading is a setup operation and adds no file reads, schema discovery or source
validation to prefill/decode.

For a direct rank-local load, a model recipe or
format adapter owns architecture/configuration, external parameter names, QKV
transforms and consistency checks on saved tied aliases. It emits one canonical
entry per unique parameter; the computation adapter preserves the target ties.
Necessary registered buffers must be initialized before adapting the model and
remain frozen under the existing buffer contract. Extra alias, buffer, optimizer
or envelope keys are rejected, not silently discarded. Explicit values can load
a meta parameter template when its computation buffers permit preparation. The
template's parameters, gradients, mode and storage are unchanged by loading.

### Loading across layouts

Use `WeightSource.from_full(canonical_mapping_or_file)` to load complete global tensors
into a rank-local adapter. Each TP rank requests its declared global coordinates,
including the disjoint QKV intervals. EP uses global expert IDs and PP uses
global block IDs in canonical model names. Each rank loads complete local replicas.
The plain-file helper materializes its CPU mapping. A sharded source can instead
bind CPU tensors by slot with `WeightSource.from_mapping(layout, slot_values)`,
or read only the requested rectangles through any `WeightReader` exposing `layout` and `read(slot, offset, extent)`.
Tensors use the logical identity `("weight", canonical_model_name)`.

The optional `target_layout` and `target_participant` arguments to `load_weights`
and `InferenceEngine` support custom partitions and named target slots. The
participant defaults to the distributed adapter's global rank or zero for local
execution. Each destination slot key is a unique parameter name on that adapter.
Its logical ID refers to a source tensor. An explicit target can also accompany a
plain mapping or file of global tensors. The shared plan covers the selected
destinations before the loader allocates the private weight store. Only complete,
validated local weights become available to callers. During setup, include CPU memory
for one destination-local parameter and the source reader’s scratch space in
addition to permanent weight storage.

### Loading a training checkpoint

A TierWeave DCP checkpoint provides a source of published compute weights.
Construct the inference model from its recipe and use the checkpoint provider
to bind the source layout and reader. This example opens the latest committed
generation in a single-process application.

```python
import torch
from tierweave.inference import InferenceEngine
from tierweave.training.checkpointing import CheckpointManager

with CheckpointManager(checkpoint_directory) as manager:
    saved = manager.open_weights(provider="store")
    with InferenceEngine(local_adapter, device="cpu", weight_values=saved) as engine:
        engine.create("loaded")
        logits = engine.prefill(("loaded",), torch.tensor([[1, 2, 3]], dtype=torch.long))
```

Pass an explicit checkpoint path and optionally `expected_compatibility` to
`open_weights` to select and validate a particular generation. In a distributed
job give the manager the target global rank, world size and a world-sized Gloo
control group. All manager ranks open the same committed manifest together,
then each inference rank reads the source rectangles it needs. The loader places
the saved compute weights into a fresh version-zero store. `saved.step` identifies
the training step. Inference KV starts empty. The checkpoint binding owns DCP
I/O and source replica checks, so importing inference stays independent of training.
The manager's optional `max_staging_bytes` applies to the checkpoint replica
audit and to the result of each rectangle read. A rectangle larger than that
budget is rejected. Filesystem reader scratch, inference's local parameter
assembly and the destination `WeightStore` have separate memory costs.

With a custom `WeightReader`, the caller pins one immutable source generation
across all participants and declares equal-valued source replicas. The reader
is synchronous and local to the target process. The engine's distributed setup
propagates rank-local load failures before returning an engine. Its normal setup
agreement checks the execution schema and model version. The running engine
and its KV cache stay bound to that version.

## In-process concurrent serving

```python
from tierweave.inference import InferenceServing, SamplingParams

with InferenceEngine(gpt_adapter(model), num_pages=64, page_size=16, max_batch_size=8) as engine:
    with InferenceServing(engine, prefill_chunk_size=16, token_budget=64) as service:
        first = service.submit([1, 2, 3], SamplingParams(max_new_tokens=8))
        second = service.submit([4, 5], SamplingParams(max_new_tokens=4, temperature=0.8, seed=7))
        for event in first:
            print(event.token_id)
        print(first.result().finish_reason, second.result().token_ids)
```

Many threads may submit requests. One worker owns the engine and batches ready
requests. Each round gives decode an opportunity before another prefill chunk;
prefill groups have matching query lengths. `max_pending` bounds waiting requests,
`max_batch_size` bounds admitted requests, and `token_budget` bounds each model
call. Admission reserves worst-case pages for
`committed_history + appended_input_length + max_new_tokens - 1`, preventing mutually blocked requests when
the pool fills. This conservative policy sacrifices utilization for predictable
completion; it does not evict another request.

Handles expose `result(timeout)`, `stream(timeout)`, `cancel()`, `retired` and
`result_async()`. `generate` waits synchronously; `generate_async` integrates with
asyncio. Streams have one consumer and bounded per-request queues; slow readers
do not block other requests. Results carry token IDs and the complete model
version. Tokenization belongs to the caller. Stop tokens are included.
Log probabilities are not yet produced.

`SamplingParams` defaults to greedy generation (`temperature=0`). Stochastic
sampling accepts temperatures in the positive normal FP32 range and supports
top-k, top-p and per-request seeds. The top-p threshold defaults to 1 and
must satisfy `2**-126 <= top_p <= 1`. Construction rejects out-of-range
values before a request can enter the queue, including values that could
round or flush to zero.
The CPU sampler normally subtracts the maximum score before scaling. When the
score range exceeds FP32 and the temperature is greater than one, it scales
first so that centering cannot discard a token with positive probability.

If a completed model call returns nonfinite logits for a live row that needs
a token, that request fails with `ValueError` and the worker releases its
sequence, including any retained history. Other rows can continue. Engine
and cleanup failures still stop the worker.

Cancellation and close wait for submitted model calls before freeing pages.
Cancellation surfaces as a cancelled future/stream. Model failure drains runtime,
rolls back uncommitted appends, fails live requests and requires a new engine.
If runtime drain itself fails, resources remain retained because completion
cannot be assumed; there is no force-free path that could recycle in-flight pages.
Serving exclusively borrows its engine/cache until closed; `own_engine=True`
also closes the engine. HTTP is deferred.

`handle.retired` is a non-cancellable future for the worker's actual retirement
decision. It completes after a temporary sequence is released or a successful
session is safely retained for continuation; it fails if cleanup cannot be
confirmed. Cancelling the public result future can finish much earlier and does
not complete `retired`. Request routing uses this boundary to retain identities
and load accounting until the underlying work has stopped.

## Distributed serving and DP replica routing

There is one `InferenceServing` per execution group, on group-local rank zero. It owns
batch selection, chunk boundaries, sampling, cancellation and session lifecycle.
Followers execute the resulting create/release/prefill/decode/stop commands in
order, retaining their local weight/KV shards. With replicated logits in TP or
EP, the leader selects results on its execution device. With PP, the final stage
performs selection and sends results to stage zero after both ends have prepared
their payloads. Only the leader downloads results. Greedy rows return one ID.
Temperature, top-k, top-p and multinomial sampling consume last-position scores
and the original per-request CPU generator.

The caller creates the engine and groups on every rank. Use the same shared
`core.communication` topology and `runtime.distributed.ProcessGroups` machinery
as other TierWeave computations; inference neither creates a second topology
manager nor imports training adapters. Also supply a public Torch distributed
Store, such as a caller-created `TCPStore`, `FileStore` or shared `PrefixStore`.
All group members must reach setup and use the same Store namespace. The Store
can be the one explicitly supplied to `dist.init_process_group(store=...)`; no
private Torch rendezvous access is used.

```python
from tierweave.inference import InferenceServing, SamplingParams, run_serving_worker

# Every rank already owns its engine and a reference to control_store.
if engine.parallel.rank == 0:
    with InferenceServing(engine, control_store=control_store,
                          prefill_chunk_size=16, token_budget=64) as service:
        session = service.create_session()
        first = service.generate([1, 2, 3], SamplingParams(max_new_tokens=8), session_id=session)
        # Tool execution may leave the entire execution group idle.
        second = service.generate([4, 5], SamplingParams(max_new_tokens=8), session_id=session)
        service.release_session(session)
else:
    run_serving_worker(engine, control_store=control_store)
# Borrowed engines remain usable collectively after serving stops.
engine.close()
```

The leader wakes followers through the CPU Store before entering the native
command broadcast. An idle worker therefore holds no GPU collective and does
not consume the model group's collective timeout. Store notification has a
one-day timeout; this path does not provide heartbeats, restart or failover.
Once execution starts, normal group timeouts and fail-stop completion rules
apply. The caller keeps the Store and group alive until every worker exits.

Command transport reuses the declared communication group and a runtime-owned
allocation: a fixed header, 64 KiB of identity metadata, one output-selection
byte per batch row and `8 * token_budget`
bytes for int64 tokens on each rank. It never allocates batch times maximum
context scratch. Buffers are included in backend accounting, remain owned until
engine close and can be reused for another service with the same bounds.
Changes to prepared bounds require a new engine. Setup agrees leader policy
errors before followers enter the command loop; later invalid commands are
rejected collectively. Native failures keep uncertain resources retained.

The leader checks the UTF-8 size of the JSON sequence ID list, including
escaping and delimiters. A standalone request uses its request ID. A retained
session uses its internal cache ID across turns. A sequence ID that cannot be
encoded as UTF-8 or cannot fit alone raises `ValueError` before queue admission.
The leader splits prefill and decode batches to fit both the identity and
token budgets. Local serving has no command metadata limit.

If every rank completes a vote rejecting a create, prefill or decode command,
the leader fails the affected requests, releases their admitted sessions and
continues serving other requests. It never replays a partially generated turn.
A rejected release, a transport failure or an engine execution failure stops
the service. A failed release is reported to the active handle's retirement
waiter or the idle session's `release_session()` caller and again at shutdown.
Shutdown never retries that release.

`InferenceRouter` implements DP as independent serving replicas. Each endpoint
may be a local `InferenceServing` or a `ServingClient` connected to a distributed leader.
Endpoints must have matching model limits and complete model version; callers
also ensure they actually serve the same model. New requests choose the least
loaded available replica, with retained-session count and rotation breaking
ties. Creating a session chooses its owner once. Later turns, release and
cancellation always go to that owner; KV is never copied to another replica.

```python
from tierweave.inference import InferenceRouter, ServingClient

# The launcher supplies already connected, trusted multiprocessing Connections.
# Each remote leader runs serve_connection(service, its_connection).
clients = [ServingClient(connection) for connection in replica_connections]
with InferenceRouter(clients, max_requests=256, max_sessions=128,
                     own_replicas=True) as router:
    session = router.create_session()
    result = router.generate([1, 2, 3], SamplingParams(max_new_tokens=8), session_id=session)
    continuation = router.generate([4, 5], SamplingParams(max_new_tokens=8), session_id=session)
    router.release_session(session)
```

The router exclusively borrows its endpoints and bounds global request/session
tables. In-flight load includes queued work until retirement, including cancelled
results awaiting cleanup. Session owners do not change after failure, and
accepted work is not silently retried. A synchronous capacity rejection may
try another replica only for a new request without a session. Remote admission
errors arrive through the returned handle and do not trigger replay.

Session IDs are plain strings. Router release closes the session to new turns
and waits for any in-progress creation, submission or release of that session.
The router passes the remaining timeout to the endpoint. A timeout during
handoff can occur before the endpoint receives the release. Retry
`release_session` or close the router to complete cleanup. The router reserves
the name until it confirms release, including when a failed turn has already
lost its history. An endpoint that has already retired the session can
acknowledge its absence with `SessionNotFoundError`. A storage failure such
as a missing KV page can also raise `KeyError`. The router propagates that
failure and keeps the route closed to new turns.

`serve_connection` and `ServingClient` adapt caller-established standard-library
`multiprocessing.Connection` endpoints, including Pipe or Listener/Client. They
send bounded JSON byte messages (8 MiB per frame), forward streams/cancellation
and acknowledge actual retirement. There is no pickle transport, process
launcher, HTTP server or Torch RPC manager. Request-forwarding threads and
session-release waits are bounded by serving capacities. While a release reply
is outstanding, the client shares it across retries and rejects creation of a
new session with that name. A lost connection fails outstanding retirement
acknowledgements and leaves remote reclamation unconfirmed.
Close waits for service cleanup and follows its existing engine-ownership option.
Use matching client and server versions. [Protocol version 2](../tierweave/inference/backends/README.md)
reports endpoint availability on session replies as well as generation
completion. A stopped replica leaves the routing pool before the caller
observes the failed release. Other available replicas can accept new work.

Call blocking serving/client/router methods from application threads. Future
callbacks run on completion threads and must not synchronously wait for other
requests or close the router; hand such work to the application's executor or
event loop. Router close cancels outstanding jobs, waits for retirement and
releases sessions. It closes endpoints only with `own_replicas=True`.
Close also reports earlier failed retirement acknowledgements, even after their
completed handles have left the routing table. Healthy replicas can continue
serving new work independently of a failed replica before router shutdown.

This DP layer performs request routing across independent replicas, including
replicas backed by TP, EP or PP. Attention-DP coupled to EP, nested parallel
groups and cached SP/CP still need their own computation and scheduling
contracts. Training and inference
share group/transport/execution mechanisms while keeping their state and policies
separate. [Weight handoff](../tierweave/orchestration/README.md) delivers a
complete store for a new engine. The application owns changes to live routing.

## Retained sessions for agent turns

Generation jobs and retained cache sequences have separate lifetimes. Without a
`session_id`, a job releases its sequence when it finishes. With a session, a
successful job releases its execution slot but retains KV for the next turn:

```python
with InferenceEngine(gpt_adapter(model), num_pages=64, page_size=16) as engine:
    with InferenceServing(engine, prefill_chunk_size=16) as service:
        session = service.create_session()
        first = service.generate([1, 2, 3], SamplingParams(max_new_tokens=8),
                                 session_id=session)

        # The application executes a tool and encodes its result while this
        # session is idle. Other requests can run during that wait.
        tool_result_tokens = [4, 5]
        second = service.generate(tool_result_tokens, SamplingParams(max_new_tokens=8),
                                  session_id=session)
        service.release_session(session)
```

`submit`, `generate` and `generate_async` accept `session_id`. Supply only the
new token suffix, including application-owned role/tool delimiters; do not resend
the previous prompt or generated tokens. The application owns exact tokenization,
dialogue formatting and tool execution. `GenerationResult.prompt_tokens` records
only the tokens supplied for this job, and `token_ids` records its new output.
Each job retains its own sampling parameters and seed. A session is bound to one
complete model version, independent of its jobs' request IDs.

The final sampled token, including a stop token, normally has not entered KV.
Serving saves that token and prepends it to the next turn's actual prefill input,
followed by the new suffix. Committed history is not replayed. Empty input can
continue a successful session by processing its pending token; the first turn
must have nonempty input. Session metadata keeps the committed length, page
budget and pending token, not a duplicate of the entire transcript or any logits.

One session permits at most one queued or active job. Idle sessions consume no
batch slot but retain their actual pages; only active jobs reserve additional
worst-case capacity. `max_sessions` bounds live session metadata (default 128),
including empty sessions. Length/capacity validation includes existing history
and the pending token. Scheduling can pass a blocked queue head to run a fitting
continuation. If retained caches alone prevent admission and no active job can
free budget, the blocked job fails with `MemoryError` while its previous session
history remains intact. Release a session and resubmit to reclaim capacity.
Direct engine callers can explicitly fork a sequence. The serving scheduler
tracks a separate history for each session.

Cancelling a queued turn preserves its previous session history. Cancelling an
admitted turn closes that session after the current engine call completes;
partially appended turns are not rolled back to their starting history.
`release_session` cancels a live job and waits for safe cache release on the
serving worker. Its optional timeout stops waiting, not the release request.
Unknown or already released session IDs raise `SessionNotFoundError`, a
`KeyError` subclass exported by `tierweave.inference`. A cancelled asyncio
wait can finish before worker cleanup; `handle.retired`, explicit release or
service close provides the completion boundary. Service close also releases idle sessions, including
when the engine is borrowed. If completion cannot be confirmed, resources stay
retained and cleanup reports the failure.

## Explicit state and bounded storage

The default model accepts `forward(tokens, *, positions=None, cache=None)`.
No-cache calls preserve full-sequence training. Cached calls pass both absolute
`[batch, query]` positions and a mapping of state identities to the tensor-free
`core.AttentionState` computation protocol. Modeling accepts custom dense or
other state implementations; it does not require an inference paged-view class.
Request data never hides in a module attribute or global context. Training replay
passes no persistent inference cache.

`model.cache_specs()` declares immutable `core.KVCacheSpec` geometry. Default
identities are block paths, but the schema does not require a layer number.
The adapter resolves static declarations and parameter aliases before execution;
warm calls guard prepared owners rather than rediscovering module trees or
rebuilding descriptors. Prepared attribute access and configuration comparison
plans avoid repeated lookup discovery; relevant class changes invalidate the
shortcut, while dynamic providers retain live validation. See the
[adapter contract](../tierweave/inference/adapters/README.md) for invalidation
and fallback boundaries. Training and inference share the runtime backend's
prepared parameter injection, preserving hooks, ties and exception restoration.
Unknown dynamic modules retain a strict validated fallback.

Concrete page tables, append slots, valid lengths and phases belong to
`inference/backends/torch.py`. It prepares indexing geometry once per batch and
supplies `PagedAttentionState` through the computation protocol. Views resolve
payload through a live reservation; retaining a retired view does not retain the
entire KV allocation. Mutable tensor metadata has version guards. Attention owns
lower-right causal masking; SDPA/eager read dense masked history for correctness.

`PagedKVCache` owns one fixed-capacity runtime allocation. A page ID identifies
the same logical token interval in every declared state's separate K/V buffer.
Reservations check the whole batch atomically. Only successful completed calls
publish lengths. Rollback returns new pages and preserves old history; invalid
tails are not readable history. Retired views reject further access. Close
retires the runtime allocation. `nbytes` counts physical K/V bytes, excluding
invocation metadata and backend workspace.

Cache lifetime is bound to a complete model version. Changed weights or pending
publication reject continuation. Reuse additionally requires matching schema,
history, positions and mask semantics; a matching pointer or request name is
insufficient.

## Reuse existing kernels

The default `attention="auto"` preserves SDPA training and prefers FlashInfer
for eligible local cached execution. Setup resolves available native interfaces,
device, dtype and geometry once; CPU and known ineligible automatic choices
retain SDPA. `attention="sdpa"` and `"eager"` select fixed reference execution.
`attention="flashinfer"` selects optional CUDA FP16/BF16 paged kernels through
`GPTComponents` or `@use_components`. FlashInfer owns paged append and batched
prefill/decode kernels; TierWeave owns page/request policy. Dependencies load
only during eligible backend resolution/preparation, with no fallback after
native execution starts. Explicit FlashInfer remains a strict requirement. See
[backend requirements](component_backends.md#flashinfer-cached-attention).

The component declares its kernel requirement; the inference adapter binds
`inference/backends/flashinfer.py`. Modeling performs projections and calls the
explicit state kernel without importing CUDA or FlashInfer. The backend prepares
wrappers and workspace once and accounts supplied workspace through a runtime
pool (`backend.nbytes`); cache-bounded planning metadata uses the same accounting.
Resource options are supplied separately from model construction, for example
`gpt_adapter(model, backend_options={"flashinfer": {"workspace_bytes": 64 << 20}})`.
The adapter copies these mappings at construction and forwards them to the
selected backend, which owns defaults and validation. The default remains
32 MiB per prefill/decode workspace; compatible layers share the allocation.
The [metadata bound](../tierweave/inference/backends/README.md) accounts for
each branch's logical page references, including repeated uses of shared
prefix pages. The physical KV pool still stores each shared page once.
Wrappers retain only backend-owned scratch views.
Upstream wrapper-private scratch is additional library overhead.
The cache prepares one native plan per compatible backend on the compute lane
before calling the model. Exact unchanged metadata can reuse the plan across
calls. Eligible local dense GPTs replay the full single-token forward for a
prepared batch size. Each variant uses the current token IDs and positions,
loaded weights, stable page metadata and mutable KV storage. The engine retires
prepared calculations before releasing pages and workspace. Prefill and
unmatched decode shapes use ordinary FlashInfer execution. See
[native computation graphs](native_graphs.md#flashinfer-decode-and-prepared-computation)
for opt-out, exact shapes, memory costs and parallel scope.
Mode tags alone still do not establish incremental cache support: FlashAttention-2/4,
TE CP and recurrent attention need explicit compatible cache interfaces before
they can use this engine. Native and PyTorch DTensor TP attention have an explicit
local-head cache path with replicated tokens; this does not enable cached CP or SP.

## Internal low-precision computation

The [FlashInfer projection selections](component_backends.md#flashinfer-low-precision-projections)
cover attention QKV/output, dense FFN and vocabulary-head GEMMs. Floating-weight
selections derive FP8/NVFP4 copies while preserving FP16/BF16 boundaries. Their
`_quantized` counterparts declare physical payload/scale parameters directly;
the same `WeightStore` loads and leases each slot at its declared dtype. They do
not retain a full floating weight copy. Input and output contracts are selected
independently; encoded input variants take explicit scale kwargs. The component
and native backend own the concrete encoding, not the generic adapter or engine.
[Fused MoE selections](component_backends.md#flashinfer-low-precision-moe) use
BF16 activations and prepare all SwiGLU experts as a group. They also offer
prequantized expert-group slots with a BF16 router. Modeling retains the
router and selected-top-k softmax; FlashInfer performs fused expert computation
and combine. Attention-core arithmetic remains floating, and KV storage uses
supported ordinary floating dtypes independently of parameter storage; norm and
embedding have no new low-precision implementation.
Modeling declares computation requirements and implements the reusable native
computation in
[`modeling/backends/flashinfer_linear.py`](../tierweave/modeling/backends/flashinfer_linear.py)
and [`modeling/backends/flashinfer_moe.py`](../tierweave/modeling/backends/flashinfer_moe.py).
Native-device checks, optional imports, quantization and operand layouts stay
in these backends. Their constructors consume an explicit device, not runtime
device-operation objects. The GPT adapter creates the selected instances and
supplies their call-scoped kernel bindings, while owning weight-version binding,
byte accounting and completion-safe release. Source ownership does not change
the components' supported modes or precision contracts.

The separate MoE backend adapts a complete fused expert group, whose packed
weights, scales and layout preparation differ from individual linear projections.
It consumes the model's current expert IDs and gates; it does not define a second
router, select a request or provide EP communication. Native temporary MoE
workspaces belong to FlashInfer; TierWeave accounts for and retires the derived
expert-weight storage it actually owns.

This differs from paged Attention adaptation, which consumes current page
tables, lengths and execution phase. Its native planning, metadata and workspace
remain in `inference/backends/flashinfer.py`. Modeling's kernel implementations
do not depend on requests, paged KV, engines or weight leases.

The generic `TorchModelAdapter.prepare_compute` callback creates an owned resource
with `bind(lease)`, `nbytes` and `close()`. The adapter binds it for each computation,
includes its bytes in `adapter.nbytes`, and closes it after runtime completion.
GPT resolves component slots once and passes admitted requests to
`backends.computation.PreparedComputation`, which shares compatible resources
by canonical weight keys, implementation and computation geometry and owns
native graph preparation. The GPT adapter performs no native capture itself.
`bind_component_kernels` supplies call-scoped implementations through modeling's
existing utilities; it does not make modeling depend on inference.
For floating-source selections, a head tied to its embedding table may prepare a
quantized copy without changing the shared original parameter or embedding lookup.

Floating-source backends prepare weight payloads/scales on first leased use.
Prequantized backends instead borrow native-ready slots inside the call and
retain only required layout conversions: NVFP4 projection scale interleaving
or NVFP4 expert-group rearrangement. FP8 paths reuse leased payload/scales
directly. These are explicit backend implementations, not automatic decoding by
the weight store. The cache belongs to that adapter and one model version. A changed lease
version, source tensor identity/schema or observable tensor version is rejected;
rebuild the adapter instead of replacing potentially in-flight copies. Source
references are weak; no weight lease or activation is retained. Inference tensors
without mutation counters must still remain immutable within the leased model
version. Restoring weights requires rebuilding the adapter, even if a restored
version number matches. Floating activation quantization and MoE routing run on
each call. Explicit encoded activations and their scales are also call-local;
neither activations nor current routing tensors remain in a prepared runner.

Storage is bounded to one payload/scales set per distinct prepared projection
or expert group. Floating-source projection alignment pads N/K internally to
multiples of 128 and crops outputs to logical N. Prequantized projections require
aligned K and already-padded physical N, distinct from logical output/vocabulary
size. MoE requires aligned hidden/intermediate widths. Actual retained bytes
enter `adapter.nbytes` after first use, including padding and deduplicating shared
MoE weight-view storage; borrowed weight slots remain counted by `WeightStore`.
Floating-source selections retain their FP16/BF16 store plus derived copies, so
they do not reduce total weight memory. Prequantized selections store only the
declared payload/scales and any required backend layout copies. FlashInfer's
per-stream dense GEMM workspaces, temporary MoE
workspaces and JIT resources remain library-owned overhead, outside this
accounting and adapter close. The [backend guide](component_backends.md#flashinfer-low-precision-projections)
gives the admitted library version and resource limits. Native numerical behavior
and throughput require validation on the target GPU.

## Agent-oriented continuation: learning from SGLang

The target is efficient multi-turn agent inference: generate, wait for a tool,
append its result and continue with reusable history. Applications own dialogue
construction, tool execution and agent control flow. Inference owns sequence
state, reusable cache references and scheduling. Modeling defines state contents
and computation; runtime/backends provide storage, movement and completion.

SGLang's [programming model and RadixAttention paper](https://arxiv.org/html/2312.07104v2)
are references for generation/append/branch composition and prefix reuse. The
useful distinction for TierWeave is that completing a generation job need not
end the lifetime of reusable sequence state. The implemented
[retained-session lifecycle](#retained-sessions-for-agent-turns) now supports
tool-wait/resume through the same serving worker. Direct engine users can
fork a committed sequence on its replica. Children start at the parent's
length. The cache counts page references and copies the partial tail when
branches append independently. Once the engine confirms completion, release
makes pages with no remaining owners available to the next sequence.

Future work should proceed in this order, without introducing placeholder APIs:

1. Add automatic prefix indexing over histories eligible for reuse. Lookup must
   match token, position, mask, schema and weight-version semantics. An explicit
   fork already inherits those properties from its parent.
2. Add eviction, offload and reload, followed by more efficient packed batching,
   stochastic device sampling and overlap. Keep logical policies in inference and native
   device operations in backends. HTTP can wrap the same in-process lifecycle.

The [SGLang session-cache contract](https://docs.sglang.io/docs/advanced_features/session_radix_cache)
is a useful reference, not an automatic conversation manager: callers still
supply the complete intended prompt. Session references are soft eviction
protection, and closing a session removes references rather than immediately
freeing every associated page. TierWeave's current sessions retain their pages
until explicit release and use a fixed pool with admission errors under pressure.
A future eviction policy should distinguish retained reuse preferences from
references protecting in-flight computation; a tool wait must not imply
unlimited pinned GPU capacity.

[HiCache](https://docs.sglang.io/docs/advanced_features/hicache_design) provides a
reference for GPU/host/external-storage caching and prefetch/writeback policies.
We can reuse compatible kernels and transport/storage libraries behind adapters,
while implementing the small amount of sequence ownership and policy needed by
TierWeave. This does not require embedding a second serving runtime or copying
SGLang's complete stack. Mini-SGLang/nano-vLLM remain learning references for
scheduler and block policies. Mature batching, overlap, distributed execution
and hardware tuning are separate performance work; shared TierWeave mechanisms
do not by themselves establish throughput parity or an advantage.

The proposed [SSD offload design](ssd_offload.md) refines the offload/reload part
of this roadmap: establish CPU cache eviction and restoration first, then use
SSD for cold retained sessions such as long tool waits. Inference retains cache
policy and model-version checks; runtime provides generic transfer completion.
Logical cache identities continue to support cross-layer sharing. Neither CPU
KV offload nor SSD offload is implemented by this design agreement.

## Multi-agent inference, large batches and rollout

Today, a retained session reuses its own history across turns. Independent
sessions that start from the same prompt each run prefill and allocate KV for
that prompt. Concurrent requests can already share a batch, and each retained
session stays on its original replica. The engine's explicit fork supports
application-managed branching. Serving-level prefix lookup and KV offload
are future scheduling work.

- **Multi-agent branches.** When a coordinator gives several agents the same
  document and different instructions, prefill the common token prefix once on
  the serving replica. Fork the committed history at the divergence point.
  Branches can reference the same read-only pages when tokens, positions, mask,
  cache schema/layout and complete model version agree. Copy a shared partial
  tail page before the first divergent append. Each branch owns its suffix,
  committed length and any sampled token still waiting to enter KV. Releasing
  one branch must let its siblings continue.
- **Large batches.** Budget the tokens computed in this call and the physical
  pages retained across calls separately. Count each shared page once and
  reserve space for private tails and new pages on each active branch.
  For example, eight branches with 4,096 shared tokens and 256 private tokens
  each occupy 2,176 pages independently at 16 tokens per page. Sharing the
  aligned prefix would require 256 shared pages and 128 private pages, or 384
  total. This frees slots in the fixed pool for other requests. For unrelated
  prompts, admit batches that fit, chunk long prefills and give ready decodes
  execution time as shorter requests finish. See the
  [current admission policy](#in-process-concurrent-serving).
- **Rollout.** Multiple samples from a prompt can reuse its prefill while each
  trajectory advances its own sampling state, tool inputs and stopping point.
  A rollout coordinator owns trajectory IDs, policy versions and any training
  masks or rewards. Pin each trajectory to its published policy version,
  including across tool waits. New rollouts under updated weights need KV
  computed for that version. Current serving returns token IDs and the model
  version. If training needs token log probabilities, the rollout must also
  obtain them under the policy and sampling rule that produced each token.

For a session waiting on a tool, compare the cost of keeping its KV on the
device with offloading and reloading its cold pages or recomputing from the exact
token history under the same model version. Recomputation requires the caller
to retain that history. Keep pages used by active siblings resident. When
offloading, recycle a device page after its copy and outstanding accesses
complete. Before resuming a branch, finish the read and verify the restored
state's version and layout. Budget host staging and transfers as well as device
pages. The [offload roadmap](ssd_offload.md#implementation-priorities) starts
with CPU memory and reserves SSD for colder sessions.

Evaluate these alternatives against independent prefill on the same prompts,
model version and sampling settings. Vary prefix length, branch count, output
length and tool wait time. Check branch outputs against independent execution,
including cancellation of a sibling and resumption across a partial page.
Record repeated prefill tokens, peak physical KV pages and transferred bytes.
For interactive agents measure p95 time from tool return to the next token.
For mixed batches measure time to first token and p95 inter-token latency
alongside throughput. For rollout measure generated tokens per second and time
until the last sample in a group finishes.

## Proposed inference development stages

Today the [serving worker](../tierweave/inference/serving/scheduler.py) both
chooses and admits work. The [engine](../tierweave/inference/engine/execution.py)
already owns each call's weight lease, cache reservation and completion.
The following stages extend those owners. Each should ship independently
with the current scheduling behavior available as a reference.

### 1. Separate policy decisions from admission

Start with two local functions. One proposes the order in which to try
waiting requests. The other proposes request IDs and token
counts for the next call. Give both a read-only snapshot of ready work,
remaining lengths, free rows and token budget. Keep the current decode
priority, equal-length prefill chunks and ability to pass a blocked request.

The leader checks that each ID is live, eligible and unique, that lengths
fit the phase and that rows, tokens and command size fit their limits.
Recheck cancellations and capacity before reserving state or issuing commands.
Replay the same arrivals and cancellations against the current scheduler.
Inject duplicate IDs, stale decisions and excessive lengths. Rejected proposals
must leave queues, page counts and follower command order unchanged.

### 2. Account for state and route by reusable prefix

Start with the existing [paged KV allocator](../tierweave/inference/state/cache.py).
Index only committed prefixes under the [reuse conditions above](#multi-agent-inference-large-batches-and-rollout).
Track the position actually computed. A pending sampled token stays with its
branch. A prefix hit must still produce the scores needed for the first new
token. Recompute the last input from a valid earlier boundary if necessary.

When a model needs several kinds of state, reserve them together at admission.
Modeling declares each kind's layout and valid restore points. Paged KV
and a recurrent checkpoint must resume at the same valid position. Count
shared physical pages once, reserve private tails and charge checkpoint slots
separately. Check capacity on every participating rank. If any pool falls
short, release all provisional reservations and leave committed history intact.
Test a free KV pool with no free checkpoint slot and the reverse.

For new requests, let the [DP router](../tierweave/inference/serving/routing.py)
weigh each replica's reusable prefix length against queued work and free
capacity. Treat a match as a hint. Revalidate locally at admission and
allow a cache miss if the entry has disappeared.
Keep accepted jobs and retained sessions on their replica. Compare outputs
with independent prefill after stale hints, partial-page forks and eviction.

### 3. Retire work safely across transfers and changes

Keep a device-resident reference throughout the [offload work](ssd_offload.md#implementation-priorities)
and subsequent packed batching, device sampling and overlap experiments.
Preserve the [retirement boundary](#in-process-concurrent-serving) on both
resident and offloaded paths. Batching and sampling must work with offload
disabled.
Track planned and committed lengths separately when calls overlap. Publish
only a contiguous completed prefix. Cancelling a result can stop new work.
Keep pages, staging buffers and weight leases until the last submitted
compute and transfer operations finish on all affected ranks. Extend the
[session tests](../tests/test_inference_sessions.py) with
delayed copies, out-of-order completion and cancellation. Unconfirmed completion
must keep affected resources unavailable for reuse.

Apply the [change impact proposal](development/change_impact.md) independently
to model contents, prepared computation and derived state. A scheduling
change within the same execution contract should preserve valid KV. Recheck
captured bindings after a kernel or address change and recapture affected
[graphs](native_graphs.md#flashinfer-decode-and-prepared-computation) before replay.
New weight contents require fresh KV and invalidation of affected derived
packs and scales even at the same address. Keep old readers on their published
weights until retirement. Compare the first resumed step with a fresh engine.
When compatibility is uncertain, rebuild the adapter and fixed-version engine.

### 4. Validate serving and rollout separately

The [GRPO example](../examples/grpo/rollout.py) already uses
[explicit forks and sampled log probabilities](../examples/inference/sampling.py).
Serving returns IDs and the model version. If serving gains a rollout path,
record selected-token log probabilities under the actual sampling distribution,
including temperature and filtering. Keep trajectory IDs, policy assignment,
masks and rewards in the rollout coordinator. Check version isolation across
tool waits and compare probabilities with an independent reference.

Extend the [prefix benchmark](../examples/benchmarking/workloads/inference.py)
and [serving benchmark](../examples/benchmarking/workloads/online.py) with the
same arrival trace for each policy, including unrelated prompts and long tool
waits. Report physical pages, repeated prefill work, throughput and tail
latencies [as described above](#multi-agent-inference-large-batches-and-rollout).
Measure rollout group completion separately from interactive latency.
Rebuild the selected candidate for [independent evaluation](benchmarking.md#benchmark-native-development-plan).

## Current limits and future coordination

The fixed engine version, fixed-capacity KV allocation, one prepared adapter per
engine, serial engine owner, collective execution with replicated token boundaries,
one serving leader per execution group, sequential PP and stochastic sampling on CPU are current implementation choices.
They are not universal restrictions on future inference
or RL. Correctness boundaries remain: explicit complete model versions, live
weight leases, no overwrite of live readers, qualified cache reuse, accounted
resources and actual completion before reuse or retirement.

Keep the single `tierweave` namespace. Training, inference and modeling remain
peers, sharing computation and execution mechanisms while owning their respective
state and policies. The orchestration layer coordinates blocking weight
publication across disjoint groups. Scheduling training steps, managing
rollouts and admitting requests to a particular engine remain application decisions.

The current `WeightStore` publication mechanism holds one published version, not
multiple concurrently addressable snapshots. Live handoff creates an independent
destination store at a completed training step. Training can continue after
publication while a rollout keeps its own generation. Shared Torch parameter
injection temporarily replaces module tensor references: the same mutable
`nn.Module` cannot concurrently train and infer. Separate model templates and
adapters may share the appropriate compute-weight mechanisms. Master weights,
optimizer state and gradients remain training-owned.

Future RL can coordinate resource budgets, policy versions and trajectory
tokens/masks/log-probabilities above these owners. None of those concerns belongs
in generic weight storage, model math or the present cache allocator.

Cross-layer sharing remains model composition's responsibility: one producer
writes and consumers read the same identity. The view separates append from read;
default GPT still gives each attention block its own state. Sequence forks
share pages for the existing KV schema. Shared producer/consumer models,
compressed/recurrent state and YOCO require further work.
New state formats need explicit model contracts and compatible
allocators, rather than an assumption of an independent K/V pair for every layer.
The current allocator supports `attention.kv.nhd.v1`; accepting another model
through `TorchModelAdapter` does not by itself add compressed or recurrent state
storage support.

### Proposed recovery of fast model checks

In a future training/inference system, an explicit configuration change or a
completed weight publication could give a previously eligible adapter an
opportunity to resume lightweight checks. Once the affected adapter is idle,
it would collect fresh evidence about its model bindings and validate the
current model against the adapter's original contract. If validation succeeds
and that evidence supports reliable per-call checks, the adapter would replace
its single cached record and resume checking it on every call. A valid model
without such evidence would continue with full checks. A contract violation
would still reject the call before KV reservation.

Restoring a parameter binding can advance its dictionary revision again.
Revalidating the restored bindings gives the adapter the current revisions
it needs. The weight store checks the requested weight version and tracks
live readers. Each session's KV belongs to its model version. The adapter's
[model guard documentation](../tierweave/inference/adapters/README.md#model-guards)
describes the current behavior.

Further distributed layouts, overlap scheduling, automatic model loading and production
performance are separate work. See [package boundaries](package_structure.md),
[GPT composition](gpt.md) and [validation evidence](validation.md).
