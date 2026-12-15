# Inference

Inference owns compute-weight loading, sequence state, cache capacity and request
scheduling. Model math and cache formats belong to [modeling](../modeling/README.md); physical storage,
compute weights and completion belong to [runtime](../runtime/README.md).
There is no dependency on training.

| Source | Responsibility |
| --- | --- |
| [contracts.py](contracts.py) | Model-independent adapter, limits, distributed execution, `GenerationRows` and `ScoreSelection` |
| [adapters](adapters/README.md) | Prepared model admission, parameter injection and GPT adaptation |
| [backends](backends/README.md) | Prepared component/native graph resources, paged tensor access, cache-specific kernels/workspaces and native distributed control adaptation |
| [backends/connection.py](backends/connection.py) | `ServingClient` / `serve_connection`: serving endpoints over a caller-established trusted connection |
| [weights.py](weights.py), [weight_source.py](weight_source.py) | Validate compute weights, bind source rectangles to the shared reshard plan and load a fresh runtime `WeightStore` |
| [engine](engine/README.md) | `InferenceEngine`: resource preparation, cached execution transactions and lifecycle; graph construction and communication certification |
| [state](state/README.md) | `PagedKVCache`: bounded pages, sequence lengths and transactional append reservations |
| [serving](serving/README.md) | Generation handles, leader-owned scheduling, retained sessions, distributed workers and DP replica routing |
| [benchmark.json](benchmark.json) | Declare prefix reuse comparisons for the benchmark suite |
| [__init__.py](__init__.py) | Public exports; importing them does not load Torch or kernels |

Public entry points remain under `tierweave.inference`. Internal code imports
the owning leaf module: `engine.execution`, `state.cache`,
`serving.generation`, `serving.scheduler`, `serving.worker` or `serving.routing`.
Generation records and handles do not import the scheduler; the router and
connection backend reuse them directly. These feature packages keep resource
ownership intact: the engine owns one execution transaction, the scheduler
owns request/session state, and backends own their prepared native resources.

## Scoring token positions

With `engine.create("a")` and `engine.create("b")` already called, score the
next-token distributions at two positions of the new batch.

```python
from tierweave.inference import ScoreSelection

selection = ScoreSelection(positions=((0, 2), (1, 0)), top_k=8, temperature=2.0)
targets = engine.score(("a", "b"), tokens, selection=selection)
```

Here `tokens` is a CPU int64 tensor of shape `[2, query_length]` with at least
three query positions. Positions follow caller order, allow repeats and start
at zero within this append. The replica leader receives CPU
`targets.values` and `targets.token_ids` of shape `[2, 8]`. Values are FP32 log
probabilities normalized over the entire vocabulary at the supplied temperature
(a finite positive normal FP32 value).
The selected probabilities may sum to less than one. Followers receive `None`.
Set `token_ids=(id_a, id_b)` to get one log probability per position, or pass
positions alone at temperature one for raw vocabulary logits in the model's
output dtype. Both return `targets.token_ids=None`. An empty position tuple
advances KV and returns tensors with zero rows. The caller releases each
sequence when finished. See [engine admission](engine/README.md).

For a complete sequence whose KV will have no further consumers, use
`score_full(tokens, selection=...)`. Each row starts at position zero.
The selection and result follow the same contract as `score`. This call also
works alongside live sequences without consuming their pages. Set
`num_pages=0` on a scoring-only engine to omit the entire KV pool.

```python
from tierweave.inference import InferenceEngine, gpt_adapter

with InferenceEngine(gpt_adapter(model), num_pages=0) as teacher:
    targets = teacher.score_full(tokens, selection=selection)
```

To generate several continuations, prefill a parent once and call
`engine.fork("prompt", ("left", "right"))` before appending the first
divergent tokens. Each child inherits the parent's committed length and
shares its pages. An append to a shared partial page uses copy-on-write.
The parent and children can be continued or released in any order. Retain
the last prompt logits if they are needed to sample each branch's first
token. A fork inherits KV state only, within the same engine and weight version.

## Comparing inference implementations

From the repository root, import the [inference workload helpers](../../benchmarks/workloads/inference.py)
from `benchmarks.workloads.inference`. Prepare the
reference and candidate engines with the same weights, batch order and cache
histories. On each engine, create one sequence per prompt and pass the same
CPU int64 tensors to `run_decode_trace(engine, sequence_ids, prompts, continuation,
warmup=..., prefill_chunk_size=...)`. It appends to those sequences and returns
timings in seconds plus completed CPU logits for every continuation step.
Prefill and warmup have separate timings. The caller owns sequence release.
Use `compare_decode_logits(reference, actual, rtol=..., atol=...)` to obtain
one accuracy check per step, including warmup. Each comparable pair records
the maximum absolute error and the number of changed argmax tokens.

`run_greedy_serving(engine, prompts, steps=..., warmup=..., prefill_chunk_size=...)`
borrows a local engine for a burst of prompt rows. Start with sufficient free
KV pages and sequence IDs available for the workload. It measures time from
burst submission to each request's first token publication and records
`steps` publication intervals per request after warmup. Compare the returned
token sequences with `compare_greedy_sequences` for exact generated-token
agreement. The [eager and CUDA graph benchmark](../../scripts/benchmark_decode_graph.py)
applies both workloads to identical fixtures and separately probes native replay.
Its JSON report retains the measured times when an accuracy check fails.
`accuracy_failures` identifies the zero-based repeat and step or request,
the acceptance criterion and the observed metrics. A case-wide logit maximum
or argmax count is `null` if any step lacks that measurement. A completed run
that misses either the accuracy or speedup criterion exits with status 1.

### Compare explicit prefix reuse

Use the [benchmark command](../benchmarking/README.md#run-a-comparison) or
borrow an idle local engine with an empty KV pool. Supply a CPU int64 prompt
of shape `[1, P]` and a fixed CPU int64 continuation of shape `[B, D]` for
at least two branches. Allow one full `B * P` prefill and enough pages for
`B` independent sequences of length `P + D`.

```python
from benchmarks.workloads.inference import prefix_reuse_case
from tierweave.benchmarking import run_benchmark

case = prefix_reuse_case(engine, prompt, continuation)
report = run_benchmark(case, ["fork"], warmup=2, repeats=5)
```

The reference prefills all copies of the prompt in one batch. The candidate
prefills one sequence, keeps it as the first branch and forks the remaining
branches. Both replay the same decode tokens. Each sample starts with sequence
creation, includes prefill and any fork, and ends after the requested steps
return completed last-position logits on CPU. Set `D=0` to stop after branch
creation. The case releases its sequences outside timing. The caller owns
the engine and must keep it exclusively available throughout the comparison.

After the timer stops, the workload checks each sample's CPU logits for
shape, dtype and finite values, then checks committed lengths and page use.
A separate observation checks the last prompt logits and every decode step
within tolerance. The report also counts different argmax decisions.
An additional untimed prefix-only observation checks the committed prefill
token count and physical pages before and after fork. This catches a fork
that duplicates KV even when its logits match, including short prefixes whose
tail pages become private during decode. Both the independent reference and
the candidate must match their expected page counts and committed lengths.
Failed path checks retain the timing samples and report a mismatch.
`metadata.prefill_tokens` counts committed tokens in the initial prefill.
Work hidden inside a backend is outside this measurement.
`metadata.prefill_pages` and `metadata.fork_pages` record prefix-only occupancy.
`metadata.kv_pages` counts occupied physical pages after the last commit,
before release. Both strategies reserve the same `conditions.kv_pool_bytes`.
The pool must fit the independent workload before either strategy starts.
All state and page inspections, including the extra prefix observation, run
outside the timed region. Cleanup releases only successfully created sequences
and attempts every owned branch even if one release fails.
These measurements describe explicit sharing within one group. Automatic
prefix lookup across requests and serving latency are outside this case.

## Execution backends

Reusable Linear/MoE kernel implementations live in
[modeling/backends](../modeling/backends/README.md). Inference adapters admit their
use and hold a [prepared computation backend](backends/computation.py), which
creates native instances, binds current weights/model versions and retires
their resources after completion. Paged Attention adaptation stays in inference
because its planning depends on current cache pages, lengths and phase.

Start with the [inference guide](../../docs/inference_design.md) for usage,
ownership and first-stage limitations. The engine accepts an explicit adapter
and pins a complete weight version. `gpt_adapter(model)` adapts an evaluation GPT;
other models can supply the same inference contract. Prefill and decode are two entry points of
the same executor. A serving instance exclusively borrows that engine until
closed. `create_session()` and `submit(..., session_id=...)` retain KV between
turns; submit only each turn's new tokens. `release_session()` waits for safe
release, and service close releases all its sessions. One session permits one
live job, while idle sessions retain pages without occupying a batch slot. See
the [session contract](../../docs/inference_design.md#retained-sessions-for-agent-turns)
for pending-token handling, capacity and cancellation. Distributed serving and DP replica
routing compose these same interfaces. Explicit forks belong to the direct
engine API. Serving sessions retain their own histories on their original replicas.

`plan_inference(adapter, ...)` previews local engine resource capacities and the
execution graph before allocating engine weights, KV or native workspaces. The
same setup calculation is available as `engine.plan`. An explicit memory budget
admits known payloads plus a caller reserve; unknown native/model costs remain
visible, so admission does not guarantee a whole-device memory peak. CPU backing
and transfer copies are counted separately from device payloads. The prepared
`max_batch_tokens` bounds each call's batch size times query length, and serving
clamps its token budget to that limit without adding per-token resource scans.
See [resource preparation](../../docs/inference_design.md#resource-preparation-and-admission)
for the preview example, distributed setup and accounting scope.

## Distributed execution

The distributed engine path admits TP computation with replicated tokens and
logits. Attention stores only its local KV heads, while each rank retains the
complete token history for the same sequences. Dense FFN computation uses its
declared TP parameter shards. SP is disabled and CP has degree one; neither
sequence-sharded input nor distributed context-cache execution is implemented.
Weight, token and KV layouts are checked together by the adapter rather than
inferred independently by the engine or allocator.

`build_replicated_expert_parallel_moe` adds complete-expert EP with replicated
token boundaries: each token is routed once, and outputs are restored on every
rank. Native TP and EP can share the same group and handle; separate nested groups
are not admitted. `gpt_adapter` binds their declarations through one
`DistributedExecution` contract.

For PP, `build_pipeline_gpt` constructs only the chunk declared for its rank by
the shared `PipelineLayout`; `gpt_pipeline_adapter` admits that local computation.
Each stage owns its weights and KV and receives explicit positions. Ordered
stage-boundary transfers and the final-logit broadcast reuse shared communication
and runtime completion. The initial path requires one chunk per rank and at
least one whole block per stage, with registered components and default GPT
blocks. Custom block/model composition, cross-stage shared state, virtual stages,
TP/EP inside a stage and overlapped microbatches are not implemented. See the
[EP and PP examples](../../docs/inference_design.md#expert-parallel-cached-execution).

The low-level engine API is collective: every member of the declared process
group calls it in the same order. Create and release the same sequence identities,
and provide identical sequence batches and token tensors to `prefill` and
`decode`. Chunked prefill, single-token decode and multi-sequence batches share
this contract.

For serving, group-local rank zero constructs
`InferenceServing(engine, control_store=store)`; every other member calls
`run_serving_worker(engine, control_store=store)`. Only the leader accepts requests,
selects batches, samples tokens and decides cancellation. Followers execute its
ordered engine commands. The caller supplies a public Torch distributed `Store`
in the same namespace on every rank and keeps it alive until shutdown. Idle
followers wait for its CPU notification before entering tensor collectives, so
tool waits do not consume the model process group's timeout. The caller owns
process-group and Store initialization and retirement. See the
[backend guide](backends/README.md) for transport, bounds and completion ownership.

Prepared model communication is certified as a completion-ordered runtime
operation. Admission compares the current call and cache lengths before model
collectives; a rejected call rolls back successful peers' reservations and
releases their weight readers. Cache lengths are published only after successful
completion across the group. Execution failures invalidate the engine, and
resources are released only after the runtime confirms completion. If a rank
fails during a collective or never calls the operation, native process-group
timeouts still apply. Unconfirmed completion retains resources for safety;
this path does not implement communicator recovery or fault-tolerant serving.

## Replica routing

`InferenceRouter(replicas)` accepts local `InferenceServing` instances or
`ServingClient(connection)` endpoints. Each replica may be a single-rank service
or the leader of a TP, EP or PP execution group. A remote leader runs
`serve_connection(service, connection)` on the other end of a caller-established
trusted connection; this adapter creates neither processes nor process groups.
Replicas must have matching model limits and model versions, with independently
owned weights and KV. Online weight synchronization is not part of routing.

The router exclusively borrows its endpoints: all their requests and sessions
must enter through it. New jobs choose an available replica by pending/active
load, with retained-session counts and rotating ties. A retained session stays
on its chosen replica until explicit release, including while waiting for tools.
Accepted jobs and existing sessions never silently migrate or replay after
failure. An endpoint's synchronous `queue.Full` refusal can select another replica
for a new stateless job; asynchronous remote errors are returned through the
original handle.

Submission returns the endpoint's `GenerationHandle`, preserving streaming,
cancellation and async results. `handle.retired` separately acknowledges actual
job retirement; successful session jobs retain their KV for the next turn.
Request identities and router capacity remain reserved until retirement, even
if cancellation completes the result future earlier. A failed retirement reports
unconfirmed cleanup, not reusable cache storage. The router retains no completed
handles. Blocking router calls belong on application threads, not on serving
worker or endpoint reader threads inside future callbacks.

Router close cancels and joins its jobs and releases its retained sessions.
`own_replicas=True` also closes the endpoints; otherwise they remain caller-owned.
Closing a remote endpoint closes its service, while the service's `own_engine`
option controls engine ownership. These mechanisms implement independent DP
replicas over local or connected endpoints. Attention-DP coupled to EP, cached
SP/CP execution, cross-replica KV sharing and train/inference coordination remain
future work.

## Computation weights

Pass a canonical tensor mapping or weights-only Torch file to
`load_weights(adapter, source, device="cpu")` to load exact rank-local weights.
`InferenceEngine(adapter, weight_values=source)` owns the newly loaded version-zero
store. `weights=store` borrows a store at the specified version. Each physical
parameter declares its dtype. Dense floating sources can convert to FP32, FP16 or
BF16. Raw FP8 and integer slots require the exact target dtype. Format conversion,
model configuration, buffers and tied aliases belong to the model recipe.

For full canonical weights and a tensor- or pipeline-parallel target, declare the
source once and use the same engine entry point on each rank.

```python
from tierweave.inference import InferenceEngine, WeightSource

source = WeightSource.from_full(canonical_weights_or_file)
with InferenceEngine(local_adapter, weight_values=source) as engine:
    ...
```

The loader maps logical identities `("weight", canonical_parameter_name)` into
the adapter's local model names. Torch adapters expose declared parameter shards,
including disjoint fused QKV ranges. Other local parameters take their complete
declared model shape. EP names contain global expert IDs and PP names contain
global block IDs. A source may include parameters belonging only to other ranks.
A plain file is loaded into CPU memory. For sharded or large sources, supply
a `WeightReader` with a `layout` attribute and `read` method, or wrap them as
`WeightSource(layout, read)`. `CheckpointManager.open_weights()` returns such a
reader directly. The loader requests only the needed regions. The synchronous
`read(slot, offset, extent)` returns a dense CPU tensor of the declared source
dtype. All reads must see one immutable source generation. Slots grouped as
replicas declare equal values. The loader takes the first ordered replica.
`WeightSource.from_mapping(layout, {slot: tensor, ...})` binds CPU shards already
in memory. See the [shared layout contracts](../resharding/README.md).

Custom adapters can pass `target_layout` and `target_participant` to
`load_weights` or `InferenceEngine`. Target slot keys identify local canonical
model names, and tensor IDs identify the source's logical weights. The participant
defaults to the distributed adapter's global rank, or zero on a single rank.
A target may describe all participants or just this rank. When one source
rectangle covers a local parameter, registration copies it directly. Otherwise
the loader assembles the local parameter from its planned rectangles. All
copies must succeed before the caller receives the fresh store. A fresh engine starts with empty KV state.

For an in-memory weight handoff, `weight_target(adapter, device=...)` describes
this participant's destination layout and resident storage specs. Pass
`target_layout` and `target_participant` to select explicit coordinates. Target
slots use canonical model names and their specs carry the runtime storage keys.
Open the resulting store with `InferenceEngine(adapter, device=..., weights=store,
model_version=published_version)` to prepare the model and a fresh KV cache.

See the [parent source map](../README.md) and
[development rules](../../docs/development/README.md) before extending this layer.
