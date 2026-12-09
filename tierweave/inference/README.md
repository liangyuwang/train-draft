# Inference

Inference owns compute-weight loading, sequence state, cache capacity and request
scheduling. Model math and cache formats belong to [modeling](../modeling/README.md); physical storage,
compute weights and completion belong to [runtime](../runtime/README.md).
There is no dependency on training.

| Source | Responsibility |
| --- | --- |
| [contracts.py](contracts.py) | Model-independent `InferenceAdapter`, `ModelLimits`, `DistributedExecution` and `PipelineExecution` |
| [adapters](adapters/README.md) | Prepared model admission, parameter injection and GPT adaptation |
| [backends](backends/README.md) | Prepared component/native graph resources, paged tensor access, cache-specific kernels/workspaces and native distributed control adaptation |
| [backends/connection.py](backends/connection.py) | `ServingClient` / `serve_connection`: serving endpoints over a caller-established trusted connection |
| [weights.py](weights.py) | Canonical compute-weight validation and loading into a fresh runtime `WeightStore` |
| [engine](engine/README.md) | `InferenceEngine`: resource preparation, cached execution transactions and lifecycle; graph construction and communication certification |
| [state](state/README.md) | `PagedKVCache`: bounded pages, sequence lengths and transactional append reservations |
| [serving](serving/README.md) | Generation handles, leader-owned scheduling, retained sessions, distributed workers and DP replica routing |
| [__init__.py](__init__.py) | Public exports; importing them does not load Torch or kernels |

Public entry points remain under `tierweave.inference`. Internal code imports
the owning leaf module: `engine.execution`, `state.cache`,
`serving.generation`, `serving.scheduler`, `serving.worker` or `serving.routing`.
Generation records and handles do not import the scheduler; the router and
connection backend reuse them directly. These feature packages keep resource
ownership intact: the engine owns one execution transaction, the scheduler
owns request/session state, and backends own their prepared native resources.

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
routing compose these same interfaces. HTTP, prefix sharing and session migration
are not implemented.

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

For weight loading, start with `load_weights(adapter, source, device="cpu")` in
[weights.py](weights.py): canonical parameter tensors or a plain weights-only
Torch file initialize a caller-owned `WeightStore`. `InferenceEngine(weight_values=...)`
owns its new store; `weights=store` borrows an existing one. Model recipes own
format/configuration interpretation and tied-source normalization; buffers remain
adapter-owned. Each physical parameter has its own dtype: dense floating sources
may be converted, while raw FP8/int8/uint8 payloads must match exactly. Checkpoint
scales are ordinary declared parameter slots and share weight leases and versions.
Logits and KV storage use independent adapter dtype declarations. See the
[loading contract](../../docs/inference_design.md#loading-compute-weights)
for exact source validation, dtype, ownership and version rules. Loading reuses
runtime storage without depending on training checkpointing, and does not provide
online updates or cross-layout resharding.
For TP, EP and PP, sources must contain each rank's exact local parameter tensors
and its replicated parameters. EP expert paths retain global expert IDs; PP
paths retain global block IDs. The loader does not partition a full checkpoint or infer
a shard layout from source shapes. Model recipes can construct these local
inputs from the explicit shared parameter-sharding declarations.

See the [parent source map](../README.md) and
[development rules](../../docs/development/README.md) before extending this layer.
