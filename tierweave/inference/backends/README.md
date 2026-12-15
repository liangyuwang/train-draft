# Inference backends

These backends prepare component bindings, tensor cache views, cache-specific kernels and transports for
[inference](../README.md). Request admission, page assignments and valid lengths
remain in the cache owner; model computation consumes the small
[shared state protocol](../../core/model_state.py). Device selection, memory
pools and completion reuse [runtime backends](../../runtime/backends/README.md).

| Source | Responsibility |
| --- | --- |
| [torch.py](torch.py) | Runtime-backed KV storage, per-call tensor geometry, mutation guards and paged computation views |
| [computation.py](computation.py) | `PreparedComputation`: selected component instances, weight-version binding and bounded native graph preparation/replay/retirement |
| [decode.py](decode.py) | Whole-model decode variants over stable weights, metadata, workspace and KV pages |
| [generation.py](generation.py) | Device-side selection of generation rows, greedy token IDs, and position-specific logits or log probabilities |
| [flashinfer.py](flashinfer.py) | Prepared optional FlashInfer workspace, wrappers and paged attention execution |
| [distributed.py](distributed.py) | Borrowed Gloo/NCCL control binding, bounded leader command broadcast, all-rank call agreement and native TP/EP completion adaptation |
| [pipeline.py](pipeline.py) | `PipelineTransport`: prepared stage-boundary payloads, shared P2P/broadcast operations and tracked runtime completion |
| [connection.py](connection.py) | `ServingClient` / `serve_connection`: bounded streaming and control messages over a caller-established trusted connection |
| [__init__.py](__init__.py) | Inert package entry |

Backend constructors own resource options, defaults and validation. The
[GPT adapter](../adapters/gpt.py) resolves automatic selection and forwards its
copied concrete `backend_options` mapping to the selected constructor; attention components carry no workspace
budget. FlashInfer's `workspace_bytes` defaults to 32 MiB for each of its prefill
and decode workspaces, shared by compatible layers in one prepared adapter.
FlashInfer's allocation-free `describe_memory` uses the same workspace default
and metadata geometry functions as its allocator. It reports native-private
scratch separately as unknown. The distributed control storage size likewise
uses one shared sizing function. These helpers do not load native kernels or
probe free device memory; inference adapters and engine preparation consume them.
Memory declaration keys prefixed with `host.` identify persistent CPU storage.
Adapters preserve that leading prefix when nesting backend names, so cache
`host.metadata` becomes `host.cache.<index>.metadata` in the resource report.
FlashInfer's separate `supports_auto` helper checks native eligibility during
execution resolution only. Its optional-library/device probes do not run from
`describe_memory`, model construction or a repeated invocation.

Reusable Linear and fused MoE computation lives in
[modeling/backends](../../modeling/backends/README.md). Those implementations
consume tensors and an explicit device, without interpreting requests or cache
pages. The GPT adapter discovers and admits component requests and weight maps;
`PreparedComputation` constructs their native instances, binds the weight version,
accounts bytes and retires them after completion. The adapter owns that prepared
resource through its existing `prepare_compute` contract. See the
[computation lifecycle](../../../docs/inference_design.md#internal-low-precision-computation).

Component graph preparation belongs to `computation.py`, which delegates capture,
replay and actual stream retirement to runtime. It borrows admitted weight slots
and uses modeling's existing call-scoped kernel binder without discovering model
structure or changing its math. No native graph allocation occurs in the GPT
adapter; its graph options remain admission and bounded-shape declarations.

Paged Attention remains here because `FlashInferBackend` interprets the current
cache's page tables, lengths and execution phase, prepares their native plans
and manages bounded metadata/workspace. Its model-facing component still owns
QKV/output projections and consumes explicit computation state.

`decode_graph_batch_sizes` configures fixed decode wrappers for the model graph
shapes selected by the adapter. `prepare_cache` binds stable physical KV pairs
keyed by cache identity. FlashInfer uses the same optional positive integer
`max_batch_size` and `max_seq_len` limits in preparation and `describe_memory`.
The engine and model supply these bounds. Direct callers omitting a bound
reserve for every append allowed by the remaining limits and physical pages.

For a pool of `P` pages, each appending row needs at least one private writable
page after copy-on-write. In a batch of `r` rows, a row can reference at most
`P - r + 1` pages. Let `L` be the sequence limit in pages, rounded up.
The index buffer covers the maximum of `r * min(L, P - r + 1)` over every
admitted batch size. The largest batch need not require the most references.
Only appended tokens count against the input token budget. The backend checks
physical addresses and logical reference offsets against int32 at setup.
Automatic selection declines an unsupported capacity. Explicit selection
rejects it before engine allocation.

Host and device metadata each include one index per logical reference.
All eager and fixed decode wrappers for the same geometry borrow the same
device storage, so enabling more graph shapes does not multiply this cost.
Each reservation calls `plan_metadata(batch)` before forward. It fills
bounded staging, uploads the current page layout and append positions, and
prepares the native wrapper once per compatible geometry. Exact plan reuse
requires the same wrapper, phase, query length, sequence lengths and
ordered pages. The host staging buffer is
reusable after its previous upload completes. Ordinary and mixed-backend calls prepare Torch gather/scatter indices before
the engine's distributed preparation vote. A cache whose every backend declares
`requires_torch_indices = False` can skip those tensors.

At setup, `prepare_decode(batch_size)` plans a synthetic append to unused pages.
`decode_binding(state_key, batch_size)` supplies the model's capture with a
device calculation over the stable wrapper, metadata, workspace and KV pages.
The model graph owner orders subsequent metadata writes after prior replay and
drains all graphs before releasing the borrowed cache. See
[native graphs](../../../docs/native_graphs.md) for setup, memory and latency
acceptance.

`DistributedInferenceBackend` borrows the model's native group and binds the
shared communication registry once. It checks the fixed WORLD generation and
group-local rank on warm calls, without rediscovering membership. The caller
owns group initialization, timeout and destruction. All participating ranks call
the engine in the same order. The serving scheduler may supply these calls from
one leader; the backend owns command transport, while the worker loop remains
in inference serving. Construction agrees on the frozen execution descriptor once. Each call
agrees on its current phase, sequence identities, lengths, model version and CPU
token contents before model collectives; execution success is agreed after
runtime completion and before committing cache lengths. Local preflight failures
are reported by every rank, and differing nonleader input is rejected.

The agreement buffer has one runtime `PinnedPool` lease, keyed by the fixed
group/device, with `(group.size + 1) * 48` retained bytes. Its rank views remain
owned until close; it retains no call inputs or model tensors. Calls hash only
current metadata and tokens into a fixed int64 packet and use ordinary
`all_gather`, without pickle or object collectives. Reading the gathered packet
on CPU confirms completion before buffer reuse. A failed native collective is
fail-stop: buffers remain retained because completion is unconfirmed. A destroyed
or replaced group requires rebuilding the engine; the backend never destroys a
borrowed group.

Serving prepares an additional fixed command allocation on every execution-group rank.
Group-local rank zero broadcasts create, release, prefill, decode and stop
commands through the shared `broadcast` implementation. Other ranks receive
the same sequence identities and current token inputs; they do not schedule or
sample independently. Metadata uses bounded UTF-8 JSON and tokens use int64
tensors, with no pickle/object collectives. Invalid leader commands still enter
the exchange and produce `CommandRejected` after the all-rank vote completes,
so a healthy transport can receive cleanup and stop commands. Lifecycle errors
and interrupts are not recoverable command rejections. Native collective
failure remains fail-stop. Serving admission errors join the initial setup vote
before any worker waits for commands.

The caller supplies a public shared Torch `Store` (for example `TCPStore`,
`FileStore` or `PrefixStore`) for command-arrival notifications. All ranks must
use the same Store namespace and keep it alive through serving shutdown. Idle followers
wait on this CPU control channel before entering tensor broadcast, so long tool
waits neither occupy the GPU nor consume the model process group's timeout.
The explicit idle wait is one day; failure of the Store or native transport
invalidates the backend. Each serving session broadcasts a fresh nonce at setup;
its keys are retired by the leader after collective acknowledgement. At most
one command-arrival key is live, including during rejected commands. The Store
and process group remain caller-owned; neither is obtained through Torch's
private default-group helpers.

The command allocation is keyed by the fixed engine batch/query bounds, the
leader's scheduler token budget and metadata capacity (64 KiB by default).
Followers receive the token budget during setup. It retains
`56 + metadata_bytes + max_batch_size + 8 * max_tokens` bytes and is included
in backend `nbytes`; a long maximum context does not allocate a batch of maximum
context token payloads. Prefill and decode commands append one byte per row to
the identity broadcast to identify omitted outputs, greedy IDs or sampling scores.
Only the used portions are broadcast. Returned CPU tokens
are private copies, so later broadcasts cannot overwrite invocation inputs.
This later serving allocation is outside `InferencePlan`'s engine-only budget;
applications must allow for it separately. The scheduler clamps its token budget
to the engine's prepared `max_batch_tokens` before command preparation.
The scratch buffers remain owned until engine close and can be reused by later
serving sessions with the same bounds. Changing bounds requires rebuilding the
engine; command order must remain serialized with the model collectives.

The native distributed fused completion adapter certifies synchronous CPU operations and
CUDA operations joined to the current compute stream. Runtime owns the task's
completion event and retained tensor lifetime. External kernels/background
streams need their own completion adapter and are not covered by this protocol.

PP uses the same control backend and public Store. `PipelineTransport` owns the
native P2P/broadcast adaptation, while the execution graph owns stage order and
all-rank preparation votes. Payloads are allocated or validated before posting a
matched transfer. Every native Work is tracked by its COMM task; runtime retains
payloads through actual completion. The transport has no persistent tensor
allocation and borrows its group. This sequential pipeline has no microbatch or
communication/computation overlap policy.

The [connection backend](connection.py) imports public generation records and
handles from [serving/generation.py](../serving/generation.py), without importing
the concrete scheduler or DP router. `ServingClient` adapts a caller-established trusted multiprocessing `Connection`
to the serving interface consumed by the DP router. `serve_connection` owns that
endpoint's admission and closes its service on exit; the service's engine
ownership option still determines whether the engine closes. Neither endpoint
creates processes or groups, routes requests, or moves cached state. Bounded
JSON byte messages carry tokens, results, cancellation and session operations;
there are no pickled objects. Per-request forwarding and session-release workers
are bounded by the service capacities. Client cancellation may complete the
public future early, but retirement waits for the server's cleanup acknowledgement.
Connection loss fails outstanding work without replay or a claim that remote
resources were reclaimed. RPC timeouts stop waiting without cancelling the
remote operation; callers retain its ownership until completion or endpoint
shutdown.

Both endpoints must use serving protocol version 2. The handshake, session
replies and generation completions carry a boolean `available`. The client
records it before waking waiters. Once unavailable, the endpoint stays out
of rotation even if a delayed reply reports success. A release reply can
explicitly confirm that the named session is missing. Other errors propagate
without confirming retirement. See the
[routing contract](../../../docs/inference_design.md#distributed-serving-and-dp-replica-routing).

Prepare metadata once per invocation on its execution lane. Persistent backend
resources have explicit ownership and byte accounting; retired views do not
retain page tensors. Follow the [development guide](../../../docs/development/README.md)
and [inference contract](../../../docs/inference_design.md) when adding a backend.
