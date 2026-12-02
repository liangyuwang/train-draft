# Future inference and KV cache ownership

This document records design agreements for future implementation. There is no
inference engine, KV cache manager or incremental decoding implementation in the
current reference GPT. The names `PrefillEngine` and `DecodeEngine` describe
planned roles, not existing APIs. This agreement adds no runtime interfaces or
dependencies and leaves training behavior unchanged.

## Reuse modeling

Training, prefill and decode reuse `modeling` for model structure and mathematical
components. Component, Block and Model factories remain the composition points;
existing libraries may supply different kernels or adapters for each workload.
Inference should not require a second copy of the GPT architecture. A change of
implementation must make any parameter or cache-format compatibility explicit.

Modeling must not import a concrete inference engine or runtime allocator.
Model-facing cache access is expressed through small abstract protocols and
explicit invocation data. Request scheduling belongs to inference; generic
storage and execution mechanisms belong to runtime. Any future shared contracts
must preserve these dependency directions. Their concrete types and package
locations are not prescribed here.

## Responsibilities

| Layer | Responsibility |
| --- | --- |
| **Modeling: Attention, Block and Model** | Define the state contents, representation, position/mask semantics, valid read/write operations and producer/consumer relationships. Attention performs cache-aware computation; Model composition decides where cross-layer state is produced and consumed. |
| **Inference engine** | Own request/sequence lifecycles, prefill/decode scheduling, sequence positions and logical valid lengths. Bind explicit cache handles/views to each call; request capacity, arrange handoff, and decide reuse or release within the model's declared semantics. |
| **Runtime** | Provide physical allocation, views, transfers, capacity accounting and completion tracking. Keep storage alive through its actual readers/writers and recycle it only after they complete. Runtime does not infer token meaning or decide semantic cache reuse. |

“Attention manages KV cache” refers to its representation and computational
semantics. It does not make Attention a global request scheduler or allocator.
For example, a sliding-window implementation defines which history is needed;
the engine may reclaim history only when that declaration permits it. An engine
release decision does not authorize immediate reuse of storage still in flight.

The runtime's existing `WeightStore` and training's retained weight cache manage
model weights. They are not KV caches or an already implemented KV allocation
service. Future cache storage may reuse generic runtime mechanisms without
putting request policy into the shared layer.

## Explicit per-call cache access

Each prefill/decode call receives the appropriate cache handle or view explicitly,
together with sequence mapping, positions and relevant read/write ranges. This
may use a model-facing context argument; no argument name, context class, tensor
layout or paging scheme is fixed by this agreement.

Request-owned cache state must not be hidden in mutable model attributes, module
globals or a construction factory's closure. One model instance may serve many
requests. Construction settings and group handles can remain bound to a module;
the active request and its cache are invocation data.

Explicit access does not require immutable cache contents: an Attention module
may append or update declared regions through its handle. Per-call metadata and
ownership must make those writes unambiguous, and overlapping accesses must have
declared dependencies. Compatible prefill and decode calls continue the same
logical cache history; they need not duplicate it or use the same physical
kernel layout.

Reuse requires compatible model weights/version, cache schema, token history,
positions and masking semantics. The engine checks that compatibility using
model-provided requirements. A matching pointer or request identifier alone is
not sufficient. Switching weight versions requires an explicit compatibility
decision or invalidation rather than silently continuing with old cached values.

## Cross-layer sharing and other state forms

Do not require one independent cache per Attention layer. Model composition may
declare one producer and several consumers, including shared K/V across layers.
It decides when a value is computed and which consumers use it; a consumer read
must not implicitly append a second copy merely because another layer runs.
The engine manages the logical shared lifetime, and runtime tracks actual access
completion before releasing the backing storage.

Cache identity is independent of layer index. The access contract must leave room
for per-layer state, cross-layer shared state, compressed representations and
recurrent state that is not a pair of K/V tensors. Sharing between layers also
does not automatically permit sharing between requests; that requires a separate
compatible reuse decision. This keeps room for YOCO-style composition without
implementing YOCO or fixing its protocol now.

## Training and current limits

Ordinary training keeps the current pure full-sequence path without persistent
inference-cache mutation. Replay must not append to a request's cache a second
time. A future training algorithm that needs state must define its own explicit
autograd/replay contract; inference-cache reuse does not imply that contract.

The current `execution_blocks()` declaration and single-Tensor `FunctionalBlock`
are training adaptation boundaries. They neither define an inference partition
nor provide fine-grained handling of structured cross-layer state. A future
inference adapter will bind the model's cache-aware calls to runtime scheduling.
Cache-aware Attention, request batching, allocation/paging policy and prefill/
decode execution remain unimplemented. See [GPT composition](gpt.md),
[runtime architecture](architecture.md) and [package dependencies](package_structure.md).
