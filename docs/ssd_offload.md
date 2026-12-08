# Proposed SSD offload

**Status: design agreement only; SSD offload is not implemented.** This document
adds no configuration options, storage backends or placeholder APIs. Existing
training and inference behavior is unchanged. See [CPU offload](cpu_offload.md)
for implemented component placement and [retained sessions](inference_design.md#retained-sessions-for-agent-turns)
for the current GPU-resident session lifecycle.

SSD, initially local NVMe, is an optional capacity tier. Its priority depends on
host-memory pressure and how often the offloaded state is needed. Asynchronous
I/O alone does not establish compute overlap or a throughput improvement.

## Ownership

Keep the single `tierweave` namespace and the existing state owners. Reuse the
shared task, resource, lease and completion mechanisms when implementing a real
consumer; do not introduce a second executor or a speculative cache framework.

| Owner | Responsibility |
| --- | --- |
| `runtime` and its backends | Generic storage reads/writes, bounded staging buffers, transfer resources, completion and safe reclamation. Native filesystem/AIO/GDS operations, device requirements and optional imports belong in backends. |
| `runtime.WeightStore` | Compute-weight backing, copies, readers and publication versions. It does not acquire ownership of master weights, optimizer state or KV policy. |
| `training` | Authoritative master weights, optimizer state and gradients; per-block component placement, owner/shard selection, prefetch/writeback planning and update/commit timing. |
| `inference` | Cold-session selection, logical cache locations, eviction/reload policy, capacity admission, model-version validation and request resumption. Cache-layout-specific adaptation stays in inference backends and consumes generic runtime transfers. |
| `modeling` | Computation, state geometry and cache semantics. It consumes prepared weight/cache views and remains unaware of disk paths, I/O queues or eviction policy. |

Storage location and execution device are separate. SSD holds a representation
that must be made available before computation consumes it. A first transport
may use SSD-to-CPU staging followed by CPU-to-device transfer; compatible direct
storage paths can be added behind backends without changing state ownership.
Existing I/O libraries should supply native operations where practical. For
example, [DeepNVMe](https://www.deepspeed.ai/tutorials/deepnvme/) provides tensor
I/O with asynchronous and GDS paths. This is a reuse candidate, not a selected
or required dependency.

## Placement and bounded memory

Training placement remains **per block, per component**, resolved before layout
planning and allocation. Different blocks may choose different storage tiers.
Shared/tied parameters retain one canonical identity and consistent placement
across their uses; optimizer ownership and complete mathematical units are
preserved. No model-wide SSD switch should silently override those choices.

Logical placement does not require one file or one I/O request per block.
Compatible physical ranges may be packed or transferred together while keeping
each block's readiness, version, consumers and retirement obligations. Physical
I/O aggregation must not merge model blocks or wait for future producers merely
to fill a batch. KV uses its declared logical state identities and cache blocks,
including cross-layer sharing; disk layout does not force identity to a layer
number or equate a cache page with a model block.

Current compute-weight backing remains allocated as CPU tensors, including
mirrors of resident weights. Adding an SSD copy alone would not release that
memory. Actual SSD offload requires a bounded CPU working set, explicit load and
writeback, and a valid backing representation after a host copy is released.
Training state and inference cache need the same explicit memory accounting
within their own owners. A file is not interchangeable with a directly
accessible, coherent shared CPU tensor arena.

Planning must account for staging/cache capacity, in-flight I/O, read/write
volume, effective storage bandwidth and shared transfer paths. Preload only
within admitted bounds and apply backpressure when slots are unavailable.
Reusable descriptions belong in preparation; live I/O completions and buffer
leases belong to each execution. Storage misses must have explicit readiness
dependencies rather than hidden blocking file reads inside model computation.

## Completion and failures

A read must complete successfully before its destination can be consumed.
A write source must remain stable and retained until actual I/O completion;
the last valid copy cannot be evicted before a replacement is ready. Preserve
in-flight readers and update versions when reusing storage or publishing new
contents. Training and inference decide the semantic commit points; runtime
reports physical completion without deciding that an optimizer step or cache
append has committed.

Cancellation or a caller timeout does not prove that I/O has stopped. Buffers
and storage ranges remain protected until completion or confirmed cancellation.
Partial reads/writes, capacity exhaustion and other I/O failures must not expose
incomplete contents, publish a successful version or silently replace missing
state. Failed operations retain whatever resources are needed for safe cleanup.

## Temporary offload and checkpointing

Temporary offload extends a running job's working set. Its files may represent
different buckets at different update stages and need not contain RNG,
application progress or a consistent distributed snapshot. They carry no
implicit restart, cross-layout restore or crash-durability guarantee. Successful
I/O completion and a committed recovery checkpoint are separate contracts.

[Training checkpointing](checkpointing.md) continues to own coordinated capture,
state/schema/version validation, persistence, publication and restore. If live
state later resides on SSD, snapshot capture must obtain a consistent version
through that state's owner; it must not simply relabel mutable offload files as
a checkpoint. Any future file reuse needs explicit snapshot immutability,
lifetime and persistence guarantees. Cold KV storage likewise does not promise
durable conversation recovery or persist application-owned tool/dialogue state.

## Implementation priorities

Continue improving the existing GPU/CPU paths. Introduce SSD through a concrete
capacity requirement, with the training and inference tracks proceeding
independently:

1. **Training:** when CPU memory limits the workload, start with master weights
   and optimizer state. Preserve per-block placement and owner sharding; bound
   host staging and pipeline bucket reads, updates and writeback. Measure the
   per-step I/O requirement against available bandwidth before claiming overlap.
2. **Inference:** within the existing [cache roadmap](inference_design.md#agent-oriented-continuation-learning-from-sglang),
   establish CPU KV offload/reload and completion-safe eviction first, then add
   SSD for cold retained sessions, including long tool waits. Restore the needed
   state before resumption and preserve full model-version, position/mask,
   schema and layout compatibility. Active decode must not acquire per-token
   disk reads by default.
3. **Later consumers:** evaluate frequently streamed compute weights, gradients
   and activations separately. Their access patterns may require different
   policies; they are not initial default SSD targets. Future training/inference
   coordination may also offload optimizer/master state during long inactive
   phases, but no joint engine or online state-synchronization API is added now.

[SGLang HiCache](https://docs.sglang.io/docs/advanced_features/hicache_design)
is a reference for GPU/host/external-storage caching and prefetch/writeback
policy. Reuse compatible storage/transport implementations while retaining
TierWeave's own state lifecycle. Implementing this design will require tests for
bounded memory, numerical/cache equivalence, distributed ordering, failures and
retirement, followed by target-system I/O and latency measurements.
