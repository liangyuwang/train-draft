# Cached execution

The engine consumes an explicit inference adapter. It owns each cached call's
weight readers, append transaction, runtime execution and completion decision.
It does not discover model components or schedule generation requests.

| Source | Responsibility |
| --- | --- |
| [execution.py](execution.py) | `InferenceEngine`: preparation, collective admission, execution, commit/rollback and completion-safe close |
| [resources.py](resources.py) | `InferencePlan` and `plan_inference`: allocation-free local capacity accounting, budget checks and shared compiler execution preview |
| [graph.py](graph.py) | Compute/download graph construction and declared communication certification |
| [pipeline.py](pipeline.py) | Forward stage ordering, collective preparation and pipeline task-graph construction |
| [__init__.py](__init__.py) | Public engine export |

Graph construction acquires no invocation resources. The same prepared graph is
bound to current tokens, cache reservation and weight lease for each call.
Admission and outcome agreement remain with the engine; the native transport
lives in [backends/distributed.py](../backends/distributed.py). Model discovery
belongs to [adapters](../adapters/README.md).

`plan_inference(adapter, device_type="cpu", ...)` previews the same capacity
calculation that setup stores in `engine.plan`. It reports local weight/KV,
adapter and control payloads, bounded call payloads, host staging/backing/transfers and
explicit unknown costs. `memory_budget_bytes` admits known capacity plus the
caller-supplied `reserve_bytes`; it does not prove the full device peak. The
plan retains no model, tensor, process group or task action. Distributed setup
uses its small control buffer to agree plan errors before larger allocations.
Persistent adapter declarations beginning with `host.` are reported separately
in `host_persistent_bytes`; CPU budgets include them and CUDA budgets exclude them.
When an adapter has automatic choices, an unresolved preview reports their
storage as unknown. Setup first invokes its optional allocation-free
`resolve_execution` hook, then plans and checks the selected concrete resources
before allocating them. The immutable selection participates in setup agreement.
The engine does not inspect backend names or discover model implementations.

`max_batch_tokens` bounds `batch * query_length` before staging or KV reservation.
Its default is the existing `max_batch_size * max_seq_len` limit. Serving clamps
its token budget to this bound. Preparation does not add per-token accounting,
model discovery, synchronization or task nodes. See the
[resource contract](../../../docs/inference_design.md#resource-preparation-and-admission)
for budget scope, excluded storage and a preview example.

Prefill and decode use the same execution path. Successful completion commits
the entire append batch. Rollback and weight-reader release require confirmed
runtime completion; otherwise the engine retains the affected resources.
An adapter can prepare a decode calculation once the empty cache and the real
weight lease are available together. Each call orders metadata updates on the
compute lane before model execution and the existing distributed preparation
agreement. Shutdown drains the adapter's calculations before returning KV pages.
The [inference guide](../../../docs/inference_design.md) describes caller-owned
groups, fixed model versions and supported layouts.

TP/EP use one admitted model call per rank. Basic PP transfers hidden states in
declared order. Direct `prefill` and `decode` calls broadcast full logits to all
ranks. For `generation_step`, the final stage sends the requested token IDs
and last-position scores to the leader. Empty selections still join completion
and commit each append. The engine consumes `PipelineExecution` rather than
discovering GPT modules. Each stage's weight lease and append reservation cover
only its local state; committed lengths still advance together after group-wide
success. Training's pipeline schedules and optimizer policy are unchanged.

Direct `score` calls use the same append and completion protocol. Ranks
agree on the ordered score positions, query batch, mode and temperature
during admission. A scoring call admits up to `max_batch_tokens` selected
positions. A configured local memory budget covers coordinate tensors,
gathered vocabulary rows, FP32 conversion and normalization on the selecting
rank. The PP leader accounts for its receive buffers. Extra CPU download
capacity is charged on the leader when the selected outputs exceed the
ordinary host-transfer allowance. Admission uses the size of the current
request. Top-k transfer carries both FP32 values and int64 IDs.
The model still computes the full vocabulary projection on its execution
device. TP/EP select on the replica leader and PP selects on the last stage
before sending the selected tensors to the leader.

`score_full` binds the same execution and selection graph to a complete batch
with positions starting at zero and no KV reservation. A zero-page engine
holds compute weights and forward resources for these calls. A cached engine
can score a complete batch while its existing sequences remain live.
`fork(parent_id, child_ids)` collectively creates new sequence IDs from a
committed prefix. All participants agree the IDs, prefix length and weight
version. Each rank shares its own TP/PP-local KV pages.
