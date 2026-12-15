# Sequence and cache state

This package owns inference sequence identities, committed lengths, page
assignments and append reservations. The model declares state geometry and
read/write semantics; runtime-backed allocations hold physical storage.

| Source | Responsibility |
| --- | --- |
| [cache.py](cache.py) | `PagedKVCache` and `CacheReservation`: bounded page ownership and atomic batch append |
| [attention.py](attention.py) | Single-layer paged state for repeated Attention calls against the same committed prefix |
| [__init__.py](__init__.py) | Public state exports |

Cache and reservation remain together because they share the same page ledger
and lock. A reservation owns its appended pages until the
[engine](../engine/README.md) confirms completion and commits or rolls back.
An idle sequence can fork its committed prefix into new sequence IDs. The
children and parent initially share all pages. A writer that needs its own
partly filled tail copies the committed slots on the inference compute lane.
When every owner appends in one batch, one writer keeps the original tail.
Commit publishes the new page tables. Rollback preserves the original prefix.
Releasing the last reference returns a page to the local pool.
Model-facing views are invocation-scoped and come from the
[tensor backend](../backends/torch.py). No request batching, sampling or tool
lifecycle is managed here; those policies belong to
[serving](../serving/README.md).

Compute weights remain in runtime `WeightStore`; inference's
[weight loader](../weights.py) prepares its canonical values. Master weights,
optimizer state and gradients remain owned by training.

Distributed execution preserves the same sequence identities and committed
lengths across its group. Allocated contents remain local: TP stores local KV
heads, EP with local Attention stores full KV, and PP stores only its stage's
declared layer states. Placement is supplied by the adapter; the page ledger
does not discover or implement a parallel strategy.

The cache gives each native backend its stable physical KV tensor pairs after
allocation. Backends implement `prepare_cache`, `run` and idempotent `close`.
A cache can also take `max_batch_size`, a positive integer bounding rows per
append. The engine supplies its prepared limit. Standalone caches default to
`None` and rely on page availability. A backend declaring
`memory_depends_on_batch_size = True` receives `max_batch_size` and
`max_seq_len` in `prepare_cache` for sizing shared-prefix metadata.
A backend with per-batch planning implements `plan_metadata(batch)`. Preparing
reservation views calls each distinct planner on the consuming lane before
model forward. Layers sharing a backend use the same plan. Model positions
belong to the invocation. Torch gather/scatter indices are prepared before the engine's
distributed preparation vote whenever any state uses ordinary Torch or its
backend has no explicit `requires_torch_indices = False` declaration. The engine drains any model graph borrowing
the cache before returning the pages and retiring the cache backends.

`prepared_batch(views)` recognizes the exact immutable view mapping of a live
reservation in this cache by identity. Commit and rollback retire that identity
with the reservation. Foreign and caller-created mappings retain their own
model-facing computation semantics.

`prepare_attention_cache` supplies a private cache for a fixed batch and a
single `KVCacheSpec`. On one consuming stream, call `reset(length, phase)`
for a live view. After a successful initial prefill, `commit_prefix()`
publishes that history. Further resets roll back the previous append,
reserve a fresh view and fill the new positions with NaNs so skipped writes
are visible. `close()` retires any active view and releases the cache.
Both commit and rollback await stream completion. Explicit FlashInfer uses
the same [paged backend](../backends/flashinfer.py) as the inference adapter.
