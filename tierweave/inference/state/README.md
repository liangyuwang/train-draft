# Sequence and cache state

This package owns inference sequence identities, committed lengths, page
assignments and append reservations. The model declares state geometry and
read/write semantics; runtime-backed allocations hold physical storage.

| Source | Responsibility |
| --- | --- |
| [cache.py](cache.py) | `PagedKVCache` and `CacheReservation`: bounded page ownership and atomic batch append |
| [__init__.py](__init__.py) | Public state exports |

Cache and reservation remain together because they share the same page ledger
and lock. A reservation owns its appended pages until the
[engine](../engine/README.md) confirms completion and commits or rolls back.
Model-facing views are invocation-scoped and come from the
[tensor backend](../backends/torch.py). No request batching, sampling or tool
lifecycle is managed here; those policies belong to
[serving](../serving/README.md).

Compute weights remain in runtime `WeightStore`; inference's
[weight loader](../weights.py) prepares its canonical values. Master weights,
optimizer state and gradients remain owned by training.
