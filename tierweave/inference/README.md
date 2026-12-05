# Inference

Inference owns compute-weight loading, sequence state, cache capacity and request
scheduling. Model math and cache formats belong to [modeling](../modeling/README.md); physical storage,
compute weights and completion belong to [runtime](../runtime/README.md).
There is no dependency on training.

| Source | Responsibility |
| --- | --- |
| [contracts.py](contracts.py) | Model-independent `InferenceAdapter` and `ModelLimits` |
| [adapters](adapters/README.md) | Prepared model admission, parameter injection and GPT adaptation |
| [backends](backends/README.md) | Paged tensor access and optional kernel/workspace adaptation |
| [weights.py](weights.py) | Canonical compute-weight validation and loading into a fresh runtime `WeightStore` |
| [engine.py](engine.py) | `InferenceEngine`: adapter calls, `WeightStore` readers and `Executor` completion |
| [cache.py](cache.py) | `PagedKVCache`: bounded pages, sequence lengths and transactional append reservations |
| [serving.py](serving.py) | `InferenceServing`: concurrent generation jobs, retained sessions, batching, streaming and safe cancellation/release |
| [__init__.py](__init__.py) | Public exports; importing them does not load Torch or kernels |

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
for pending-token handling, capacity and cancellation. HTTP, prefix sharing and
distributed inference are future work.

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

See the [parent source map](../README.md) and
[development rules](../../docs/development/README.md) before extending this layer.
