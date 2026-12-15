# Learned embeddings

This directory implements the `embedding` slot in the
[component registry](../README.md).

| File | Entry and responsibility |
| --- | --- |
| [learned.py](learned.py) | `learned_embedding`: token lookup plus learned absolute-position lookup and dropout |
| [__init__.py](__init__.py) | Factory export |

## Tensor and parameter formats

`GPTComponents(embedding="learned")` selects operation `learned_embedding.v1`.
For `forward(tokens, *, position_ids=None)`, let `B` be batch size, `T` sequence
length, `H` hidden size, `V` vocabulary size and `M` the configured `max_seq_len`.

| Tensor or local state key | Shape | Meaning |
| --- | --- | --- |
| `tokens` | `[B, T]` | Int32 or int64 token IDs in `[0, V)`. Requires `B >= 1` and `1 <= T <= M`. |
| `position_ids` | `[T]` or `[B, T]` | Shared or per-row absolute positions in `[0, M)`, int32 or int64 on the token device. |
| `token.weight` | `[V, H]` | Complete token table. |
| `position.weight` | `[M, H]` | Complete learned position table in the same floating dtype. |
| Output | `[B, T, H]` | Sum of the two lookups followed by dropout. Training differentiates both tables. Integer IDs have no gradients. |

Without explicit IDs, each call starts at the nonnegative factory
`position_offset` (default zero) and requires `position_offset + T <= M`.
Explicit IDs override the offset. GPT passes `positions` as `position_ids`
for cached calls. Sequence-sharded callers supply global positions and own
table-replica gradient reductions. The module performs no communication.

## Compare learned embeddings

The [declaration](learned.py) on `learned` defines `embedding_training`
for workload `embedding.learned`. The measured `functional` reference
indexes both tables. The independent CPU formula uses two embedding calls.
Both default to position zero, disable dropout and use the same token IDs.
Training checks the two table gradients, including repeated token IDs.

Defaults are `[B, T, H] = [2, 8, 64]`, `vocab_size=128`, `index_dtype="int64"`
and FP32 weights. Use `int32` for smaller integer indices. The forward-only
`prefill` and `decode` modes use no cache. Decode requires a single token.

In Python, `case` and `reference_outputs` accept `max_seq_len` for the full
position table and either a nonnegative `position_offset` or integer
`position_ids` of shape `[T]` or `[B, T]`. A case copies explicit IDs on
first preparation and reuses the same values across implementations and
repeated runs. Create a fresh case to change positions. Pass the actual `hidden_size`,
`vocab_size` and `max_seq_len` with caller-supplied tables. The reference
infers the index dtype from the token tensor. For sequence shards, supply
global positions and compare table gradients after reducing replicas.

Read the factory registration for modes and integer-input/floating-output
precision combinations. The implementation uses learned absolute positions;
other positional computations require their own declared family. See
[GPT composition](../../../../../docs/gpt.md) and
[precision contracts](../../../../../docs/precision.md) for integration.
