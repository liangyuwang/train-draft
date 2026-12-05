# Learned embeddings

This directory implements the `embedding` slot in the
[component registry](../README.md).

| File | Entry and responsibility |
| --- | --- |
| [learned.py](learned.py) | `learned_embedding`: token lookup plus learned absolute-position lookup and dropout |
| [__init__.py](__init__.py) | Factory export |

Inputs are integer token IDs shaped `[batch, sequence]`; outputs add the hidden
dimension. Positions begin at the factory's `position_offset`, defaulting to
zero, or come from explicit `position_ids` supplied to forward. Sequence-sharded
callers own the correct global positions and any table-replica gradient reduction.
The module keeps complete tables and performs no communication.
The decode declaration uses explicit per-call `position_ids`; mutating the
factory's offset is not a request-state mechanism. Default GPT forwards its
explicit `positions` argument to this input.

Read the factory registration for modes and integer-input/floating-output
precision combinations. The implementation uses learned absolute positions;
other positional computations require their own declared family. See
[GPT composition](../../../../../docs/gpt.md) and
[precision contracts](../../../../../docs/precision.md) for integration.
