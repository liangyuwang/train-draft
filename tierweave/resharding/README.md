# Resharding

Use `plan_reshard(source_layout, target_layout)` to map logical tensor regions to
local rectangular copies. Both layouts use the same tensor IDs, global element
coordinates and dtype for the requested tensors. The result can feed a checkpoint
reader, a device copy or communication between two participant groups.

| File | Responsibility |
| --- | --- |
| [layout.py](layout.py) | Immutable layouts, logical pieces, participant-local slots and conversion from an existing `ParameterShard` |
| [geometry.py](geometry.py) | Rectangular intersections over metadata |
| [planner.py](planner.py) | Source validation, destination coverage and deterministic copy plans |

A `Piece(global_offset, local_offset, extent)` maps an axis-aligned rectangle
into the shard's local tensor. Pieces cover that local tensor exactly. Their
local order can differ from global order. `Shard.from_parameter_shard` expands
existing single-axis ranges including the three concatenated QKV intervals.
`Shard.full((), slots)` represents a scalar.

A source shard groups equivalent slots. Its provider guarantees that all of
them hold the same logical version and contents. Each planned copy preserves
those choices for the transport to select from. Source shards have disjoint
global regions. Each target slot receives its complete local tensor, including
when two destinations request overlapping global regions. A caller can request
one rank, one tensor, or a subset of either. Participant numbers and storage keys
are scoped to their respective side.

For example, consider a logical `W[12, 4]`. A source shard concatenates rows
`[0, 2)`, `[4, 6)`, and `[8, 10)` and a target shard holds columns `[2, 4)`
of every row. The middle intersection gives source offset `(2, 2)`, target
offset `(4, 0)`, and extent `(2, 2)`. Other source shards supply the missing
rows. Offsets and extents use elements in the respective local tensors.

`merge_layouts` combines participant-local layouts after callers assign
distinct storage slots. Pass `merge_replicas=True` to group source shards
that map the same local positions to the same global elements.

Planning uses metadata only. Callers bind physical tensors or saved references,
check source version and replica guarantees, schedule transfers, and publish
completed target state. Dtype conversions, reductions, quantization and physical
packing require explicit handling by those callers.
