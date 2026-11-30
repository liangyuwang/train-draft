# Bucketized ZeRO-1 and storage layout

The planned path builds metadata before allocating tensors. A block is an
execution unit, a bucket is a gradient/publication unit, and an optimizer shard
is the persistent state owned by one rank for one stage and replica group.
Buckets may span blocks, and an invocation may consume several buckets.

```text
unique parameter metadata + explicit replica groups
                  ↓
compatible whole-parameter buckets → bucket owner assignment
                  ↓                         ↓
replica backing/gradient arenas     owner master/state shard arenas
                  ↓                         ↓
parameter views + bucket views + bounded reusable transfer slots
```

## Planning and initialization

```python
from tierweave.core import ParameterLayoutSpec
from tierweave.planning import plan_bucket_layout
from tierweave.training import ParameterStore

layout = plan_bucket_layout(
    parameter_metadata,       # Sequence[ParameterLayoutSpec], one per unique key
    mesh.groups(),
    rank_stages={rank: mesh.coordinates(rank)[1] for rank in range(mesh.world_size)},
    bucket_target_bytes=8 * 1024 * 1024,
)
store = ParameterStore.from_plan(
    layout, parameter_specs, initial_cpu_tensors, device=device, rank=rank,
)
```

The target measures **FP32 gradient bytes** and is a soft maximum: an indivisible
parameter may exceed it. Parameters are grouped by stage, actual replica group,
compute dtype and residency, ordered by declared `ready_order`, then placed in
buckets. No parameter or Muon matrix is cut into element shards. Conflicting
explicit owners force a bucket boundary. `ready_order` is an ordering hint, not
permission to skip any runtime dependency.

Owners are selected after buckets exist. Fixed owners and narrower replica
groups are handled first. Dense and expert domains remain separate, while
sharing per-physical-rank load counters so dense work can balance ranks already
carrying expert state. This uses group membership, not naming conventions.
The default balances FP32 master plus optimizer-state bytes; measured optimizer
time is an optional objective. Every owner must belong to its bucket's replica
group, whose ranks must all have the parameter's pipeline stage. DP groups are
therefore stage-local; PP groups connect stages and are separate communicators.

State limits are checked during this greedy assignment. A bucket that cannot
fit is rejected with a suggestion to reduce the target or change placement;
automatic repartitioning is not implemented. A rejected greedy assignment does
not prove no feasible assignment exists.

`ParameterLayoutSpec.state_names` describes persistent optimizer fields.
`ParameterStore.from_plan` checks these against the selected optimizer and uses
the plan's owner as authoritative. FP32 master initialization uses original CPU
values, before compute-dtype rounding. Only local tensors are allocated, even
when the supplied plan describes every rank. Existing incremental `register`
calls remain supported as singleton buckets; use `from_plan` for shared arenas.

## Persistent memory and transfer slots

Each compatible replica domain has a flat CPU compute-weight backing arena,
an FP32 device-gradient arena, and, for resident weights, a device compute-weight
arena. Multiple buckets occupy consecutive regions in final bucket order.
Parameters and buckets are views into those arenas; gradient reduction uses the
bucket view directly. Offset units are **elements of the containing buffer's
dtype**, with explicit byte sizes available in plan metadata.

All buckets with the same stage, group and owner form an optimizer shard. Its
owner alone allocates FP32 master and compact state arenas. Each state field
contains only parameters that use it; for example AdamW and Muon may share a
bucket without allocating AdamW moments for Muon parameters. Optimizer kernels
still receive each parameter's original shape and configuration.

Engine initialization reserves typed host and device slots from declared
prefetch/optimizer windows. A streamed weight slot holds an invocation's entire
working set, possibly spanning several buckets; fetching an entire bucket is
not required to execute a block. Publication and optimizer slots are bucket
sized. Slot generations distinguish reuse from numerical parameter versions.
Reuse follows CPU retirement tasks after actual transfer/consumer completion.
Resident weight addresses remain stable through publication and restore.

Reservation is conservative: each slot contains the per-dtype maximum, and
mixed-optimizer packets reserve the union of state fields for the whole bucket.
Publication capacities are reserved even when a local singleton shortcut will
skip their use. The same pure sizing helper serves runtime admission and plan
previews. Persistent tensors, activations, input/target staging, statistics and
kernel temporaries are outside this transfer-slot budget.

With per-block `retain`, streamed keys used by saved graphs have a separate
deduplicated cache slot loaded once per step. Their long-lived readers do not
occupy the transient prefetch window. See [activation policies](activation_policy.md)
for saved-state admission, cache accounting and shared-arena publication fences.

## Step and publication semantics

Every bucket waits for all member parameters' final gradient contributions,
including repeated uses. Its FP32 gradient range is SUM-reduced to the owner.
The owner stages optimizer state, computes complete-parameter directions on the
device, and applies them to its CPU master. CPU mutation and publication wait
for all old-version weight readers and global finite acceptance when enabled.

The owner casts directly into planned compute backing, then publishes one flat
bucket. Resident publication targets the fixed resident arena. Streamed
publication uses a reusable device slot. Nonowners copy the received bucket
back to their CPU backing; the owner already has current backing and skips D2H.
A singleton streamed bucket commits backing directly, with no publication
staging, H2D, broadcast or D2H. A singleton resident bucket keeps the H2D needed
to refresh resident weights. Global finite/norm and PP version fences remain.

This is ZeRO-1 with whole-bucket reduce/broadcast. Gradients and compute weights
remain replicated within each parameter's group; only master/optimizer state is
sharded. Reduce-scatter/all-gather and parameter splitting are not implemented.

The layout removes communication-time parameter concatenation and allocation
of new transfer buffers in the planned path. It does not promise zero total
copies: pageable-to-pinned staging, CPU/device movement, dtype conversion,
autograd gradient accumulation and optimizer numerical temporaries remain.
The reference functional adapter also copies an output/input-gradient only if
it aliases injected weights, so recycling a weight slot cannot corrupt it.

## Extension and recovery boundaries

`ParallelMesh(extra_groups=(GroupSpec(name, kind, ranks), ...))` registers arbitrary
named groups in deterministic order. Existing communication declarations and
fused-operation contracts refer to those names. Module code supplies semantics,
shapes, dependencies and completion; the framework does not infer TP, CP, SP,
MoE routing or activation layout from a group label. Parameter replica groups
and module-internal operation groups can be different. This change implements
no module-internal parallel algorithm or general activation allocator.
Extra group members must be listed in ascending global-rank order, matching the
supported `new_group` creation path and split-vector indexing. PyTorch's
[process-group documentation](https://docs.pytorch.org/docs/stable/distributed.html#torch.distributed.new_group)
describes its default rank sorting; this implementation does not depend on the
newer optional rank-order override.

Distributed preflight certifies layout signatures, replica metadata and actual
rank-graph dependencies. Bucket order is global and deterministic, never chosen
independently from observed rank-local readiness. Checkpoints retain logical
parameter keys rather than physical offsets. Restore copies into existing
arenas and requires compatible owners and bucket versions/optimizer steps;
changing ownership needs an explicit checkpoint reshard adapter.

See `examples/inspect_bucket_layout.py` for metadata construction and the toy/DP/
pipeline-offload examples for store integration. These examples and the added
regression definitions were **not executed** during this source-only change.
