# Module participation, parameter replicas and pipeline paths

`ParallelTopology` separates four relationships. It contains an immutable
`GroupRegistry` and explicit `PipelinePath` values; physical hosts and shared
memory domains remain in `ResourceTopology`. The framework does not interpret a
group's name or `kind` as an EP, TP, CP, or SP algorithm.

| Relationship | Declaration | Framework responsibility |
| --- | --- | --- |
| Module participation | A block's forward/backward `FusedOpContract.group` references a registered group | Joint order, resource admission and whole-task completion |
| Parameter replicas | `ParameterPlacement.group` identifies copies of one complete parameter | Complete-replica gradient SUM and one logical identity |
| Optimizer sharding scope | Optional `optimizer_owners` partitions that replica group, with one state owner per subgroup; `owner_rank` is the canonical norm owner | Owner synchronization, updates of complete state copies, subgroup publication and norm deduplication |
| Pipeline path | `PipelinePath.ranks` lists ranks in stage order and `group` names their P2P communicator | 1F1B and paired forward/backward P2P |

A registry may contain overlapping groups. Identical rank membership does not
merge group identities or communicator sequences. All ranks declare the same
registry and ordered paths before process-group creation. Runtime creation order
is deterministic, including calls made by nonmembers. Module adapters cannot
create undeclared groups inside a running graph. The existing capability
negotiation and joint queue certification continue to apply.

## A four-rank module mapping

Consider two distributed instances of a block, each containing experts A and B:

| Rank | Complete expert parameters present | Module participation |
| --- | --- | --- |
| 0 | expert A, first copy | ranks 0 and 1 |
| 1 | expert B, first copy | ranks 0 and 1 |
| 2 | expert A, second copy | ranks 2 and 3 |
| 3 | expert B, second copy | ranks 2 and 3 |

The module groups are `(0, 1)` and `(2, 3)`. The parameter replica groups are
`(0, 2)` for expert A and `(1, 3)` for expert B. An optional dense parameter
replicated across all ranks has replica group `(0, 1, 2, 3)`. The adapter supplies
the gradient contribution and loss-scaling contract so that each derivative is
counted once, including when its internal protocol already reduces gradients.

```python
from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology

parallel = ParallelTopology(GroupRegistry(4, (
    GroupSpec("module/moe0", "module", (0, 1)),
    GroupSpec("module/moe1", "module", (2, 3)),
    GroupSpec("replica/expertA", "replica", (0, 2)),
    GroupSpec("replica/expertB", "replica", (1, 3)),
)))
```

No paths means PP degree one. Blocks reference module group names through their
existing `BlockCommunication` declarations. Parameters reference replica group
names through `ParameterPlacement`. The executable adapter still implements
routing, dispatch/combine and local expert computation; this metadata does not
implement them. The [inspection example](../examples/inspect_module_groups.py)
compiles this relationship into an inert preview without importing PyTorch or
allocating process groups.

Different blocks may declare different participation groups. Each atomic phase
still has one outer participant group and a complete protocol. A native adapter
using several internal contexts must satisfy the existing self-contained
completion contract; the framework does not split its internals into new tasks.

## Explicit pipeline paths

A path lists **stage order**, while a process group's rank list uses ascending
global-rank order. For paths `3 -> 0` and `2 -> 1`:

```python
from tierweave.core import PipelinePath

parallel = ParallelTopology(GroupRegistry(4, (
    GroupSpec("pipeline/first", "pipeline", (0, 3)),
    GroupSpec("pipeline/second", "pipeline", (1, 2)),
    GroupSpec("replica/stage0", "replica", (2, 3)),
    GroupSpec("replica/stage1", "replica", (0, 1)),
)), pipeline_paths=(
    PipelinePath((3, 0), "pipeline/first"),
    PipelinePath((2, 1), "pipeline/second"),
))
```

The first implementation requires equal-length, disjoint paths that cover every
rank once. PP boundaries retain the existing one-to-one tensor contract and
shape/dtype validation. They do not implement resharding or prove semantic
layout equivalence from equal tensor shapes. If two modules require different
boundary layouts, an explicit adapter/transition protocol must make them
compatible before the ordinary boundary can be used. Changing module groups
does not automatically change the PP paths.

## Whole parameters and optimizer ownership

The framework moves and updates complete registered parameters. Buckets and
owner assignment do not partition a parameter matrix. A block can contain
several parameters whose optimizer owners differ; this does not split an
individual parameter. Module placement determines where a parameter is used.
By default, optimizer ownership chooses one update owner across the complete
parameter replica group. An explicit optimizer sharding partition chooses one
owner in each subgroup and replicates complete master/state copies across them.

Muon consumes complete matrices at each compute host. For TP parameters, explicit
`OptimizerParameterShard` bindings and a distributed task plan reconstruct the
global unit from the declared regions. Masters stay with their DP shard owners;
full optimizer states reside at the task host. Without those bindings an opaque
tensor cannot prove its global identity, and matrix optimizers are rejected on
declared incomplete shards. A group label alone supplies no optimizer semantics.
See [TP optimizer tasks](optimizers.md#tp-task-execution).

Configure scope with `plan_bucket_layout(optimizer_shard_groups=...)`, then add
`plan.optimizer_groups` to the explicit `GroupRegistry` before native setup.
Subgroup owners synchronize their gradient sums before updating; the parameter
replica group and loss normalization remain unchanged. `owner_rank` counts the
logical parameter once for global norm, while `owner_for(rank)` resolves the
local update/publication owner. CPU shared-memory accumulation is independently
refined at subgroup boundaries. See [optimizer sharding scope](optimizer_sharding.md)
for an executable metadata example, memory accounting and checkpoint semantics.

## External component implementations

The [GPT composition interface](gpt.md) accepts ordinary component, block and
model factories. MoE implementations may own EP routing and dispatch/combine;
Attention implementations may own TP/SP/CP computation and communication.
Existing high-performance libraries can provide these implementations through
thin wrappers, without adding their algorithms or mandatory imports to the
shared runtime.

`gpt_invocations(..., invocation_factory=...)` connects a model's explicit
execution partition to a library-specific training adapter and its
`BlockCommunication`. The factory receives the canonical parameter mapping and
requested activation policy. It must implement the existing replay, gradient
contribution and completion contracts; construction alone does not register
collectives or establish tensor-sharded optimizer semantics. The default
`FunctionalBlock` remains the pure, buffer-free reference adapter.

The bundled Attention/MoE components declare `parallel_group` (`GroupSpec`),
`parallel_process_group` (native handle), and a stable
`parallel_signature`. `make_parallel_invocation_factory()` reads those explicit
declarations and binds a group separately for each execution unit; it does not
infer communication from an architecture name or create native groups. A unit
with mixed groups needs separate execution boundaries or a custom self-contained
outer protocol. The default pure `gpt_invocations` path rejects such declarations
without a suitable adapter. See [module parallelism](module_parallelism.md) for
the declaration and native-completion contract.

## Compatibility and preview

`ParallelMesh` remains the compatibility constructor for the former
`(expert replica, pipeline stage, expert lane)` layout. `mesh.to_topology()`
materializes the same group membership and PP rank paths as a neutral
`ParallelTopology`. The legacy degrees and coordinate helpers remain available
for existing applications; PP and training compilers consume the neutral path
and stage interface.

Explicit-topology previews include `pipeline_paths`, `pipeline_width`, registered
groups and physical topology, without fabricated EP axes. Legacy previews also
retain their original logical-axis fields. Preview identity includes the
supplied representation, so converting a legacy input can change its preview ID
even when its executable rank graphs and manifests are equivalent.

The migration preserves parameter keys, replica membership, optimizer owners,
offload placement, precision, gradient clipping and the communication completion
contract. These declarations themselves do not implement a parallel algorithm
or guarantee physical communication overlap. The separately implemented
[EP/CP and attention TP/SP modules](module_parallelism.md) consume them.
