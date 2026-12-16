# Configurable ZeRO-1 sharding scope

This page describes the implemented whole-parameter policy. The
[training sharding proposal](training_sharding.md) covers finer update
partitions, sharded model weights and the optimizer refactor.

`plan_bucket_layout(..., optimizer_shard_groups=...)` chooses how far optimizer
state is sharded within each parameter replica group. The default assigns one
owner to each complete parameter bucket across that full group. An explicit
partition assigns one owner per subgroup: parameters are distributed among
owners inside a subgroup, and complete FP32 master/optimizer-state copies are
replicated across subgroups.

The internal [Stage 3a transfer](training_sharding.md#whole-owner-transfer)
uses the full replica group with one equal-size bucket per rank. It changes
the communication schedule while retaining the same storage ownership.
The [Stage 3b path](training_sharding.md#sliced-adamw) also splits the
master and both AdamW moments inside a parameter when a cut crosses it.

The parameter replica group continues to identify every copy of the same logical
parameter. It determines which gradient contributions form the update. Optimizer
scope changes storage ownership and communication routing; it does not create
independent training replicas or change the effective global batch.

## Metadata example

This four-rank example shards two complete matrices within `(0, 1)` and within
`(2, 3)`. It needs only Python and TierWeave metadata imports. It allocates no
tensors and creates no native process groups.

```python
import sys

from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.planning import plan_bucket_layout

replicas = GroupSpec("replicas", "replica", (0, 1, 2, 3))
subgroups = (
    GroupSpec("shard/a", "optimizer_shard", (0, 1)),
    GroupSpec("shard/b", "optimizer_shard", (2, 3)),
)
parameters = tuple(
    ParameterLayoutSpec(f"weight{index}", (2, 2), 0, replicas.name,
                        ready_order=index)
    for index in range(2)
)
plan = plan_bucket_layout(
    parameters,
    (replicas,),
    rank_stages={rank: 0 for rank in replicas.ranks},
    bucket_target_bytes=16,
    optimizer_shard_groups={replicas.name: subgroups},
)

# Native process-group setup must receive the derived groups explicitly.
groups = {group.name: group for group in (*plan.groups, *plan.optimizer_groups)}
parallel = ParallelTopology(GroupRegistry(4, tuple(groups.values())))

assert [bucket.owner_ranks for bucket in plan.buckets] == [(0, 2), (1, 3)]
assert dict(plan.state_bytes_by_rank) == {0: 32, 1: 32, 2: 32, 3: 32}
assert plan.buckets[0].owner_rank == 0
assert plan.buckets[0].owner_for(3) == 2
assert plan.placements[0].owner_group.ranks == (0, 2)
assert "torch" not in sys.modules
```

The 32 state bytes per owner are one four-element FP32 master and one
four-element FP32 momentum tensor. Each logical matrix has two state copies.
The planner retains one parameter key and one complete matrix region for each.

`optimizer_shard_groups` maps replica-group names to nonempty sequences of
`GroupSpec`. Each sequence must partition the complete replica group without
overlap, and ranks inside each group must be sorted. A group may span physical
hosts. Omitted replica groups retain the default full-group scope. Singleton
subgroups put a complete state copy on every replica rank.

Group names identify communicators, so the registry must contain both the
original replica groups and `plan.optimizer_groups`. The latter includes the
subgroups and the derived groups connecting the owners of each bucket. Include
any module and pipeline groups as usual. Identical names must have identical
declarations. `ParallelTopology` supplies the explicit registry; changing a
legacy `ParallelMesh` degree does not declare these extra groups.

## Ownership and update semantics

`OptimizerOwnership(group, owner_rank)` binds a subgroup to its complete-state
owner. `BucketLayout.optimizer_owners` and `ParameterPlacement.optimizer_owners`
contain those bindings. Their empty default retains the original single-owner
behavior.

| Field or method | Meaning |
| --- | --- |
| `owner_rank` | Canonical owner used to count each logical parameter once in global norm statistics |
| `owner_ranks` | All ranks holding complete master/state copies |
| `owner_for(rank)` | Owner responsible for the subgroup containing this rank |
| `optimizer_group_for(rank)` | That subgroup, or `None` for the default scope |
| `owner_group` | Group connecting this bucket's state owners, or `None` for the default scope |

An explicit `ParameterLayoutSpec.owner_rank` constrains the canonical owner in
its subgroup. Other subgroups choose their own owners. `ParameterStore.from_plan`
resolves `ParameterSpec.owner_rank` to the local subgroup's owner; the global
layout retains every owner and the canonical norm owner. Incremental
`ParameterStore.register` does not express replicated optimizer ownership; use
the planned construction path.

Each update performs subgroup gradient SUM reduction, SUM all-reduce among the
bucket's owners, one update per state copy, then publication within each
subgroup. Every owner therefore consumes the full parameter-replica gradient.
Cross-subgroup synchronization still occurs each step. Global norm counts each
logical parameter only at its canonical owner; acceptance and clipping decisions
remain global. The caller must normalize losses for the full set of gradient
contributions, including microbatch accumulation and any module-internal
reductions. Do not change normalization to the optimizer subgroup size.

DP scope continues to move complete registered local parameters. This setting
alone does not reconstruct TP matrices or introduce reduce-scatter/all-gather.
Combine it with an explicit [complete-unit optimizer plan](optimizers.md#tp-task-execution)
for TP: local masters keep their DP owners, while each full optimizer-state copy
resides on its planned compute host. A complete task's state must fit on that host.
With an explicit independent-unit layout, complete local matrix batches remain
on each subgroup's actual owner and need no optimizer TP exchange. Replicated-state
checks compare matching canonical head regions across HSDP copies; different TP
head regions are independent state. See [per-head Muon](optimizers.md#independent-matrix-units-and-per-head-muon).
Buckets can exceed the soft byte target to preserve their registered unit.

## Memory, CPU sharing and setup

With `N` optimizer subgroups, each parameter has `N` complete master/state
copies. `state_bytes_by_rank`, CPU-domain capacity checks, device storage reports
and supplied optimizer-time estimates count every copy. Smaller subgroups can
reduce the range of subgroup communication at the cost of additional state and
repeated optimizer computation. The planner does not promise a speedup or
measure collective performance.

`ResourceTopology.accumulation_groups` remains a separate declaration of CPU
sharing. A CPU gradient/backing arena is shared within the intersection of its
accumulation group, parameter replica group and optimizer subgroup. This
refinement prevents different optimizer subgroups from sharing the same partial
gradient buffer. It can increase CPU backing/gradient memory as well as state
memory, without changing the physical memory domains. Scope may cross CPU
domains; each subgroup then has multiple shared partial sums and representatives.

`plan.cpu_communication_plan()` projects one CPU route per bucket/subgroup;
`bucket.cpu_route_for(rank)` selects that rank's route. `plan.cpu_groups`
includes the corresponding local, representative, subgroup and owner groups.
Native CPU setup uses Gloo, while device communication uses the explicitly
configured device groups. Runtime group creation and plan agreement happen
during setup.

Replicated optimizer state requires `communicator=` when calling
`ParameterStore.from_plan` on every world rank, including ranks without local
parameters. Setup checks full-replica initial values and optimizer recipes,
then verifies the actual initialized master/state copies with fingerprints.
This also detects inconsistent custom optimizer initializers. The controls do
not install a backend, create model components, or select an optimizer algorithm.

## Checkpoints and compatibility

Omitting optimizer scope preserves the original layout schema and single-owner
checkpoint format v1. Explicit scope is included in layout schema 7 and its
signature. Locally stored explicitly scoped parameters use checkpoint format v2,
which records subgroup membership, state owners and canonical owners.

Direct `ParameterStore.load_state_dict` requires the same ownership topology.
The [checkpoint manager's explicit reshard mode](checkpointing.md#resharded-restore)
can translate declared global parameter/unit state into new DP/ZeRO/HSDP owners,
copies and packs. Compatible tensor partitions can change under the restore
rules for direct AdamW and explicitly declared optimizer units.
Replicated layouts restore collectively across all world
ranks. Before writing tensors, restore validates versions, backing fingerprints
across parameter replicas, and master/state/optimizer-step fingerprints across
the state owners. Shared CPU backing still has one designated writer per arena,
followed by a visibility fence before training resumes.

The executable example above verifies metadata construction only. It does not
establish CUDA/NCCL correctness, throughput or numerical equivalence of custom
optimizer implementations on different devices. See [validation](validation.md)
for recorded execution evidence.
