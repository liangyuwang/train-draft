# Distributed values and gradients at component boundaries

**Design note for the [training sharding proposal](training_sharding.md).**
This note explores ideas from `spmd_types`. It introduces no dependency,
public API or additional release milestone.

A valid execution graph can still compute the wrong gradient. For example,
two ranks can agree on a sum, execute it in the right order and keep every
buffer alive, yet count the same tokens twice. A reviewer needs to answer
three separate questions.

| Question | Evidence | Limit |
| --- | --- | --- |
| Can the declared operations run together? | The existing [joint validator](../tierweave/compiler/validation.py) and [training preview](../tierweave/training/inspection/preview.py) check manifests, dependencies and declared resource bounds. | A valid schedule says nothing about which tokens contributed to a tensor. |
| Do the declared values and gradients compose? | Existing parameter checks cover some TP/SP cases. The proposed checks trace each independent contribution through the required reductions on each axis. | An internally consistent declaration can misdescribe a kernel. |
| Does the implementation compute the intended result? | Compare outputs, gradients and an accepted update with an independent reference for the same logical inputs and loss normalization. | Numerical evidence covers the tested cases. Physical completion and overlap require the target backend. |

## Keep storage, computation and execution separate

[TorchTitan's account of `spmd_types`](https://docs.pytorch.org/devlogs/distributed/2026-08-26-spmd-types-in-torchtitan/)
describes FSDP2 retaining DTensor for persistent shards and checkpointing
while model code specifies collectives explicitly. Its optional checker
can exercise supported operations with simulated groups on one device.
The proposed TierWeave checks would use the following existing boundaries.

| Owner | Facts to reuse | Proposed check |
| --- | --- | --- |
| [`ParameterShard`](../tierweave/core/parameter_sharding.py) and [field regions](training_sharding.md#coordinates-and-value-semantics) | Logical key, global shape, ordered ranges and local storage | Materialization reconstructs precisely the model-local coordinates. A pending sum cannot be exported as a committed replica. |
| [`ComponentContract` and `ComponentCommunication`](../tierweave/modeling/gpt/components/contracts.py) | Supported modes, precision, logical groups, phase protocols and payloads | Associate each distributed input, output and parameter use with its per-axis meaning. Match the forward transition to its backward obligation. |
| [Training adapters](../tierweave/training/adapters/README.md) and [compiler](../tierweave/training/compilation/README.md) | Bound groups, invocation sites, gradient accumulation, task dependencies and completion | Identify which component, adapter or store discharges each obligation. Reject a missing or duplicate reduction before selecting the plan. |

Keep the [optional PyTorch TP backend](../tierweave/modeling/gpt/components/parallel_linear.py)
and native implementations behind the same external contract. Check the
boundaries where an axis, participant set or contribution changes. Leave
internal arithmetic with its [operation owner](development/design.md#keep-operation-semantics-local).
This avoids maintaining a second sharding rule for every PyTorch operation.
An optional development checker could inspect supported internals. Disabling
it must leave the explicit communication plan unchanged and preserve runtime
guards for dynamic shapes, versions, resources and completion.

## Pair forward values with backward contributions

Read each row on **one named group axis**. The symbols below borrow
`spmd_types` notation to illustrate the proposed checks.

| Forward meaning | Backward meaning | Consequence |
| --- | --- | --- |
| `R`, equal values used in independent work | `P`, pending contributions | Combine the distinct contributions once. |
| `P`, pending sum | `R`, replicated gradient of the result | Each summand receives the gradient of the sum. |
| `I`, identical values and repeated computation with identical upstream gradients | `I`, duplicate gradients | Count one logical contribution across the repeated copies. |
| `V`, rank-local values that may differ | `V`, rank-local gradients | Preserve local routing obligations. Identical shapes do not establish equal values. |
| `S(i)`, disjoint global ranges on dimension `i` | `S(i)`, corresponding gradient ranges | Match coordinates before treating two pieces as replicas. |

For example, a data-parallel (DP) all-gather that makes a sharded weight available for
independent local batches maps `S → R`. Its backward must collect pending
contributions and return the owned region, for example via a SUM
reduce-scatter (`P → S`). A tensor-parallel (TP) column shard stays a column
shard throughout. In [hybrid sharding](training_sharding.md#shard-groups-replicas-and-capacity),
the result may still need a sum on the replica axis. Identify the
owner of that sum before clipping or updating. Keep loss scaling explicit.
The checker should report an unresolved transition without silently adding
communication or changing the optimizer's mathematical unit.

## Two cases that distinguish the checks

### TP and SP projection bias

The [Attention implementation](../tierweave/modeling/gpt/components/attention/softmax.py)
adds `projection.bias` after output redistribution. Its storage is replicated
over TP lanes in both cases. Consider two lanes within
one independent context interval.

| Sequence parallelism (SP) | Work on the two lanes | Correct logical gradient |
| --- | --- | --- |
| Enabled | Lane 0 uses tokens 0–1 and lane 1 uses tokens 2–3. | Sum `g0 + g1`. Dropping either lane loses tokens. |
| Disabled, identical upstream gradients | Both lanes use tokens 0–3 and produce `g`. | Include `g` once. An unfiltered sum yields `2g`. |

Today [`validate_parameter_replication`](../tierweave/training/adapters/functional.py)
rejects complementary TP shards in a replica reduction and checks group
coverage for a declared SP sum. A declaration of `gradient_reduction="none"`
does not prove that duplicate contributions have been excluded. In the
non-SP case the [nanoGPT session](../examples/training/session.py) selects
duplicates and [`CanonicalGradientBlock`](../examples/training/distribution.py)
suppresses their contributions before the store sum. A check must recognize
that valid path while still counting independent DP batches and context
intervals. Group overlap alone is insufficient.

### MoE dispatch, local experts and combine

Token counts can vary across expert parallel ranks, including zero.
At a local boundary, a global token shard can become `V` when rows follow
the routing decision. Retain the known replica and reduction facts on
other axes. Recover the original token layout when leaving the region. In
[expert routing](module_parallelism.md#expert-routing), keep the source rank,
token, top-k slot, expert and gate associated through dispatch and combine.
The [training adapter](../tierweave/training/adapters/parallel.py) exposes the
outer protocol to the graph. The component owns the dynamic permutation.
Keep per-token bookkeeping inside that component. Sum router gradients from
independent token sets and combine expert gradients only across replicas of
the same expert.

For one token, let the router select experts `[1, 0]` with weights
`[0.75, 0.25]`. Results return in expert order `[0, 1]` with values `[2, 10]`.
The [native MoE implementation](../tierweave/modeling/gpt/components/ffn/moe.py)
reorders the gates too, giving `0.25 × 2 + 0.75 × 10 = 8`. Omitting that
permutation would give `4` with valid shapes, splits and communication order.
Even a correct layout declaration cannot prove the dynamic permutation.
Use asymmetric routes and compare the output, input, router and expert
gradients against a dense reference. An existing [negative test](../tests/test_moe_benchmark.py)
keeps the output correct and corrupts the router gradient. The benchmark
flags the gradient mismatch and withholds the speedup.

## Feedback for contributors and agents

An [Agent Native](development/design.md#agent-native) diagnostic should identify
the first inconsistent boundary and the declaration or adapter to inspect.
Illustrative feedback for a hypothetical missing SP sum follows.

```text
blocks.12.attention.projection.bias  | backward | tp/0 | ranks 0,1
Observed declaration    replicated bias, disjoint token intervals
Expected                one SUM covering both intervals before the update
Declared                no component reduction and no store reduction
Inspect                 Attention parameter declaration and replica group binding
```

Expose the same facts in preview metadata. Distinguish a contradiction
from missing information. When a custom or fused implementation omits
semantics, mark the claim unverified and identify which evidence is missing.
A plan that requires that guarantee cannot assume it. Use the existing
component index, invocation ID and parameter key to locate the source.

| Available environment | Useful evidence |
| --- | --- |
| Metadata only | Check declared producer/consumer layouts, region coverage, group membership, paired protocols and reduction ownership. Preview executes no tensor operations. |
| One device with simulated groups | An optional development check could exercise supported layout rules inside a component. This cannot establish real cross-rank values or progress. |
| CPU/Gloo | Compare [TP/SP](../tests/test_tensor_parallel_attention.py), [DTensor TP](../tests/test_torch_tensor_parallel_attention.py) and [expert routing](../tests/test_parallel_experts.py) with independent references on supported paths. Include empty expert ranks and duplicate gradients. |
| Target cluster | Verify actual kernels, collectives, asynchronous completion and memory reuse. Measure completed steps only after numerical checks. |

TorchTitan's [debug-model results](https://docs.pytorch.org/devlogs/distributed/2026-08-26-spmd-types-in-torchtitan/)
on eight H100s and its [earlier DTensor comparison](https://docs.pytorch.org/devlogs/distributed/2026-08-17-config-based-sharding-full-dtensor/)
concern different workloads and baselines. [Runway's analysis](https://runway.com/news/engineering/dtensor-distributed-training)
illustrates both the value of gradient checks and the costs of implicit
redistribution. None establishes a TierWeave speedup. TorchTitan's
[contributor guidance](https://github.com/pytorch/torchtitan/blob/main/.claude/CLAUDE.md#L157-L162)
and [agent research goals](https://docs.pytorch.org/devlogs/distributed/2026-09-02-olmo3-reproduction/)
motivate actionable feedback. Whether it improves agent success remains
an open question.
