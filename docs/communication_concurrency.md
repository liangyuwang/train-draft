# Independent communication queues

Training plans allow independent device communication to be submitted without
waiting for another communicator's completion. The engine resolves one mode for
all ranks through its Gloo preflight, binds that mode to the backend, and then
jointly certifies the graphs. Unsupported or unproven setups select the existing
serial completion chain. This decision precedes execution and is part of the
cached plan; changing it requires rebuilding the engine/backend.

[Planned collective coalescing](collective_coalescing.md) is a separate, opt-in
policy for batching compatible DP operations within one queue. Independent
queues still use the routing and ordering rules below. Coalescing never combines
different queues to form a larger launch group. Its `safe` and `ready` modes
share readiness checks but differ in whether an individual consumer may wait
for the whole batch.

## Initialization and automatic fallback

Call the following hook before creating the default process group:

```python
from tierweave.runtime import prepare_nccl_environment

torch.cuda.set_device(local_rank)
prepare_nccl_environment()
torch.distributed.init_process_group("nccl")
```

The hook checks the loaded NCCL version. For NCCL 2.26 or newer it sets
`NCCL_LAUNCH_ORDER_IMPLICIT=1` when the variable was not supplied. An explicit
disabled or unrecognized value is respected. Call the hook before **any** library
initializes NCCL; distributed initialization is the latest supported boundary.
Calling it after initialization never changes the environment or treats the
current environment as proof of an already initialized communicator's settings.

`ProcessGroups.create()` records this evidence and verifies that the local
device groups, including WORLD, use NCCL. Externally supplied group handles,
unknown/old NCCL, late preparation, non-NCCL transports, and CPU execution select
serial mode. `backend.communication_capability(groups)` returns the local
`supported`, `reason`, `nccl_version`, and initialization evidence. The engine
exposes the collectively selected mode and reasons in `engine.communication_policy`
(`requested`, `selected`, `reasons`) after `train_step()`. If settings or handles change
after concurrent mode is bound, execution is rejected; individual ranks do not
silently change modes during a run.

Implicit ordering permits safe cross-communicator submission; it does not promise
physical overlap. NCCL documents hardware overlap with CUDA 12.3 or newer; older
CUDA configurations serialize these launches. Resource contention or a blocking
wait configuration can also serialize work. No extra process group is created per
block: queues reuse the bounded mesh group registry, with one lazily allocated
backend CUDA stream per used local group.
Queue streams inherit the existing `Lane.COMM` readiness fence at every drained
graph boundary, including when they are reused for a subsequent graph.

## Ordering and completion

An ordinary device `COMM` task and its `CommunicationCall` both declare
`communication_queue=<group name>`. The first implementation routes a queue to
exactly that named process group. Calls within the same queue retain FIFO
completion order. Calls on different queues retain the certified host launch
order, while explicit data/resource dependencies still wait for completion.
Unannotated communication and fused operations form conservative completion
boundaries around these ordinary queues. Existing explicit fused launch domains
retain their separate adapter contracts.

Joint certification checks the combined PP/DP/EP schedule and admission policy,
not just individual group manifests. PP transfers still use their paired batched
send/receive protocol and existing activation/gradient slot gates. Changing
queue identities, mode, graph dependencies, or scheduling limits invalidates the
certificate. TP/CP/SP adapters remain explicit communication contracts; unknown
adapter-internal streams and communicators are not inferred to be independent.

`Work.wait()` still joins each NCCL work item into the current task stream before
the task completion event. A selected coalescing batch instead joins its
aggregate work after closing the group and shares one completion boundary;
individual operations are not waited on inside the open group.
Inputs, outputs, explicitly retained tensors, and
resource reservations remain alive until completion, not merely submission.
Preflight validation cannot change an active graph's routing. An executor owns
one backend submission lease, and separate framework backends cannot execute
graphs concurrently on the same CUDA device. Failed asynchronous execution holds
device ownership until `close()` drains the recorded work. Direct backend
submissions also claim the device until a subsequent drained graph boundary or
`close()`. Raw external NCCL
calls or untracked adapter work must not interleave with this certified schedule.

## Gradient bucket readiness

Training keeps the globally declared bucket order, which the bucket planner
derives from final gradient contributions. In the ordinary step schedule, each
bucket's subgroup reduction is followed by its replicated-owner all-reduce,
before moving to the next bucket. DDP uses singleton subgroups; HSDP first
reduces inside each shard subgroup and then synchronizes its corresponding
owners. Ranks without a local owner synchronization reserve the same global
ordinal interval. Rank-local timing never chooses collective order.

This avoids making an early bucket's owner synchronization wait for all later
bucket reductions. Serial communication retains its required completion chain;
concurrent queues retain their launch order and actual data dependencies.
Gradient tasks use the existing task priority so capacity planning does not
put ready communication behind later backward producers merely by task name.
The PP joint planner gives a ready owner synchronization precedence over later
bucket reductions while keeping ready PP transfers first. PP's conservative
stage readiness, paired exchanges and slot gates are unchanged.

Every reduction still waits for all final bucket contributions, including
shared parameters and CPU gradient accumulation. Statistics, finite/clipping
acceptance, bounded optimizer windows, publication readers and actual-completion
retirement keep their existing dependencies. Coalescing considers the resulting
schedule and may select fewer batches; it does not delay a ready bucket to fill
a batch. This ordering exposes an overlap opportunity, not a measured GPU
speedup or a guarantee of physical overlap.

## Low-level graph callers

`TrainingEngine.train_step()` performs negotiation and certification, and derives
its default scheduling policy from the executor's actual limits. A caller
using `PipelineGraphBuilder`, `compile_step()`, or `Executor.run()` directly owns
those boundaries. Before exchanging graph descriptions:

1. Gather every rank's `backend.communication_capability(groups)` over a
   world-sized Gloo control group and choose concurrency only if all support it.
2. Call `backend.configure_communication(groups, concurrent=choice)` and set
   `graph.communication_concurrency = choice` on every rank. CPU callers use
   `False`.
3. Bind `graph.scheduling = SchedulingPolicy(executor.capacities,
   executor.max_in_flight)` and jointly certify the rank graphs and manifests.
4. Execute the resulting certified graph. A manifests-only preflight cannot
   certify concurrent queue admission.

The executor rejects uncertified queued concurrency; it does not mutate the
graph to invent a local fallback after certification.

CPU fixture tests cover enqueue-before-completion behavior, queue FIFO, true
cross-queue dependencies, buffer retention, frozen routing, activation ownership,
and early configuration evidence. They establish control-plane behavior, not
multi-GPU NCCL throughput or device-level deadlock freedom. Deployment validation
still needs the real combined PP/DP/EP workload and NCCL/CUDA stack.

NCCL's requirements are documented in its
[communicator concurrency guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html)
and [implicit launch ordering setting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-launch-order-implicit).
