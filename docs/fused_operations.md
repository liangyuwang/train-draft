# Fused distributed operation contracts

TierWeave can describe a whole operation that computes and communicates inside
one task. It does not inspect kernel code, split that kernel into primitives,
infer topology, or supply a TP/CP/SP/MoE implementation. A kernel adapter declares
its external contract and the backend explicitly registers support for it.
Structural tests and metadata previews validate these declarations. Numerical
correctness and physical progress require the native target backend.

## Declaration and ordering

`FusedOpContract` identifies a versioned `protocol`, a participant `group`, and a
common `signature`. The signature must cover the algorithm's relevant global
tensor layouts, dtypes, roles and numerical operation; it is an opaque exact-match
string, not a parser or proof of kernel equivalence. Group membership supplies
the participating ranks. Every participant declares the same contract and global
communication ordinal. A `CommunicationCall` with `operation="fused"`,
`shape=()`, `dtype="fused"` and that contract is its preflight declaration.

A `Task` carrying the contract can execute on COMPUTE, AUX_COMPUTE or COMM.
AUX_COMPUTE is a separate accelerator compute lane with its own stream; training
uses it for optimizer work and gradient statistics. Its
stream placement is separate from its global communication ordinal. Existing
tasks without a fused contract retain the original COMM-lane requirement.

There are two ordering modes:

- `completion` is the default. The operation remains a whole-task communication
  barrier relative to neighboring communication cohorts.
- `launch` permits adjacent fused tasks with the same `launch_domain` to overlap.
  Their host protocol submissions remain globally ordered, without inserting
  completion dependencies between those tasks. Each task in a cohort waits for
  all tasks in the preceding cohort; a following legacy collective waits for
  the entire fused cohort. Independent streams still require backend support.

A launch domain is a trusted backend compatibility declaration. It is not a
communicator name and does not prove that two kernels can safely share a
communicator. The registered adapter must guarantee that returning from its
launch action safely publishes the complete external protocol, including any
communication subsequently initiated from the GPU. It may achieve this through
isolated communication contexts or another documented backend protocol. Merely
enqueueing the first kernel does not establish this property. No NCCL setting or
multi-stream mode is enabled automatically.

## Completion and progress

The first contract supports only `completion="task"` and
`progress="self_contained"`. Once its participants and declared inputs are
ready, the operation must complete without waiting for an undeclared external
task. The runtime does not support partial output events, preemption or
rescheduling communication inside a running kernel.

The registered finalizer joins all internal asynchronous work before the task's
completion is recorded. This includes additional streams, communication work,
the declared remote memory visibility, and the end of buffer use. A local CUDA
event by itself does not establish those properties for an arbitrary kernel.
The adapter may use backend-specific quiet/wait operations in its finalizer;
every such operation must be ordered on, or joined to, the current task stream.
Input, output, workspace and communication-context references must be passed
through task values or `context.retain` until full completion. Aliased mutable
storage needs explicit dependency edges or an exclusive resource reservation.

If a finalizer cannot establish completion, it must raise. The backend still
waits on work registered before the failure and preserves the first task error.
The [runtime](../tierweave/runtime/README.md#ownership-and-lifetime) retains
the affected buffers and leases even after a successful local event wait.

The backend registration is trusted executable code, not evidence that the
protocol has been verified. Capability queries and structural certification do
not run or benchmark a kernel. CPU worker submission is not a valid protocol
issue event: the threaded backend rejects fused tasks, and Torch CPU rejects
launch ordering.

The adapter also binds `contract.group` to the actual communication context and
rank membership used by its kernel. The structural certificate checks the
declared mesh; it cannot inspect native process-group or symmetric-memory
handles captured by application code.

## Resource admission and full-graph certification

Every fused graph requires a `SchedulingPolicy`. Its capacities are logical
integer budgets: names such as `nic/0`, `nvlink/domain0` or `workspace/shared`
are supplied by the application. They do not measure bandwidth or reserve GPU
SMs physically. Profiling and topology knowledge determine useful assignments.

The policy materializes a deterministic FIFO for each CUDA lane and CPU_COMM,
plus conservative whole-task admission waves. Each wave fits the declared
resource capacities and `max_in_flight`; the next wave waits for the prior
wave's completion. These
dependencies cover ordinary tasks as well as fused tasks, preventing local
timing from independently assigning the same finite budget on different ranks.
Ordinary CPU tasks participate in the same admission waves but have no implicit
lane FIFO: independent tasks can use the backend's bounded worker pool. Tasks
that share mutable data or reuse transfer slots must declare their completion
dependencies explicitly. Worker queueing can add latency to structural preview
estimates. Resource release occurs at actual task completion. Backend-specific
hardware progress must still be guaranteed by the registered adapter.

`describe_rank_graph` includes the materialized dependencies, distinct launch
dependencies, contracts and policy. The joint validator preserves rank-local
launch/readiness nodes and merges only communication completions. Thus protocol
submission order does not silently become a full completion barrier. This is a
conservative model: it rejects graphs requiring a later ordered operation to
make an earlier operation's declared inputs ready.

If all rank graphs are available, use:

```python
from tierweave.compiler import certify_distributed_graphs

certified = certify_distributed_graphs(mesh, graphs_by_rank, manifests_by_rank)
```

In a distributed application, explicitly gather the descriptions and manifests
over the application's control group, then call
`certify_rank_graph(mesh, rank, local_graph, descriptions, manifests)` on each
rank. Each rank must supply its actual lowered graph, including local cleanup
and resource dependencies. Gather and check setup failures collectively before
launching numerical work. These compiler helpers perform no network operations.

The returned snapshots carry a structural certificate. Executor refuses fused
graphs without a matching certificate, changed graph metadata, unknown backend
protocols, or execution limits different from the certified policy. Structural
certificates exclude action identity; the action and finalizer must honor the
declared, registered protocol. Changing kernels under the same protocol is the
adapter author's responsibility.

Certification covers one graph on one backend instance. Built-in backends admit
one active `Executor.run` at a time, including calls from different Executor
instances. Preflight rejection releases that ownership; a failure after execution
starts makes the backend unavailable for another graph. Close it and confirm
the drain before creating a new backend. `TorchBackend` also guards process-local CUDA
device ownership across separate backend instances, including direct submissions.
Direct asynchronous submissions retain that claim until a drained graph boundary
or backend close. This guard cannot observe external native stream access or raw
NCCL calls; the application must keep those calls outside active certified runs.
Low-level submissions are integration code, not additional work covered by the
graph certificate. See [communication concurrency](communication_concurrency.md)
for ordinary queue admission, initialization evidence and serial fallback.

A custom backend enabling fused tasks must provide `validate_graph(graph)`,
`acquire_execution()` and `release_execution(*, failed=False)`. Acquisition must
reject overlapping runs on that backend; release after a failed execution must
prevent a later graph from mixing with work still in flight. These obligations
are separate from the registered kernel's protocol and completion guarantees.

## Registering an implementation

An application supplies its native kernel launch and completion adapter:

```python
from tierweave.runtime import Executor, FusedImplementation, TorchBackend

# native_launch is the action on each fused Task. It must obey its contract.
# finish_native_operation(context) joins all internal work on the task stream.
implementation = FusedImplementation(
    protocol="application.matmul_reduce.v1",
    finalize=finish_native_operation,
    launch_domain="application.isolated_contexts.v1",
)
with TorchBackend("cuda", fused_implementations=(implementation,)) as backend:
    policy = certified[rank].scheduling
    executor = Executor(backend, capacities=policy.capacities,
                        max_in_flight=policy.max_in_flight)
    result = executor.run(certified[rank], outputs=("result",))
```

The example is an integration sketch, not a kernel implementation.
Plan previews include contracts, launch dependencies and resource policy in
their stable identifier, while leaving
kernel correctness and backend support unverified.

## Block communication in training plans

`Invocation.communication` accepts a `BlockCommunication` containing optional
`forward` and `backward` `FusedOpContract` values and per-phase resource maps.
These declarations join the existing PP transfers and bucket updates in the
same global communication order. They preserve whole-block execution: backward
under `recompute` declares the entire replay-plus-backward protocol, without
requiring the framework to split a fused kernel.

```python
from tierweave.core import FusedOpContract, SchedulingPolicy
from tierweave.training import BlockCommunication, Invocation, TrainingEngine

communication = BlockCommunication(
    forward=FusedOpContract("app.block.forward.v1", "module/group0", "layout=v1;dtype=bfloat16"),
    backward=FusedOpContract("app.block.backward.v1", "module/group0", "layout=v1;dtype=bfloat16"),
    forward_resources={"nic/0": 1},
    backward_resources={"nic/0": 1},
)
calls = (Invocation("distributed_block", adapter, communication=communication),)
# Every rank receives the same complete registry, including pure local blocks.
# Build each tuple from that rank's intended ordered Invocation metadata.
block_plans = {rank: tuple(call.plan for call in rank_calls)
               for rank, rank_calls in calls_by_rank.items()}
engine = TrainingEngine(
    store, calls, executor, communicator=communicator, pipeline=pipeline,
    block_plans=block_plans,
    scheduling=SchedulingPolicy({"nic/0": 1}, max_in_flight=64),
)
```

This is an adapter integration sketch, not an implementation of a distributed
module. Declared phase methods accept the task context as a keyword argument:
`forward(input, weights, version, *, context)` and
`backward(record, output_gradient, weights, gradients, *, context)`. The adapter
uses that context to retain temporary storage and register asynchronous work;
the registered backend finalizer completes the declared native protocol. An
ordinary `FunctionalBlock` does not acquire a communication implementation by
attaching metadata to it. Use an adapter with these explicit phase methods.

The registry is a mapping from every world rank to its full ordered tuple of
`BlockPlan` values. The engine verifies its local invocation metadata against
that registry. The planner matches group participants, invocation identities,
phase contracts and call order. Backward signatures include the activation
policy, so a participant cannot silently omit another participant's replay.
Pure local blocks may use different policies on different ranks. A recompute
block with forward communication must declare its replay in the whole backward
contract over the same participant group. Each atomic phase has one participant
group; an adapter spanning several native contexts must expose one
self-contained protocol over a group containing all of its participants.

Group names resolve through `ParallelTopology.registry` (or compatibility
`ParallelMesh.extra_groups`) and the process-group registry. Their names and kinds are application-defined; they do not add
TP, CP, SP, expert routing or another module-parallel algorithm. The global
parameter registry comes from the bucket layout or an explicit `PipelineConfig`,
including when PP degree is one. The scheduling policy is explicit and must
match the executor's capacities and in-flight limit. Joint validation includes
the actual lowered weight, activation, retirement and resource dependencies.

The first distributed `train_step` uses its existing world-sized Gloo setup
exchange to report local compilation failures, validate registered backend
protocols and execution ownership, and check executor policy compatibility
before numerical tasks launch. All ranks must enter that exchange with a valid
control group. Failures during engine construction or earlier application setup
still require caller-coordinated error handling.

Hidden collectives remain unsupported. A declaration is an adapter obligation,
not inspection of Python/native code or proof of a kernel's physical progress.
Custom kernels must honor the registered protocol and whole-task completion
semantics. Resource budgets do not reserve physical SMs or network bandwidth.

Metadata-only inspection uses the same contracts through
`InvocationDescription.communication` and `TrainingDescription.scheduling`.
Previews report the effective phase contracts, assigned ordinals and resource
policy without launching the adapter or allocating tensors.

## Parameter identity and gradient contributions

A module communication group and a parameter replica group serve different
purposes. `ParameterPlacement.key` identifies one complete registered parameter
and optimizer unit. Every member of its replica group holds the same logical
parameter; equal shapes alone do not establish identity. Distinct experts have
distinct keys. Copies of a replicated parameter and shared aliases use one key,
one owner and one stage. The engine updates that owner and counts its gradient
once in the global norm. It cannot recognize duplicate logical parameters
registered under different keys.

For example, module groups `(0, 1)` and `(2, 3)` can each execute a block with
experts A and B. Expert A's complete parameters use replica group `(0, 2)`;
expert B uses `(1, 3)`. A dense parameter replicated across all four ranks uses
one key and a replica group containing all four. See
[parallel contracts](parallel_contracts.md) for the full mapping.

The framework does not split parameters to assign buckets or owners, so these
mappings preserve full-matrix Muon computation. Adapters supply complete logical
optimizer units and their gradients; opaque tensors cannot prove the absence
of external slicing. Tensor-sharded optimization needs a separate explicit
contract and is not introduced by registering a TP-labelled group.

`GradientSink.accumulate(key, gradient)` submits a local contribution. The engine
later uses SUM over the key's replica group, with explicit application loss
scaling. Contributions must collectively count each intended derivative once.
For a parameter replicated across sequence partitions, disjoint token-gradient
contributions can be submitted directly and summed by that update path. If the
adapter has already all-reduced a contribution over a subset of replicas, only
one canonical rank of that subset may submit that complete result; the others
submit `None` for it. Other explicitly derived scaling schemes are adapter
responsibilities. Submitting the same already-reduced result on every rank
multiplies it again. The runtime does not infer prior reductions, deduplicate
values or choose a normalization factor. `None` contributes zero; it does not
skip the shared parameter's optimizer update or publication.

The contribution must match the local unit's shape and device. Device sinks
accept FP16, BF16 or FP32 contributions; the CPU offload receive path accepts the
compute-weight dtype or FP32. Accumulation storage is a separate choice: CPU
accumulation is FP32, and device storage can be FP32 or BF16. BF16 storage applies
`s_next = BF16(FP32(s) + FP32(contribution))` at each sink addition. This does not
specify a kernel's GEMM accumulation, activation/input-gradient dtype, or the
arithmetic inside a collective. Bucket gradient reduction uses the declared
gradient-storage dtype on the wire. Native module protocols declare their own
wire and numerical contract in `FusedOpContract.signature`; internal FP8/FP4 or
other mixed-precision algorithms remain the adapter's responsibility.

A device sink immediately enqueues its addition on the current task stream.
If a kernel or collective produces the contribution on another stream, insert
the producer dependency into the consuming stream **before** calling
`accumulate`. This can be a stream dependency; it need not block the CPU.
Joining the producer only in `FusedImplementation.finalize`, after the action
returns, is too late to order a read already enqueued by the sink. Do not mutate
or recycle submitted gradient storage: CPU offload may retain that tensor after
the backward task completes until its separate D2H task finishes. Submit an
independently owned tensor if an internal workspace will be reused.

Backward still declares the complete protocol, including replay communication
under `recompute`, all gradient producers and their cleanup. Register internal
Work objects and retain buffers through their last use. The finalizer joins
those streams and remote completion before downstream tasks consume outputs
or release weights. Whole-task completion does not expose partial input-gradient
readiness or allow this operation to wait for a later undeclared task. Such
overlap needs explicit task decomposition or a separate runtime extension.

These interfaces can represent TP/SP adapters while keeping storage placement
independent. They do not make every optimizer shard-local: AdamW's elementwise
update can operate on a correctly registered shard, whereas current Muon uses
normalization and Gram operations over each complete matrix. Applying Muon
separately to row/column TP shards changes its algorithm. Preserving full-matrix
Muon requires gathering the complete optimization unit or implementing a
distributed optimizer protocol; neither follows from selecting CPU/GPU state
placement. Whole matrices in a batch, such as independently owned expert
matrices, remain complete optimization units.

## External validation

The bundled [EP/CP modules](module_parallelism.md) use this interface through a
context-aware functional adapter and completion-only registrations for native
PyTorch operations. Their [recorded validation](validation.md) includes CPU
Gloo training; it does not establish support for an arbitrary external kernel
or its asynchronous stream protocol.

Before enabling a native implementation, run the contract and graph regression
tests in an existing compatible Python environment, then test the actual kernel
on its target CUDA/communication backend. Verify multiple steps, rank-skewed
input readiness, shared resource limits, buffer reuse and remote visibility.
Compare the same numerical operation with its unfused reference. Device traces
must confirm both protocol ordering and any claimed overlap; structural previews
and logical resource budgets alone do not establish throughput or deadlock
freedom of undeclared kernel behavior.
