# Fused distributed operation contracts

TierWeave can describe a whole operation that computes and communicates inside
one task. It does not inspect kernel code, split that kernel into primitives,
infer topology, or supply a TP/CP/SP/MoE implementation. A kernel adapter declares
its external contract and the backend explicitly registers support for it.
The new tests and metadata example have not been executed in this development
environment; validation here is source inspection and AST/compile only.

## Declaration and ordering

`FusedOpContract` identifies a versioned `protocol`, a replica `group`, and a
common `signature`. The signature must cover the algorithm's relevant global
tensor layouts, dtypes, roles and numerical operation; it is an opaque exact-match
string, not a parser or proof of kernel equivalence. Group membership supplies
the participating ranks. Every participant declares the same contract and global
communication ordinal. A `CommunicationCall` with `operation="fused"`,
`shape=()`, `dtype="fused"` and that contract is its preflight declaration.

A `Task` carrying the contract can execute on COMPUTE, OPTIMIZER or COMM. Its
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

The policy materializes a deterministic lane FIFO and conservative whole-task
admission waves. Each wave fits the declared resource capacities and
`max_in_flight`; the next wave waits for the prior wave's completion. These
dependencies cover ordinary tasks as well as fused tasks, preventing local
timing from independently assigning the same finite budget on different ranks.
The fixed order includes CPU tasks to account conservatively for worker limits.
Resource release occurs at actual task completion. Backend-specific hardware
progress must still be guaranteed by the registered adapter.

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
starts makes the backend unavailable for another graph. Close it to drain retained
work, then create a new backend. An execution lease does not coordinate separate
backend instances that share native communication contexts or physical devices;
the application must isolate or coordinate those contexts. Direct native stream
access and low-level submissions outside the certified run are integration code,
not additional work covered by the graph certificate.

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

The example is an integration sketch, not a kernel implementation. See
[`examples/inspect_fused.py`](../examples/inspect_fused.py) for a complete
metadata-only example with two fused tasks on different lanes. It deliberately
raises if any task action is executed. Plan previews include contracts, launch
dependencies and resource policy in their stable identifier, while leaving
kernel correctness and backend support unverified.

The existing `FunctionalBlock` and integrated `TrainingEngine` still use their
explicit PP/offload lowering. A TP/CP/SP/MoE adapter must construct and certify
the enclosing graph with its fused declarations; calling a hidden collective
inside `FunctionalBlock.forward` remains unsupported. This interface does not
automatically add tensor-parallel model implementations to the training engine.

## External validation

Before enabling a native implementation, run the contract and graph regression
tests in an existing compatible Python environment, then test the actual kernel
on its target CUDA/communication backend. Verify multiple steps, rank-skewed
input readiness, shared resource limits, buffer reuse and remote visibility.
Compare the same numerical operation with its unfused reference. Device traces
must confirm both protocol ordering and any claimed overlap; structural previews
and logical resource budgets alone do not establish throughput or deadlock
freedom of undeclared kernel behavior.
