# Shared runtime

This package executes task graphs and owns streams, completion, process groups,
weight storage and transfer leases. Start with [executor.py](executor.py) for
execution or [weights.py](weights.py) for storage. Public entries are exported
by [__init__.py](__init__.py); internal code imports the owning leaf module.
Importing the package does not import PyTorch or initialize distributed state.

The [backend source map](backends/README.md) separates task execution, prepared
device/RNG operations, native compilation and parameter injection.

## Source map

| File | Responsibility |
| --- | --- |
| [executor.py](executor.py) | `Executor`, dependency/resource admission, `ExecutionResult` and `ThreadBackend` |
| [completion.py](completion.py) | Logical result capture and completion over existing native prerequisites |
| [backends/torch.py](backends/torch.py) | `TorchBackend`, CUDA streams/events, CPU workers and completion cleanup |
| [backends/device.py](backends/device.py) | Inert CPU/CUDA capabilities, prepared input staging/transfers/events and lazy metadata fallback |
| [backends/rng.py](backends/rng.py) | Prepared random-stream capture/replay, selected-device normalization and checkpoint format validation |
| [backends/compilation.py](backends/compilation.py) | Native Torch compilation, configuration metadata, artifact export/loading and preparation completion |
| [backends/graphs.py](backends/graphs.py) | Explicit CUDA calculation capture/replay, private buffers and drained cleanup; [contract](../../docs/native_graphs.md) |
| [backends/module.py](backends/module.py) | Prepared parameter/buffer injection and exception-safe module calls |
| [fused.py](fused.py) | `FusedImplementation` finalizers and backend submission ownership |
| [distributed.py](distributed.py) | `ProcessGroups`, prepared bindings, [per-route AG and RS](../../docs/communication_operations.md#equal-size-shard-collectives), task completion and shared-CPU routes |
| [communication_policy.py](communication_policy.py) | NCCL initialization evidence and process-local device ownership |
| [coalescing.py](coalescing.py) | Batch submission validation and aggregate completion using [prepared capabilities](backends/coalescing.py) |
| [weights.py](weights.py) | `WeightStore`, resident/streamed weights, readers and versioned publication |
| [memory.py](memory.py) | `PinnedPool`, typed allocation recipes, bounded slots and `HostBatch` retirement |
| [parameter_layout.py](parameter_layout.py) | Physical parameter views and prepared transfer geometry |
| [host_memory.py](host_memory.py) | Shared-memory backend contracts, POSIX arenas and locked visibility |
| [profiling.py](profiling.py) | Optional host spans, lock/copy timing and CUDA transfer-lane durations |

## Basic execution

`ThreadBackend` runs Python actions using the standard library:

```python
from tierweave.core import Lane, Task, TaskGraph
from tierweave.runtime import Executor, ThreadBackend

graph = TaskGraph()
graph.add(Task("value", Lane.CPU, lambda context: 42))
with ThreadBackend() as backend:
    result = Executor(backend).run(graph, outputs=("value",))
assert result.outputs["value"] == 42
```

Use `TorchBackend("cpu")` for tensor correctness checks or
`TorchBackend("cuda")` for an explicitly selected CUDA device, in an existing
PyTorch environment. The CPU backend does not measure CUDA overlap. See
[validation](../../docs/validation.md) for recorded execution evidence and
[runtime architecture](../../docs/architecture.md) for integration contracts.

## Resource admission

`Executor` keeps free capacities and wait queues local to one run. Ordinary
tasks and CPU collectives have separate queues and in-flight limits. Both
draw from the same declared capacities. Within each domain the executor
uses two kinds of priority queues under contention.

- The [prepared plan](../core/README.md) identifies identical multi-resource
  claims. The highest-ranked waiting member represents its group when the
  bottleneck changes. A higher-ranked arrival can take over. The previous
  representative keeps its place and can rejoin on its next resource check.
- Candidates blocked on the same resource for the same amount share a
  queue, including representatives with different remaining claims. A
  single candidate can wait individually. Releasing one slot need not
  wake every group that also claims a different amount of memory.

Actual completion restores capacity. Each resource indexes blocked queues by
the amount they need. When that amount becomes available, only the queue head
joins the ready tasks. It competes with new arrivals by descending priority,
then descending critical path and ascending task ID. Waking a task reserves
nothing. Admission checks all resources again and applies the backend gates.
If the head encounters another bottleneck, its group moves with it and the
next candidate for the original resource can compete. On submission or
backend refusal, both queues advance according to the remaining capacity.

The [CPU comparison](../../docs/validation.md#mixed-resource-contention)
covers repeated and distinct claims. Work still depends on how many amounts
become affordable and how often candidates change bottlenecks.
With [profiling](../../docs/runtime_profiling.md) enabled, tasks claiming
multiple resources keep individual checks on each relevant release. Even a
partial release can change which blocker a task observes.

## Ownership and lifetime

`core` owns graph, tensor, storage and communication descriptors; `compiler`
owns generic graph certification. Runtime consumes those contracts and owns
actual execution and storage. [Training](../training/README.md) owns optimizer
mathematics, gradient accumulation, phase selection and training schedules.
`ParameterStore` composes the runtime `WeightStore` with training state.
See [package boundaries](../../docs/package_structure.md) before adding a
dependency or moving an implementation.

`WeightStore` manages physical tensor slots, including separately declared
encoded weights and scales. The supported raw dtypes are listed by
`core.weights.WEIGHT_STORAGE_DTYPES`: FP8 and byte storage requires an exact
source dtype; runtime never interprets or quantizes those values. Existing
FP16/BF16/FP32 targets retain floating conversion. Adapters own logical shapes,
scale meanings and native layouts, and acquire all payload/scale slots together
at one version. Registration and restore validate physical tensor geometry;
restore remains a drained boundary requiring prepared consumers to be rebuilt.
Typed staging pools account for the actual bytes of each slot.

Only the original `HostBatch` issued by a pool can access its cached views
or release its reservation. Releasing that batch again is safe. Copies have
no retirement rights, even when the slot index and generation match.

Pass the original weight lease, staging handle or host publication back
to the store that issued it. The store checks object identity before changing
reader counts, allocating transfer slots or writing publication data. Matching
keys and versions do not transfer ownership. A copy or a manually constructed
`WeightLease` can describe a tensor view but cannot retire a store reader.
Releasing the original lease twice at its issuer is safe. Training applies the
same rule to bucket publications. Only staging prepared for the retained
weight cache can fill that cache.

Once publication staging starts, finish through the same publication path
using the local payload returned by the corresponding load. Single-weight
and bucket operations share the reservation on each weight. Resident weights
keep their fixed storage. Each staged resident publication requires a fresh
load or receive target before commit, even if the tensor identity is unchanged.
Streamed weights use the active pool slot or
an identity check on the temporary
allocation. The store drops the temporary allocation's weak reference on
retirement or restore. A streamed replica can still supply an external receive tensor
directly to `WeightStore.copy_publication_to_cpu` without staging. The caller
is responsible for the origin and lifetime of that external tensor.

Resident publication can copy a device source into the existing compute-weight
allocation or expose that allocation as a communication receive target. Its
pending version blocks readers until the caller commits after actual completion.
The published version and resident version then advance together; the CPU mirror
may remain older. Streamed weights continue to require current CPU backing.
`materialize_backing()` refreshes stale mirrors synchronously at an explicitly
drained host-read boundary. Ordinary weight acquisition never refreshes a CPU
mirror implicitly. Training owns update sources, communication and snapshot
timing; runtime owns these physical copies and their version checks.

`export_weights(keys, version)` leases each resident tensor or streamed CPU
backing in place through an online handoff. The transfer must finish before
the context exits. A private destination store collects writable tensors with
`allocate_received`. After all writes complete, `finish_received()` publishes
the entire local generation together. A newly received positive CUDA version
can keep its zero-initialized version-zero host mirror until materialization.

Task actions execute on their declared lane. CUDA actions register asynchronous
work with `TaskContext.track_work` and retain transfer inputs through completion;
CPU consumers wait for actual completion. Leases and resource reservations retire
after their consumers finish. Backend ownership also covers failure cleanup:
`close()` drains recorded work before releasing its resources. The CPU and
PyTorch backends expose `retire_on_close(callback)` for transfer leases whose
normal release belongs to a later graph task. The call returns a cancellation
function for normal retirement. A failed step can leave armed callbacks, which
run after every worker, registered operation and device event has finished.
External kernels integrate through the [fused operation contract](../../docs/fused_operations.md).

`TaskContext.join_works()` attempts each registered wait once, including work
added during finalization. A wait that raises or returns the boolean `False`
leaves completion unconfirmed. A normal return with no value is supported.
Later joins attempt any new work and continue to report the first failure.
The task reports the original action error if it failed before cleanup.

Training and inference register the handles of each nonempty
[P2P batch](../communication/README.md#metadata-and-selection) together.
An empty result or a provider exception during posting leaves the batch
unconfirmed, even if the action catches the exception. Rejection during
local validation launches no work.

When a join or fused finalizer fails, the backend blocks consumers and still
drains other recorded work. A local event cannot confirm a missing external
join. In this case `close()` raises and leaves retirement callbacks armed.
Failed workers retain their context and output for the lifetime of the process.
Unconfirmed device work keeps its storage and device claim. Stop the affected
worker process before reusing its resources. An ordinary task error with a
confirmed drain still allows normal retirement.

Call `close()` from outside the backend's worker pools after execution and
submission have returned. One caller stops admission and waits for outstanding
work and retirement callbacks. A concurrent or reentrant close, including a
worker trying to close its own backend, raises `RuntimeError`. Once shutdown
completes, further calls return immediately. The closing caller receives an
unobserved task error once. If draining or a retirement callback fails, later
calls raise the failure again without repeating cleanup.

The executor can delegate completion polling to the backend using a snapshot
in submission order. Torch's native path omits redundant same-stream waits and
queries each stream only through its first unfinished event in a sweep.
`Executor.run(max_poll_seconds=...)` can tighten the idle sleep cap for
one execution. Each
task retains its own completion and resource-release boundary. Other backends
keep individual `done()` checks; stream identity and CUDA ordering stay in
[the backend](backends/README.md).

Prepared `TaskValue` nodes on supporting backends retain ready/admission order,
capacity accounting, logical IDs and host spans, but create no native submission,
worker Future or device event. Their result reference is captured once at
admission; completion notifications from their dependencies advance them without
recursive polling. CPU joins still require actual completion. Reader management,
cleanup and version publication remain executable actions. Custom backends keep
normal callable execution unless they support this contract; CUDA eligibility
and native dependency expansion belong to [the backend](backends/README.md).
The executor checks the binding on each run. Unbound graphs, exact tuples
and standard training `StepBindings` allow logical-value inlining. Custom
bindings use ordinary submission so reads of `step_context` and their errors
remain observable. A type can opt in by directly extending
`StaticStepContextBindings` and guaranteeing an inert, validated context
throughout execution. Its subclasses need ordinary submission again.
Executions without eligible logical values use ordinary completion polling and
submission, without logical waiter maps, a logical completion queue, candidate
lookups or completion filtering. An empty prepared candidate table also skips
the backend capability query. This choice is local to each execution, including
when the same executor changes graphs or backend eligibility between runs; the
shared scheduling, communication and resource-retirement loop remains unchanged.

Prepared geometry belongs to its storage owner; tensor views also need a live
allocation/lease identity. Graph metadata is shared across runs while bindings,
inputs and completions belong to one execution. Follow the
[development rules](../../docs/development/README.md) for bounded caches,
invalidation, custom-backend fallbacks and regression evidence.

Native workers bind the execution's `core.StepContext` around the action,
tracked work and finalization, and restore the previous context on exit.
Runtime carries this snapshot without interpreting training policy; phase
declarations and control validation remain in training. See
[step-dependent behavior](../../docs/step_behavior.md) for replay and custom
autograd requirements.

## Prepared device operations

`get_device_capabilities` owns the fixed, immutable CPU/CUDA execution metadata:
host pinning and topology transfer kinds. Training previews validate device types
through this description; resource compilation consumes its declared H2D/D2H
kinds instead of inferring them from a device name. Resolution imports no Torch
and runs during setup/compilation. Unknown devices fail before graph mutation.
Transport defaults and group placement remain owned by
[communication](../communication/README.md#metadata-and-selection).

`TorchBackend` and `WeightStore` prepare fixed `device_operations` at
construction. `ParameterStore` exposes its weight owner's operations, and
native weight leases carry that optional capability. Training binds the
needed callbacks into its engine or compiled context. Warm execution does not
look up a backend registry or create a completion proxy. Changing the owner's
device requires rebuilding the store/backend and its compiled plans.

Runtime owns CPU/CUDA pinning, nonblocking input copies, host downloads and
external stream record/wait mechanics. Input-copy actions retain their staged
source; host-download callbacks retain both ends. Callbacks use the current
native stream and return native events unchanged. The existing task backend
continues to own admission, completion and cleanup, including early CUDA
submission with device-side dependency waits. No new synchronization or task
granularity is introduced by this boundary.

RNG operations bind native functions without saving state during preparation.
Training still decides whether recomputation needs replay and owns the saved
record. Replay uses the original PyTorch fork context; stochastic backward runs
outside it. Checkpointing keeps its existing RNG schema and restore ordering.
Native leases reuse their device binding; custom views use a one-device fallback
cache keyed by the actual input device, never a CPU/meta model template.

Metadata-only stores omit this capability and bind deferred operations without
importing PyTorch during compilation or preview. The fallback loads tensor
support when an action actually needs it. This first stage supports CPU/CUDA;
it does not add another device backend. Optimizer math, generic tensor arithmetic,
specialized external-kernel adapters and resource/topology policy remain with
their existing owners.

The [CUDA dependency map](../../docs/cuda_dependencies.md) locates native
stream/completion code, communication assumptions, optional kernels and the
CUDA-dependent checkpoint interface/schema that remain migration boundaries.

## Setup and inspection guides

| Task | Canonical guide |
| --- | --- |
| Select registered collective implementations and transport conditions | [Communication operations](../../docs/communication_operations.md) |
| Initialize distributed execution and independent communication queues | [Communication concurrency](../../docs/communication_concurrency.md) |
| Submit planned collective batches | [Collective coalescing](../../docs/collective_coalescing.md) |
| Declare rank groups, replicas and pipeline participants | [Parallel contracts](../../docs/parallel_contracts.md) |
| Bind shared-memory domains and physical resource limits | [Resource topology](../../docs/resource_topology.md) |
| Bind physical parameter views and packed transfer layouts | [Parameter layouts](../../docs/parameter_layouts.md) |
| Understand training placement and bounded CPU/device transfers | [Component offload](../../docs/cpu_offload.md) and [bucket layout](../../docs/bucket_layout.md) |
| Review future SSD storage and completion boundaries | [SSD offload design](../../docs/ssd_offload.md) (not implemented) |
| Inspect host work, transfers and observed scheduling waits | [Runtime profiling](../../docs/runtime_profiling.md) |

The distributed setup guide specifies device selection, NCCL preparation before
initialization, consistent group creation and low-level graph certification.
Capabilities are checked before execution; separate streams alone do not prove
overlap. Coalescing executes agreed batches from the planner, with completion
and consumer boundaries preserved by the selected policy.

Profiling is optional: `TorchBackend(..., profile=True)` or
`ThreadBackend(profile=True)` records additional spans; `Executor(..., trace=False)`
disables ordinary host-observed task spans. CPU timings, CUDA lane intervals and
model throughput are distinct measurements. Start at the
[documentation index](../../docs/README.md) for training and modeling guides.
