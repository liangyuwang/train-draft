# Communication operations and backend selection

The shared `tierweave.communication` package registers callable communication
implementations and their correlated applicability conditions. Modeling and
runtime use prepared bindings over existing groups. Metadata listing imports no
PyTorch, creates no groups and starts no communication.

Navigation: [catalogue](#catalogue-and-conditions), [execution](#prepared-execution),
[AG and RS](#equal-size-shard-collectives),
[ownership](#backend-and-resource-ownership), [modeling](#modeling-and-fused-operations),
[comparison](#profiling-comparison-boundaries).

## Catalogue and conditions

```python
from tierweave.communication import list_communication_implementations

choices = list_communication_implementations(
    operation="all_reduce", backend="nccl", device="cuda",
    dtype="bfloat16", reduction="sum", group_size=4,
)
records = [choice.to_dict() for choice in choices]
```

`CommunicationImplementation` identifies the operation, versioned mathematical
semantics, executable provider, dependencies, completion contract and optional
autograd support. Its `CommunicationConditions` describe supported combinations
of backend, device, payload dtype, reduction, split mode, contiguous/strided
layout, topology, group size and asynchronous execution. Conditions are tested
as complete combinations. A topology-constrained implementation rejects an
unknown topology; rank numbering does not establish physical locality.

Declarations are separate from installed availability and measured evidence.
`communication.backends.torch_distributed.probe_backend` explicitly probes the
installed PyTorch provider. A declaration never installs a library. Reduction
arithmetic remains `backend_defined` unless the implementation provides a more
specific guarantee; a BF16 payload does not imply FP32 accumulation.

`register_communication_implementation(info, execute)` registers an executable.
Tensor collectives and routing receive a bound context and operation arguments;
the specialized batch executor receives validated tensors/calls and explicit
native group/provider handles, returning aggregate Work and any submission error.
Preparation freezes both the metadata and callable. Unsupported selections raise;
they do not silently switch to another provider. Built-in implementations cover reduce, broadcast,
all-reduce, gather, reduce-scatter, equal/variable all-to-all, P2P and barrier,
with separately declared differentiable gather/exchange variants.

The Gloo TP reduce-scatter reference is explicitly named
`torch_all_reduce_slice`. It is a blocking all-reduce followed by the local
rank's slice, and allocates an input-sized clone. It is distinct from the native
NCCL `torch_reduce_scatter` implementation and appears in the resolved metadata.

## Prepared execution

```python
from tierweave.communication import bind_communication

# native_group and group_spec were supplied by the execution owner.
communication = bind_communication(
    native_group, group_spec=group_spec, operations=("all_reduce",),
    implementations={"all_reduce": "torch_all_reduce"},
)
communication.all_reduce(tensor, op="sum")
selection = communication.to_dict()
```

`BoundCommunication` borrows the group, observes its actual backend/membership,
and resolves implementations once. Its immutable `signature` includes the
selected implementation contracts. Repeated operations validate current tensor
metadata and invoke the prepared callable without catalogue discovery. Explicit
`async_op=True` returns native work; the caller owns completion and tensor
lifetimes. Runtime's `Communicator` records this work in the task context so
normal stream joins, consumer dependencies and lease retirement still apply.

The runtime accepts group-specific choices:

```python
from tierweave.runtime import Communicator, ProcessGroups

groups = ProcessGroups.create(
    mesh, backend="nccl", group_backends={"world": "gloo"},
)
communicator = Communicator(
    groups,
    implementations={data_group_name: {"all_reduce": "torch_all_reduce"}},
    topologies={data_group_name: "single_node"},
)
```

The example assumes an already initialized Gloo WORLD and a device bound for
NCCL subgroups. `backend` remains the subgroup default; `group_backends` provides
explicit overrides and validates an explicitly selected WORLD against the
existing handle. CPU routes have a separate `cpu_implementations` mapping.
Use actual registered group names. `describe_communication()` reports requested
choices and the routes actually bound; it performs no hidden profiling.
Provide the same global selection/topology mappings on every rank, including
entries for groups that rank does not join. Only local member routes are bound.

`ProcessGroups.create` first exchanges setup metadata over the initialized WORLD.
Different group registries, backend choices, warmup settings or timeouts fail
collectively before the first `new_group`. Local validation errors are also
exchanged so other ranks cannot proceed into subgroup creation alone. This
requires every WORLD rank to call setup; it adds no per-step checks or barriers.

Training admission agrees on implementation-selection signatures before data
communication, including cache hits. Module selections also enter whole-phase
protocol signatures. Native NCCL coalescing is disabled for alternative selected
collective implementations; it cannot bypass a selection by silently calling
the built-in batched adapter. A custom batch protocol needs its own completion
and compatibility evidence.

The native homogeneous NCCL batch is registered as a complete communication
implementation. Runtime owns its certified batch boundaries, route validation,
tensor lifetimes and aggregate Work. Even if submission fails partway through,
the runtime retains the aggregate completion before propagating the failure.
The catalogue declaration alone does not authorize automatic grouping.

## Equal-size shard collectives

Select `all_gather_into_tensor` (AG) and `reduce_scatter` (RS) independently
on each route. Neither is bound by default in `Communicator`. Use
`implementations` for the ordinary communication lane and
`cpu_implementations` for groups configured by `ProcessGroups.configure_cpu`.
The latter lane requires `domain="cpu"`. A CPU-only run can also exercise
the ordinary lane with Gloo.

| Operation | Explicit blocking Gloo reference | Asynchronous NCCL selection |
| --- | --- | --- |
| AG | `torch_all_gather_concat` writes rank-ordered chunks into the output | `torch_all_gather_into_tensor` |
| RS | `torch_all_reduce_slice` clones the input, sums it and copies the local segment | `torch_reduce_scatter` |

The example assumes two ranks in an initialized Gloo world, a world-sized
Gloo control group, prepared `groups` and a CPU `TorchBackend` named `backend`.
Every rank enters preflight before payload submission.

```python
from tierweave.core import CommunicationCall
from tierweave.runtime import Communicator

comm = Communicator(groups, implementations={"world": {
    "reduce_scatter": "torch_all_reduce_slice",
    "all_gather_into_tensor": "torch_all_gather_concat",
}})
rs = CommunicationCall(0, "world", "reduce_scatter", (4, 3), "float32",
                       output_shape=(2, 3), rank_order=(0, 1),
                       reduction="sum", temporary_bytes=48)
ag = CommunicationCall(1, "world", "all_gather_into_tensor", (2, 3), "float32",
                       output_shape=(4, 3), rank_order=(0, 1))
comm.preflight((rs, ag), control_group=control_group, execution_device=backend.device)
```

The input is `shape`. Both shapes must have positive dimensions and matching
trailing dimensions. The full leading dimension is the shard length times
the group size. Supply the group's ordered global ranks in `rank_order`.
RS requires `reduction="sum"`. Normalization belongs to the caller.
The same payload dtype applies to both tensors. Reject aliases, uneven splits,
roots, unsupported choices and implicit fallbacks.

Pass the executor's concrete `torch.device` as `execution_device` for collective
admission. The default `None` defers the executor device check to submission.
On the ordinary lane, tensors must match the execution device, including
accelerator index and any process group device binding. Use `Lane.CPU_COMM`
for CPU payloads on an accelerator executor so host reads wait for device
copies to complete.

Use `comm.shard_collective(context, call, output, input)` in the corresponding
ordered task. It checks the declaration against the lane, ordinal, queue,
group and live tensor metadata. The low-level `all_gather_into_tensor` and
`reduce_scatter` methods take an explicit group. Callers that use them directly
own the match to the manifest. Keep input and output alive and disjoint through
completion. Async work joins the task's completion boundary. A missing or failed
completion prevents safe reuse. Never retry an uncertain submission in place.

`temporary_bytes` defaults to zero. The Gloo RS reference requires at least
the input byte count. Reserve the declared amount as
`Task.resources["communication_temporary_bytes"]` and provide the corresponding
executor capacity. Both joint graph certification and submission check the
reservation. Backends pass each task's admitted requests through
`TaskContext.resources`. If two communication lanes share this resource, or
a communication task shares it with an ordinary task, supply a
`SchedulingPolicy` so joint validation can check capacity waits across ranks.
The [two-rank example](../tests/test_shard_collectives_gloo.py)
exercises the reference paths. The [graph tests](../tests/test_shard_collective_manifests.py)
cover queue order, shared capacity and rejection of inconsistent declarations.

## Backend and resource ownership

`torch.distributed` is the current collective API provider; NCCL and Gloo are its
registered transports. The backend adapter supplies creation/destruction methods
and availability/version checks. `ProcessGroups` continues to own subgroup
creation order and teardown. WORLD and externally supplied routing buffers keep
their explicit caller ownership. Importing or binding an operation never creates
an implicit distributed world.

Group creation validates every selected transport before allocating subgroups.
If creation or warmup fails, already created local subgroups are released in
reverse order while preserving the setup error; caller-owned WORLD is retained.

NCCL-specific initialization requirements live in
`communication/backends/nccl.py`. The existing
`runtime.prepare_nccl_environment` entry point retains its setup evidence and
compatibility. Runtime still owns execution/device exclusivity, streams,
communication ordering, completion events and buffer lifetimes. Core group,
call and fused-protocol descriptors remain in `core`.

Python-object handshakes for admission, shared-memory setup and checkpoint
coordination remain with their owning control paths. The implementation catalogue
currently covers tensor data movement and its synchronization/batching protocols;
it does not make control-plane serialization selectable.

## Modeling and fused operations

Native TP/SP/CP attention and native EP MoE use the shared registered collectives.
Their factories accept `communication_implementations` and an explicit
`communication_topology`. Actual bindings are frozen with the module and included
in its execution signature; replacing a binding requires rebuilding the adapter.

MoE routing lives in `communication/collectives/moe_routing.py`; DeepEP is an
implementation of its expanded `dispatch` and `combine` protocol, including
first-order adjoints. Dispatch and combine retain distinct operation/semantic
IDs. `bind_deep_ep` borrows a live buffer;
its BF16 payload, FP32 gates, capacity, alignment and calling-stream completion
requirements remain explicit. The model owns routing scores and expert GEMMs.
`routing_implementations` selects compatible expanded-routing implementations.
The framework does not allocate or destroy a DeepEP buffer implicitly.

FlashComm dispatch/GEMM and GEMM/combine remain whole modeling implementations.
Official PyTorch DTensor TP and Transformer Engine CP also retain their native
protocol owners. `ComponentCommunication` declares the implementation owner,
operation requirements and whether the internal protocol is opaque. These
declarations do not claim that an opaque kernel's internal collectives are
replaceable through the shared registry. Training completion adapters retain
their existing whole-phase contract and native-context lifetime checks.

## Profiling comparison boundaries

Compare implementations of the same declared operation under equal applicable
conditions: group members/order, topology, message sizes and split distributions,
payload/reduction precision, buffer layout, and completion scope. Check logical
rank-ordered contents for transport operations and numerical tolerances for
reductions. Autograd variants additionally require gradient checks.

Record actual selection metadata, installed versions and timing scope with each
measurement. Asynchronous submission latency is distinct from data-ready
completion. Standalone communication timings, fused component timings and model
step timings are separate observations. The [built-in comparisons](benchmarking.md#compare-communication-primitives)
use the same registry for candidate discovery and explicit selection.
Their results do not change production selection.

See the [source map](../tierweave/communication/README.md),
[runtime profiling](runtime_profiling.md) and [validation record](validation.md).
