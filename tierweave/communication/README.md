# Shared communication operations

This package owns communication semantics, implementation registration and
external-library adapters. Modeling and runtime can share these operations
without importing one another. Only `core` is a project dependency. Metadata
imports do not load PyTorch, initialize distributed state, install dependencies
or run probes.

For the subdirectory guides, see [transport backends](backends/README.md) and
[collective implementations](collectives/README.md).

| File or directory | Responsibility |
| --- | --- |
| [contracts.py](contracts.py) | Correlated backend/device/dtype/layout/topology/completion conditions and semantic identities |
| [catalog.py](catalog.py) | Inert registration storage used by implementation modules |
| [registry.py](registry.py) | Builtin loading, metadata listing/filtering and explicit selection |
| [binding.py](binding.py) | Immutable per-group selections and dynamic payload validation |
| [comparisons.py](comparisons.py) | Comparison and trial contracts, registration and shared bandwidth conversion |
| [group_inputs.py](group_inputs.py) | Discover candidates, validate settings and prepare private rank-local operands |
| [backends/torch_distributed.py](backends/torch_distributed.py) | Shared NCCL/Gloo declarations, device defaults/placement, explicit availability probes and native group lifecycle |
| [backends/nccl.py](backends/nccl.py) | NCCL version/initialization evidence and native coalescing API/hook checks |
| [collectives/all_reduce.py](collectives/all_reduce.py) | Reduction result delivered to every group rank |
| [collectives/reduce.py](collectives/reduce.py) | Reduction result defined only at the destination rank |
| [collectives/all_gather.py](collectives/all_gather.py) | Rank-ordered gather and explicitly selected tensor-concatenation variant |
| [collectives/reduce_scatter.py](collectives/reduce_scatter.py) | Native reduce-scatter and explicitly selected all-reduce/slice variant |
| [collectives/all_to_all.py](collectives/all_to_all.py) | Equal/variable split exchanges and differentiable exchange |
| [collectives/broadcast.py](collectives/broadcast.py) | One source's payload delivered to all group ranks |
| [collectives/p2p.py](collectives/p2p.py) | Explicit global-peer sends and receives |
| [collectives/barrier.py](collectives/barrier.py) | Group synchronization |
| [collectives/coalesced.py](collectives/coalesced.py) | Ordered NCCL batch registration and comparison using the [native manager](backends/coalescing.py) |
| [collectives/moe_routing.py](collectives/moe_routing.py) | Paired expert dispatch/combine operations and adjoints using the [DeepEP adapter](backends/deep_ep.py) |

Files are named for communication functionality. All-reduce and reduce have
different result placement and are separate operations. MoE dispatch and combine
form a routing protocol with independent semantic identities; implementations
are compared within each operation. Library names identify implementations
inside these functional files.

## Metadata and selection

The provider is the API integration, such as `torch.distributed`; NCCL and Gloo
are backend choices through that provider. A named implementation identifies
one executable operation. Each implementation has correlated conditions, a
semantic identity, dependency declarations and a completion contract.
Declarations are not runtime availability probes or benchmark evidence.
`CommunicationConditions.native_graph_backends` optionally declares native graph
support for that exact condition combination; catalogue filters accept
`native_graph_backend`. An empty tuple does not authorize capture. The current
[native graph integration](../../docs/native_graphs.md) captures local math
only and does not enable distributed capture from a completion declaration.
`backends.torch_distributed.describe_group_backend` validates the fixed builtin
support table without importing Torch. The same descriptors are registered in
the catalogue and consumed by group bindings and native parallel adapters.
`default_group_backend` supplies metadata-only device defaults to training
previews. `group_device` resolves a concrete current device once during TP
construction; CPU placement never queries CUDA. Explicit availability probes
remain separate, and unsupported choices never silently fall back to CPU/Gloo.
Component device declarations and Gloo-specific SP implementation choices stay
with their implementations; registering metadata alone adds no native support.

Completion values distinguish `calling_stream_joined` (the output is ordered
for the calling stream), `calling_stream_or_work` (the caller can request a
native asynchronous Work), and `work_sequence` (P2P returns completion
handles for the batch). A joined CUDA stream does not imply host
synchronization. CPU calls without an asynchronous Work finish before returning.
`aggregate_work_and_failure` exposes both the native batch Work and any launch
failure; runtime tracks that Work before propagating the failure.

For `batch_p2p`, join every returned Work. A nonempty batch requires at
least one handle and one handle can cover multiple transfers. An idle rank
can pass an empty sequence and receives no handles. The optional
`on_post_error` callback receives the original exception if the provider
raises during posting, when some transfers may already be in flight. It
defaults to `None`. Local validation precedes posting and skips this callback.

```python
from tierweave.communication import list_communication_implementations

eligible = list_communication_implementations(
    operation="all_reduce", backend="gloo", device="cpu", dtype="float32",
    reduction="sum", group_size=2,
)
records = [implementation.to_dict() for implementation in eligible]
```

Prepare native selection once, after the caller has initialized the world and
created the intended group:

```python
from tierweave.communication import bind_communication

communication = bind_communication(
    process_group, group_spec=group_spec,
    operations=("all_reduce", "reduce_scatter"),
    implementations={"reduce_scatter": "torch_all_reduce_slice"},
)
work = communication.all_reduce(tensor, op="sum", async_op=True)
# Runtime callers retain tensor and register work on the task context.
context.track_work(work)
```

Bindings retain selected callables and immutable metadata; changing a source
configuration mapping cannot change an active binding. No warm call searches
the registry or reconstructs membership. Payload dtype, layout, shape, splits,
root/peer and completion mode remain dynamically validated. Group lifetime,
stream ordering, distributed agreement and Work completion remain owned by the
caller. Binding never creates or closes a native group.

Binding checks the provider's observed group-local rank against any explicit
`global_rank`; conflicting declarations, invalid observations and rank-query
failures are rejected. An injected provider without a rank observer must receive
an explicit `global_rank`. Missing or invalid rank information never defaults
to local rank zero.

Unsupported selections fail explicitly. Gloo's tensor gather and reduce-scatter
reference paths use the names `torch_all_gather_concat` and
`torch_all_reduce_slice`; they are never silently substituted for native
implementations. Unknown topology does not satisfy a topology restriction, and
unknown group size does not satisfy a size restriction. Caller-supplied topology
is a declaration, not a hardware probe.

The functional exchange/gather variants include PyTorch's autograd communication
protocol as part of their implementation. Their backward is not independently
swapped under an existing forward. A distinct executable registration is needed
to compare another forward/backward pair. The initial functional gather
declaration excludes Gloo's subgroup backward; CP's explicit exchange-based
recipe remains available in modeling.

## Built-in comparisons

Each [collective family](collectives/README.md) declares its own defaults,
logical reference, independent equation and measured implementations with
`@comparison`. The [discovery API](../benchmarking/README.md#compare-process-groups)
joins these recipes to the current registration catalogue by operation.
An implementation matching the operation's differentiation contract joins
the next discovery snapshot when its name is a manifest identifier (dot-separated
lowercase segments starting with a letter, with digits and underscores allowed).
`functional`, `functional.float32` and `functional.float64` are reserved.
Other names remain available through the communication registry.
The workload ID is
`communication.<operation>`. Use the operation name alone with the
[command line](../../docs/benchmarking.md#compare-communication-primitives).

| Operations | Input and completed result |
| --- | --- |
| `all_reduce`, `reduce` | Reduce each rank's matrix by `sum` or `max`. Only the destination of `reduce` has a defined result. |
| `broadcast` | Deliver one source matrix to all participants. |
| `all_gather`, `all_gather_into_tensor` | Check ordered list pieces or contiguous concatenation. Each input has `rows` rows. |
| `reduce_scatter` | Reduce a concatenation of group-sized input blocks. Each rank owns one block of `rows` rows. |
| `all_to_all` | Exchange equal or variable row counts. Check source order and the local receive size. |
| `differentiable_all_gather`, `differentiable_all_to_all` | Include the provider's backward communication and verify the input gradient against all receivers' cotangents. |
| `p2p` | Send to the next member and receive from the previous member in a ring. Join every returned Work. |
| `barrier` | Complete a group synchronization. There is no numerical payload. |
| `collective_batch` | Submit homogeneous ordered calls, join aggregate Work and check each defined member against separately completed calls. |
| `dispatch`, `combine` | Check expanded token routing and its first-order adjoint. Compare within each expert by a unique FP32 route label, verify padding and exclude initial handle creation from combine timing. |

### Payload and transport settings

- Matrix dimensions `rows` and `columns` are positive integers, default 8 and 16.
  `dtype` defaults to `float32`. Ordinary payloads also accept `float16`,
  `bfloat16`, `float64`, `int8`, `uint8`, `int32`, `int64` and `bool`.
  Differentiable calls require floating-point tensors. Barrier has no payload settings.
- `reduction` defaults to `sum` and also accepts `max`. `root` is a zero-based
  index in the group, default 0. The comparison maps it to a global rank
  before a rooted call. The same mapping applies to ring peers.
- `split_mode` defaults to `equal`, with `rows` per peer. In `variable`
  mode every sender except the last redirects one row of its own block to
  the next rank. This covers unequal receive totals and empty blocks at
  `rows=1`. In `skewed`, each sender directs half of each other
  destination's rows (rounded up) to rank zero. In `empty_source` or
  `empty_destination`, the last rank sends or receives nothing and rank zero
  takes its share. All preserve the global row count. The backward comparison
  inverts the splits. Only the all-gather baseline pads its transfers.
- Where selectable, `async_op` defaults to `false`. Setting it to `true`
  measures submission through completion. P2P and batches always wait for
  Work. Autograd pairs use their joined protocol. Ineligible registered
  implementations report an exclusion, including synchronous-only alternatives.
- A batch has `batch_size` members (integer ≥ 2, default 2). Choose
  `kind` from `all_reduce_sum` (default), `all_reduce_max`, `reduce`
  and `broadcast`. Only the last two use `root`. The built-in native
  path requires the NCCL manager and group hooks.
- Routing defaults to 8 tokens, 128 columns, BF16 payloads, 2 experts per
  rank, `top_k=2` and `expert_alignment=16`. `experts_per_rank`, `top_k`
  and `expert_alignment` are positive integers. Select at most the total
  expert count and at most 2^24 expanded routes across the group so every
  slot has a distinct FP32 label. For native execution pass a live
  DeepEP V2.6 `buffer` to `case` in Python, sized for that group and payload.
  The caller retains ownership throughout the run. Routing and the MoE
  factory share the live-buffer, group and BF16 capacity checks at setup.
  Standalone routing accepts a buffer with `group=None` only for the default
  world group. The model and training adapter require an explicit matching
  handle. The comparison checks
  zero padding in dispatched payloads, masks undefined gate padding before
  backward and restores the input tensors between samples.

Each source uses a private generator keyed by seed, group index and operand
stream. Small integer-valued data allows exact checks for movement, rank
order and typical reductions. Floating-point references promote the stored
values to FP64 by default. Integer and boolean results retain their dtype.
All checks use zero tolerance. Larger reductions may exhibit actual rounding
or integer wraparound at the configured dtype. A timed `functional` call
uses real transport, usually a list gather plus local math. It may require
group-sized temporary storage. The logical CPU calculation has no timing.

## Extensions and profiling boundaries

Register `CommunicationImplementation` metadata and its executable through
`register_communication_implementation(info, execute)`. The callable receives the
operation's prepared context and payload. Ordinary collectives use a bound group
first; the native batch executable takes validated tensor/call sequences plus
explicit borrowed `handle` and `dist` keyword arguments, and returns
`CoalescedSubmission(work, failure)`.
Alternate implementations of an existing operation preserve its semantic
identity. Distinct numerical operations need distinct operation identities.
Group binding checks static conditions, and each public payload method checks
the actual tensor request. Specialized routing contexts perform their own
payload and live-context checks.

Use the resolved signature and metadata in profiling records, together with
actual workload, hardware and software versions. Latency comparison needs the
same completion boundary; native async Work creation is not operation completion.
Profile performance separately from diagnostic trace collection. Collective
coalescing eligibility is an explicit protocol promise; runtime owns whether a
certified batch can use it.

`torch_nccl_coalesced` is an explicit `collective_batch` implementation and is
excluded from default `BoundCommunication` operations. The runtime records
defaults for backends supported by its group adapter in the global selection
signature. The communicator computes a SHA-256 digest of the full signature
once during construction. Training exchanges that digest at each step and
retains the full signature locally for inspection and graph certification.
The [batch implementation](collectives/coalesced.py) declares the exact
primitive registrations it can submit, the supported call kinds and dtypes.
Selecting a custom primitive for those operations disables native batching
even when the primitive advertises coalescing support. Runtime retains batch
planning, route evidence, tensor leases and task completion. The registered
executable owns the native manager and transport calls.

Model-specific fused compute/communication implementations remain in modeling.
Their complete phase contracts and runtime completion adapters preserve fusion,
overlap and buffer lifetime. Registering their communication requirements does
not split an opaque fused kernel into independent collective tasks.
