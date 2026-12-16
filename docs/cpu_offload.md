# Component placement and CPU gradient accumulation

Each block declares a list of offloaded components before bucket planning or
tensor allocation. Four component names select CPU placement:

| Component | Meaning |
| --- | --- |
| `master_weight` | Authoritative FP32 optimizer weight on its owner's CPU; otherwise on its device. |
| `weight` | Compute-precision weights, streamed from CPU backing when selected. |
| `grad` | CPU FP32 gradient accumulation, with backward contributions transferred through bounded receive slots; otherwise device accumulation. |
| `optim_state` | Authoritative FP32 optimizer state on its owner's CPU, with bounded GPU scratch only during its optimizer phase; otherwise authoritative state stays on its device. |

A list is the complete requested selection, not an addition to implicit
offloading. `weight` requires `master_weight`; streaming compute weights with
device-only authoritative master placement raises `ValueError`. Master weights
and optimizer state otherwise choose CPU/device independently and retain their
existing owner sharding.

With ordinary eager AdamW, offloading both `master_weight` and `optim_state`
places the update on CPU. A device-resident gradient is reduced on device and
only its optimizer owner downloads it. DDP has one such owner per replica. With
ZeRO-1 each owner receives only its assigned buckets. A built-in AdamW download
can start once the owner's reduction finishes and a host slot is available, even
while clipping or another independent optimizer update is in flight. The host
receive window is bounded by `optimizer_window`. Authoritative updates wait for
gradient acceptance and reader retirement.

[Sliced ZeRO-1](training_sharding.md#sliced-optimizer-placement) packs
only valid local master and moment intervals. Its training gradients
remain on device. The shared CPU gradient protocol below applies to
whole buckets. Each sliced owner has one staging window regardless of
the number of virtual pipeline chunks on that rank.

For optimizers with device computation, selecting `optim_state` sets the GPU
temporary-storage lifetime. Owner state transfers wait for local
forward/backward completion, including final
gradient accumulation and all shared uses. The engine registers device update
slot capacities without allocating those slots during initialization. Each
bucket leases only the typed storage it needs for the update, and releases it
after its device consumers and D2H complete. Different owned buckets retain the
H2D--Muon--D2H pipeline within `optimizer_window`; no nonowner repeats the Muon
calculation. CPU state placement does not require prefetching that state during
backward or holding an idle GPU copy throughout the step.

Host pinned staging and weight-transfer buffers keep their existing policies.
Authoritative components configured on GPU remain persistent. Device update
scratch is separate from both: this also applies to mixed component packets so
a device-resident master does not force offloaded state packets to be prewarmed.
Returning scratch to the allocator permits reuse by subsequent phases; CUDA
allocator-reserved bytes may remain cached and are not a promise of live tensor
storage. Preview distinguishes preallocated device bytes from admitted temporary
capacity. Optimizer kernel workspaces still require additional memory.

Use `grad` to request CPU FP32 accumulation. To accumulate microbatches on
the device and reduce the finished bucket on CPU, use
`OffloadPolicy(gradient_reduction_device="cpu")` with CPU master and optimizer
state. Each rank transfers its local bucket once after its last contribution.
The DP subgroup reduces those host gradients to its owner and replicated owners
synchronize before clipping. The owner keeps the reduced gradient for optimizer
math. Local accumulation and collective input retain the configured gradient
storage dtype. The default reduction device follows the accumulator.

The private CPU reduction uses one pinned receive slot per in-flight bucket,
bounded by `grad_transfer_window`. After the subgroup reduce, each owner copies
its result to an owner-only CPU buffer and returns the slot before owner
synchronization and global clipping. Nonowners release their slot after the
subgroup reduce. A packed bucket of N elements therefore uses an additional
N elements of persistent CPU gradient storage per owner copy. Publication keeps
the device-accumulation path's collective, and TP keeps its gather/scatter order.

`BlockConfig(offload=...)` accepts either a component list or a typed
`OffloadPolicy`. Lists are complete selections, order-independent, and reject
duplicate or unknown names. An empty list selects resident compute weights,
device master weights/state and device gradient accumulation. Precision is
configured separately. CPU initialization and initial device loading are unchanged.
For resident weights with device masters and device gradients, publication copies
the updated master directly into fixed device compute-weight storage, then uses
the declared replica broadcast when needed. CPU optimizer-state offload still
transfers its state; it does not force compute weights through CPU. This route
is selected per resolved parameter bucket, so different block placements can
coexist in one step and tied parameters retain one consistent placement.

CPU backing storage remains allocated, but its version may lag resident weights.
`WeightStore.materialize_backing()` explicitly refreshes stale mirrors at a
drained host-read boundary; `ParameterStore.state_dict()` does this before
exporting a checkpoint. Acquiring compute weights never triggers this copy.
CPU masters, streamed weights and the shared CPU-gradient publication protocol
keep their required host transfers. Mode strings such as `"none"` and `"both"`
are not accepted.

The [SSD offload design](ssd_offload.md) records a future capacity tier with
per-block component placement and bounded host staging. SSD offload is not
implemented; the existing CPU/device selections and allocated CPU backing remain
unchanged. Temporary offload is separate from recovery checkpointing.

Omitted block settings inherit the supplied default `BlockConfig`, then existing
parameter metadata. To apply CPU master/state placement as the default, supply
`default=BlockConfig(offload=OffloadPolicy())` to `apply_block_config`.

Compute-weight streaming remains independent of gradient placement.
Activation `recompute`/`retain` remains a separate policy. Shared aliases must
have one canonical parameter key, and every block using that key must resolve
to the same complete offload policy, including uses relying on the default.

`get_offload_registry()` exposes the four placement choices through the existing
`OptionSpec`/`EffectSpec` configuration API, including scope, change timing,
defaults, supported combinations and numerical/memory/performance effects.
`OffloadPolicy` consumes the same defaults and constraints. This is an init-time
tuning space: changing placement requires rebuilding storage and the engine,
not mutating a running step. See [registered offload controls](public_interfaces.md#per-block-offload-controls).

CPU gradient accumulation always stores FP32. Device accumulation accepts
`grad_storage_dtype="float32"` (default) or `"bfloat16"`; use a typed policy to
select the latter:

```python
from tierweave.training import BlockConfig, OffloadPolicy, PrecisionPolicy

gpu = OffloadPolicy.from_components([])
cpu_grad = OffloadPolicy.from_components(["grad"])
gpu_bf16_grad = BlockConfig(
    offload=gpu, precision=PrecisionPolicy(grad_storage_dtype="bfloat16"),
)
```

BF16 gradient storage performs FP32 addition and rounds back to BF16 after
**each contribution**: `s[k] = BF16(FP32(s[k-1]) + FP32(g[k]))`. A block with one
contribution per microbatch therefore rounds after each microbatch; shared
parameters or adapters contributing multiple times round at each addition.
This differs from retaining an FP32 sum and casting only at the end. Small
contributions can be lost as the accumulated value grows, and later FP32
conversion cannot recover discarded bits. Persistent gradient storage uses
half the FP32 bytes; produced gradients, transfer slots and temporary workspace
still contribute to peak memory. `grad=True` with BF16 storage is rejected.
The runtime uses native in-place `add_`, without an explicit full-gradient FP32
cast during accumulation. Contributions must be dense strided FP16/BF16/FP32
tensors matching the accumulator's shape and device. PyTorch's [CUDA ufunc generator](https://github.com/pytorch/pytorch/blob/v2.5.1/torchgen/dest/ufunc.py#L181)
uses the [FP32 opmath type for BF16](https://github.com/pytorch/pytorch/blob/v2.5.1/aten/src/ATen/OpMathType.h#L20)
inside the kernel before writing the storage dtype.

The precision registry reports `bf16_gradient_accumulation`, and applying the
block configuration emits a `RuntimeWarning` before execution. Direct `ParameterStore.register` and
`ParameterStore.from_plan` setup also warn once per store, naming affected local
parameters; callers using both setup APIs may see both policy and store warnings.
The warning is not emitted on every training step. Device gradient reductions
communicate the accumulator's declared dtype, so BF16 storage also selects BF16
collective buffers. The FP32-addition contract describes local accumulation;
it does not guarantee FP32 arithmetic inside NCCL collectives.
Gradient precision selection has `update_semantics=changes` and
is not grouped with placement-only equivalence. Validate convergence for the
target workload; this declaration does not establish training-quality loss.

Placement-only controls preserve the mathematical update under matching dtypes,
formulas and lifecycle conditions. CPU/device grouping and optimizer arithmetic
can still change rounding. CPU gradient offload reports
`offload_rounding_difference` and emits a construction-time `RuntimeWarning`;
it does not add FP64 or compensated accumulation or imply an accuracy ranking.
See [PyTorch's numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html).

The following is an integration snippet, not an executed example. The caller
has initialized `torch.distributed`, selected the local CUDA device, and supplied
`rank` and `initial_cpu_values` from its model adapter. All world ranks call
process-group and shared-storage setup in the same order.

```python
from tierweave.core import ParallelMesh
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.planning import plan_bucket_layout
from tierweave.runtime import Communicator, ProcessGroups
from tierweave.training import (
    BlockConfig, EngineConfig, OptimizerConfig, ParameterSpec, ParameterStore, apply_block_config,
)

mesh = ParallelMesh(nodes=2, gpus_per_node=4, pp_degree=1)
group = mesh.group_for_rank("dense_dp", rank)
groups = ProcessGroups.create(mesh, backend="nccl")
communicator = Communicator(groups)

# These names describe arbitrary model-adapter blocks; the framework does not
# implement or infer attention, MLP, expert routing or tensor parallelism.
block_parameters = {
    "block0": ("p0",),
    "block1": ("p1",),
    "block2": ("p2",),
    "block3": ("p3",),
}
layout_specs = tuple(
    ParameterLayoutSpec(
        key, (64, 64), stage=0, group=group.name,
        state_names=("first_moment", "second_moment") if key == "p3" else ("momentum",),
        ready_order=3 - index,
    )
    for index, key in enumerate(("p0", "p1", "p2", "p3"))
)
store_specs = {
    item.key: ParameterSpec(
        item.key,
        optimizer=OptimizerConfig(kind="adamw") if item.key == "p3" else
                  OptimizerConfig(kind="muon", orthogonal_dtype="bfloat16"),
    )
    for item in layout_specs
}

# Apply policies to BOTH metadata registries before allocation. Resolving only
# the store or only the layout would leave conflicting placement declarations.
configured = apply_block_config(
    layout_specs, store_specs, block_parameters,
    {
        "block0": BlockConfig(offload=["master_weight", "optim_state"]),
        "block1": BlockConfig(offload=["master_weight", "optim_state", "weight"]),
        "block2": BlockConfig(offload=["master_weight", "optim_state", "grad"]),
        "block3": BlockConfig(offload=["master_weight", "optim_state", "weight", "grad"]),
    },
)
layout_specs, store_specs = configured.parameters, configured.parameter_specs
layout = plan_bucket_layout(
    layout_specs, mesh.groups(),
    rank_stages={r: mesh.coordinates(r)[1] for r in range(mesh.world_size)},
    topology=mesh.topology,
    bucket_target_bytes=8 * 1024 * 1024,
)
store = ParameterStore.from_plan(
    layout, store_specs, initial_cpu_values,
    rank=rank, device="cuda", communicator=communicator,
)
config = EngineConfig(prefetch_depth=2, grad_transfer_window=2, optimizer_window=2)
# Pass config, the same communicator, layout order and model invocations to the engine.
```

These four lists illustrate the existing CPU-master/state paths. Empty lists,
independent owner placements and the typed BF16 selector add other combinations.
Selecting `master_weight` or `optim_state` changes neither
bucket ownership nor ZeRO sharding; only designated owners retain those values.
At the lower metadata layer, `gradient_residency` selects CPU/device accumulation,
`grad_storage_dtype` selects its storage precision, and
`master_weight_residency`/`optimizer_state_residency` independently select owner
storage. `apply_block_config` updates the selected fields in both registries before
planning; changing only one registry would leave inconsistent metadata.

`ResourceTopology` separates physical `rank_hosts` from coherent CPU memory
domains. A CPU-gradient bucket's logical replica group is intersected with each
selected accumulation group inside a domain. Each intersection has one FP32
partial-sum arena and a representative;
representatives reduce to the existing global bucket owner. The owner alone
retains master weights and optimizer state. A singleton intersection needs no
local gradient collective; a replica group contained in one accumulation group
needs no representative-to-representative gradient transfer. Dense and expert groups use this same rule.
EP token exchanges and PP activation messages retain their module/pipeline
contracts. The legacy `rank_hosts=` planner input creates one domain per host;
explicit domains can split a host or span hosts with a suitable backend. See
[resource topology](resource_topology.md) for capability and capacity rules.

Shared CPU arenas are allocated through the domain's declared backend. The
built-in POSIX backend uses file-backed `mmap` with process/thread write exclusion
and requires a physically local domain. Its shared arena is **not pinned**.
The plan records the arena's first-touch rank separately from its reduction
representative and optimizer owner. Complete declared link costs can influence
that placement while compatible buckets remain contiguous. Optional strict CPU
locality labels require a backend that supports them; POSIX first-touch alone
does not bind NUMA memory. A coherent domain can retain several accumulation
groups to avoid having every contributor update one remote partial.
Independent rank processes do not each allocate a full persistent copy of these
gradient/backing arenas. Compatible buckets remain contiguous within their
shared arena; parameter views retain their planned offsets.

Each GPU receives a bounded set of private pinned D2H slots. Backward gradients
are copied in their produced compute dtype or FP32, then accumulated directly
into the shared FP32 `master_grad` view after DMA completion. `grad` is a
transient contribution, not a second persistent gradient arena: its CPU copy
lives only in the receive window until accumulation. The GPU source can retire after
D2H; the pinned destination can retire only after CPU accumulation. Multiple
GPUs never DMA over the same accumulated partial sum. A shared parameter's
contributions from all blocks and microbatches must finish before reduction.
`grad=None` still retires the contribution and preserves the zero-gradient
optimizer behavior.
If one custom backward contributes the same key repeatedly, those contributions
are combined in FP32 before D2H; a single contribution keeps its produced dtype.

The CPU DP lane has a separate issue sequence and communication worker from GPU
PP. Its collectives do not occupy the CUDA COMM stream or the CPU worker pool
performing accumulation. This permits CPU reductions to overlap remaining
backward/PP work when dependencies and configured resource limits permit.
`max_in_flight` bounds ordinary tasks; CPU communication has one additional
independent in-flight slot so waiting for remote contributors cannot occupy all
backward/PP progress slots. Explicit resource capacities still apply across
both domains.
Global finite checking, clipping, version acceptance and old-reader retirement
remain real dependencies. A small global in-flight limit or a restrictive
explicit `SchedulingPolicy` can still serialize work; no measured overlap or
throughput guarantee is implied.

With CPU gradients, CPU master weights and CPU optimizer state, AdamW computes
its update on CPU. Muon updates FP32 momentum
and constructs its normalized input on CPU, transfers that input in the explicit
`orthogonal_dtype`, runs Newton–Schulz on GPU, and returns the direction for the
FP32 master update. Nesterov transfers the combined direction, not raw momentum.
This does not change the configured algorithm precision or make BF16 gradient
reduction implicit. Other owner placement combinations stage the required
gradient/state into the update path and commit to the declared authoritative
locations. Device accumulation defaults to device reduction. Gradient storage
precision does not implicitly change the configured optimizer-state dtype or
Muon `orthogonal_dtype`.

Updated compute-precision weights are published between CPU representatives and
exposed through the shared backing. Streamed weights are then prefetched as
needed; resident weights refresh their fixed GPU allocations. The publication
must wait for every local old-version reader before modifying shared backing.
Pinned weight staging remains necessary for asynchronous H2D: shared CPU mapping
is not itself a promise of pinned or zero-copy transport.

CPU gradient placement currently requires planned storage for distributed use.
Distributed device master weights, device optimizer state or BF16 gradients
also require an explicit shared bucket layout; incremental registrations are
supported for these choices only without a communicator. Plan and certify the
same component placements and collective dtypes across participating ranks.
`from_plan(..., communicator=...)` configures the CPU data groups during setup;
the preflight control group remains a distinct caller-owned world Gloo group.
After draining execution, close the store's shared arenas before closing its
process groups with `store.close()` followed by `groups.close()`. Do not close
arenas while external tensor views still exist.

Restoring a store with a CPU hierarchy is collective across all world ranks:
local checkpoint validation is exchanged first, each shared backing is written
once per replica-group/accumulation-group intersection, and gradient epochs are reset before
any rank resumes training.
Recreate the engine at the restored version, as for the device-gradient path.

Metadata/policy regressions can run without PyTorch. CUDA/NCCL numerical
equivalence, BF16 convergence, transfer overlap and actual peak memory require
validation in an existing suitable training environment; declarations and plan
checks do not establish those results.
