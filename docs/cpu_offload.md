# CPU gradient accumulation and hierarchical DP

Weight streaming and gradient placement are independent init-time choices. A
block can use `none`, `weight`, `grad` or `both`; activation `recompute`/`retain`
remains a separate policy. Shared aliases must have one canonical parameter key,
and every block using that key must resolve to the same offload policy.

The following is an integration snippet, not an executed example. The caller
has initialized `torch.distributed`, selected the local CUDA device, and supplied
`rank` and `initial_cpu_values` from its model adapter. All world ranks call
process-group and shared-storage setup in the same order.

```python
from tierweave.core import ParameterLayoutSpec, ParallelMesh
from tierweave.planning import plan_bucket_layout
from tierweave.runtime import Communicator, ProcessGroups
from tierweave.training import (
    EngineConfig, OptimizerConfig, ParameterSpec, ParameterStore, apply_block_offload,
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
layout_specs, store_specs = apply_block_offload(
    layout_specs, store_specs, block_parameters,
    {"block0": "none", "block1": "weight", "block2": "grad", "block3": "both"},
)
layout = plan_bucket_layout(
    layout_specs, mesh.groups(),
    rank_stages={r: mesh.coordinates(r)[1] for r in range(mesh.world_size)},
    rank_hosts=mesh.rank_hosts,
    bucket_target_bytes=8 * 1024 * 1024,
)
store = ParameterStore.from_plan(
    layout, store_specs, initial_cpu_values,
    rank=rank, device="cuda", communicator=communicator,
)
config = EngineConfig(prefetch_depth=2, grad_transfer_window=2, optimizer_window=2)
# Pass config, the same communicator, layout order and model invocations to the engine.
```

`rank_hosts` is physical topology, not another parallelism axis. A CPU-gradient
bucket's logical replica group is intersected with each host. Each host has one
FP32 partial-sum arena and a local representative; representatives reduce to
the existing global bucket owner. The owner alone retains master weights and
optimizer state. A singleton local intersection needs no local gradient
collective; a single-host replica group needs no cross-host gradient transfer.
Dense and expert groups use this same rule. EP token exchanges and PP activation
messages retain their module/pipeline contracts.

The runtime allocates shared CPU arenas through an explicit file-backed `mmap`,
with local process/thread write exclusion. The shared arena is **not pinned**.
Independent rank processes do not each allocate a full persistent copy of these
gradient/backing arenas. Compatible buckets remain contiguous within their
shared arena; parameter views retain their planned offsets.

Each GPU receives a bounded set of private pinned D2H slots. Backward gradients
are copied in their produced compute dtype or FP32, then accumulated directly
into the shared FP32 view after DMA completion. The GPU source can retire after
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

For CPU gradients, AdamW computes its update on CPU. Muon updates FP32 momentum
and constructs its normalized input on CPU, transfers that input in the explicit
`orthogonal_dtype`, runs Newton–Schulz on GPU, and returns the direction for the
FP32 master update. Nesterov transfers the combined direction, not raw momentum.
This does not change the configured algorithm precision or make BF16 gradient
reduction implicit. Device-gradient buckets retain their existing device
reduction and optimizer path.

Updated compute-precision weights are published between CPU representatives and
exposed through the shared backing. Streamed weights are then prefetched as
needed; resident weights refresh their fixed GPU allocations. The publication
must wait for every local old-version reader before modifying shared backing.
Pinned weight staging remains necessary for asynchronous H2D: shared CPU mapping
is not itself a promise of pinned or zero-copy transport.

CPU gradient placement currently requires planned storage for distributed use.
`from_plan(..., communicator=...)` configures the CPU data groups during setup;
the preflight control group remains a distinct caller-owned world Gloo group.
After draining execution, close the store's shared arenas before closing its
process groups with `store.close()` followed by `groups.close()`. Do not close
arenas while external tensor views still exist.

Restoring a store with a CPU hierarchy is collective across all world ranks:
local checkpoint validation is exchanged first, each shared backing is written
once per host, and gradient epochs are reset before any rank resumes training.
Recreate the engine at the restored version, as for the device-gradient path.

These paths and the accompanying regression definitions received source-only
static checks in this environment. No dependencies were installed and no tensor,
distributed, optimizer, training or test workload was executed.
