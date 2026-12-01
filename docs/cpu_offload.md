# CPU gradient accumulation and hierarchical DP

Each block declares a list of offloaded components before bucket planning or
tensor allocation. The five component names describe distinct roles:

| Component | Meaning |
| --- | --- |
| `master_weight` | Authoritative FP32 optimizer weight, allocated only on its owner. |
| `master_grad` | Persistent FP32 gradient accumulator used for reduction and updates. |
| `weight` | Compute-precision weights, streamed from CPU backing when selected. |
| `grad` | Each backward's produced weight-gradient contribution, transferred through a bounded CPU receive window when selected. |
| `optim_state` | Authoritative optimizer state, allocated only on its owner. |

A list is the complete requested selection, not an addition to implicit
offloading. There are two one-way dependency rules: `weight` requires
`master_weight`, and `grad` requires `master_grad`. Violations raise
`ValueError`. The reverse implications do not apply: selecting a master does
not logically require offloading its compute-precision counterpart.

Current execution additionally requires `master_weight` and `optim_state` in
every explicit list because their device-resident paths are not implemented.
The implemented CPU gradient path transfers each backward contribution and
accumulates it into a CPU FP32 buffer, so its supported selection includes both
`grad` and `master_grad`. Selecting only `master_grad` is a valid dependency
configuration, but that runtime path is not implemented. Logically valid but
unimplemented placements raise `NotImplementedError` before allocation.

Omitted blocks use `default=["master_weight", "optim_state"]` unless a different
supported default is supplied. An explicit empty list requests no offloading
and is therefore unsupported today; required components are never silently
inserted. Mode strings such as `"none"` and `"both"` are no longer accepted.
Lists are order-independent, while duplicate or unknown component names are
rejected. A typed `OffloadPolicy` with keyword arguments is also accepted.

Compute-weight streaming remains independent of the coupled gradient path.
Activation `recompute`/`retain` remains a separate policy. Shared aliases must
have one canonical parameter key, and every block using that key must resolve
to the same complete offload policy, including uses relying on the default.

`get_offload_registry()` exposes these five choices through the existing
`OptionSpec`/`EffectSpec` configuration API, including scope, change timing,
defaults, supported combinations and numerical/memory/performance effects.
`OffloadPolicy` consumes the same defaults and constraints. This is an init-time
tuning space: changing placement requires rebuilding storage and the engine,
not mutating a running step. See [registered offload controls](public_interfaces.md#per-block-offload-controls).

Both CPU and device master-gradient buffers are FP32. CPU placement is not
automatically a higher-precision accumulator: each contribution retains the
precision in which backward produced it, and CPU offload does not add FP64 or
compensated summation. Supported offload choices are grouped as mathematically
equivalent updates (`update_semantics=unchanged`) when the configured formulas,
dtypes and lifecycle conditions hold. Accumulation/reduction grouping and
CPU/device optimizer arithmetic can still produce different rounding, recorded
separately as numerical changes and unknown reproducibility. Paired CPU gradient
offload returns an `offload_rounding_difference` validation warning and emits a
Python `RuntimeWarning` on policy construction; it remains a supported choice.
This is not a claim of accuracy improvement or degradation. Unsupported
placements retain their errors. Floating-point association and CPU/GPU
differences are also described in [PyTorch's numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html).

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
    {
        "block0": ["master_weight", "optim_state"],
        "block1": ["master_weight", "optim_state", "weight"],
        "block2": ["master_weight", "optim_state", "master_grad", "grad"],
        "block3": ["master_weight", "optim_state", "master_grad", "weight", "grad"],
    },
)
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

These four lists cover the currently implemented combinations. They preserve
the previous runtime paths while making CPU master-weight and optimizer-state
placement explicit. Selecting `master_weight` or `optim_state` changes neither
bucket ownership nor ZeRO sharding; only designated owners retain those values.
At the lower metadata layer, `gradient_residency` describes the persistent
`master_grad` placement and selects the matching contribution-transfer path.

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
once per replica-group/accumulation-group intersection, and gradient epochs are reset before
any rank resumes training.
Recreate the engine at the restored version, as for the device-gradient path.

These paths and the accompanying regression definitions received source-only
static checks in this environment. No dependencies were installed and no tensor,
distributed, optimizer, training or test workload was executed.
