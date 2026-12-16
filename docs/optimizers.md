# Optimizer algorithms and execution phases

`training.Optimizer` owns the common numerical lifecycle. `AdamWOptimizer` and
`MuonOptimizer` implement their mathematical phases. The framework owns parameter
placement, complete-unit owners, communication, temporary leases, acceptance of global
gradient statistics, and versioned publication.

Navigation: [contracts](#contracts-and-common-logic), [TP task execution](#tp-task-execution),
[name selection](#select-optimizers-by-logical-name),
[runtime hyperparameters](#runtime-hyperparameters),
[Muon matrix batching](#muon-matrix-batching),
[optional compilation](#optional-optimizer-computation-compilation),
[independent matrix units](#independent-matrix-units-and-per-head-muon),
[placement](#placement-and-offload), [extensions](#adding-an-algorithm),
[checkpoint and verification](#algorithm-api-and-verification).

| Algorithm | Declared phases |
| --- | --- |
| AdamW | Elementwise moments → elementwise bias-corrected direction |
| Muon | Elementwise momentum/Nesterov → normalization reduction → Newton–Schulz matrix products → elementwise shape scaling |

In [adamw.py](../tierweave/training/optimizers/adamw.py), `adamw_moments`
returns the two candidate moments and `adamw_direction` computes the direction
from them using the parameter's update count. In
[muon.py](../tierweave/training/optimizers/muon.py), `muon_orthogonalize`
applies Newton–Schulz iterations to the last two dimensions of a normalized
matrix or batch of matrices. Eager and compiled phases call the same functions.

Phase kind describes data dependencies, not the required device. Matrix parameters
can use AdamW; matrix phases can support CPU and CUDA. Muon preserves the final two
matrix dimensions with independent batch dimensions such as `[experts, out, in]`.
Each optimizer call consumes its complete logical matrix or matrix batch.
Explicit TP tasks reconstruct that unit when it spans storage shards. Parameter-to-algorithm
selection remains an application/adapter decision.

For local comparisons, see the [built-in optimizer workloads](../tierweave/training/optimizers/README.md#built-in-comparisons).
The [benchmark guide](benchmarking.md#compare-local-optimizer-calculations)
distinguishes direction calculations, private CPU writes and store-level updates.

## Contracts and common logic

`training.OptimizerPhaseSpec` declares name, kind, input/output dtype, supported devices
and state access. `OptimizerStateSpec` declares state name, shape and dtype.
`OptimizerPlan` freezes those declarations with a versioned recipe, complete
parameter shape, optional CPU offload boundary and workspace estimate.
`workspace_bytes=None` means unknown; profiles or reserves must cover temporaries.

The base provides configuration/shape validation, state allocation and initialization,
FP32 gradient scaling, ordered phase execution with payload checks, and default FP32
master application with decoupled decay and learning rate. `initialize_state_` fills
either allocated tensors or preallocated arena views; its default is zero initialization.
`prepare`, `finish` and full `update_direction` execute intervals of the same phases.

Algorithms implement `state_specs`, `phases` and `execute_phase`. Each phase returns a
payload and state replacements without mutating gradients or authoritative state.
Inputs and outputs must stay on the phase's input device, including its device
index; the runner checks this without synchronizing tensor data. Device transfers
belong to the framework's explicit tasks.
A read-only Python mapping cannot prevent in-place tensor mutation: honoring this
contract remains the implementation's responsibility. Initialization and master-update
hooks can be overridden. Framework ownership, acceptance, reader and version checks
precede master application.

Phase dtype describes tensor storage, not a guarantee of backend GEMM accumulation.
The versioned recipe identifies internal numerical behavior. Global norm remains the
owner-deduplicated FP32 reduction; its coefficient is applied in optimizer FP32 math
without writing clipped values back to BF16 gradients.

The default owner is unique across the full parameter replica group. Optional
[optimizer sharding scope](optimizer_sharding.md) assigns one complete state
copy to an owner in each subgroup. Those owners consume the same full-replica
gradient and execute the same algorithm, recipe and optimizer step. The
canonical owner alone contributes that logical parameter's norm term. State
copies consume additional memory and optimizer work; they do not change Muon's
matrix dimensions or introduce optimizer-internal collectives.

## Select optimizers by logical name

Resolve a complete, pre-partition inventory with the
[optimizer policy](../tierweave/training/policy/README.md#resolve-optimizer-names).
The caller supplies the model recipe. This example keeps the router on
AdamW and applies Muon to a same-shaped expert matrix.

```python
from tierweave.training import (
    LogicalParameter, OptimizerChoice, OptimizerConfig, RuntimeOptimizerConfig,
    resolve_optimizer_policy,
)

parameters = [
    LogicalParameter("blocks.0.mlp.router.weight", (16, 4)),
    LogicalParameter("blocks.0.mlp.experts.0.up.weight", (16, 4)),
    LogicalParameter("embedding.token.weight", (128, 4), aliases=("head.projection.weight",)),
]
adam = OptimizerChoice(OptimizerConfig(kind="adamw", lr=0.001))
expert = OptimizerChoice(RuntimeOptimizerConfig(kind="muon", bindings={"lr": "expert.lr"}))
policy = resolve_optimizer_policy(
    parameters, {"blocks.*.mlp.experts.*.up.weight": expert}, default=adam,
)
report = policy.to_dict()
```

Use the canonical assignment's `optimizer` in each corresponding local
`ParameterSpec`. Bind `expert.lr` as a float in the step behavior below.
For explicit optimizer tasks, pass the same config and any `unit_layout`
under the global key to the [task planner](#tp-task-execution). Keep direct
updates out of its managed-unit map. A shared tensor has one assignment
even when separate invocations use different aliases.

Name matching is a setup operation. Changing algorithms can change moment
fields, workspaces and communication. Rebuild and validate the plan and
checkpoint compatibility before using a different recipe. For a rate change
within a fixed binding, supply a new value at step admission. See the
[nanoGPT configuration](../examples/training/configs/README.md#optimizer-rules-and-learning-rate-groups)
for an ordered JSON recipe with independent schedules.

## Runtime hyperparameters

Task plans freeze mathematical units, state/phase schemas, placement and
communication. Numerical hyperparameters can vary on every step. Use
`RuntimeOptimizerConfig` to bind fields to named `StepBehavior` controls:

```python
from tierweave.training import RuntimeOptimizerConfig, StepBehavior, StepField

muon = RuntimeOptimizerConfig(
    kind="muon", lr=0.02, momentum=0.95,
    bindings={"lr": "muon.lr", "momentum": "muon.momentum", "ns_steps": "muon.ns_steps"},
)
behavior = StepBehavior(runtime={
    "muon.lr": StepField("float", 0.02),
    "muon.momentum": StepField("float", 0.95),
    "muon.ns_steps": StepField("int", 5),
})
# Use the same muon config in ParameterSpec and optimizer task planning.
# Construct TrainingEngine(..., behavior=behavior), then supply the schedule:
engine.train_step(batches, loss_fn, controls={
    "muon.lr": lr_for_step, "muon.momentum": 0.9, "muon.ns_steps": 4,
})
```

Muon supports `lr`, `weight_decay`, `momentum`, `nesterov`, `ns_steps` and `eps`.
AdamW supports `lr`, `weight_decay`, `beta1`, `beta2` and `eps`. Different
parameter groups can bind separate control names; shared names apply one schedule
to multiple groups. Unbound fields retain their configured values. A field's
control must be declared in each selected phase, including no-update phases.
Omitting a control uses its `StepField` default, not the previous step's value.
For changing AdamW betas, the existing formula uses the current beta raised to
the update count; it does not accumulate products of past betas.

Admission validates types, ranges and unchanged mathematics before training
actions. The per-step immutable snapshot supplies both the task compute host and
the parameter owner's master update, including hosts with no local parameter
entry and CPU/device split execution. All ranks agree on controls via the existing
control protocol. Changing their values reuses the graph and task plan; control
bindings themselves remain structural. `lr=0` still updates moments and optimizer
counters. Use `StepBehavior(update_parameters=False)` to skip updates entirely.

The algorithm kind, orthogonalization dtype, matrix boundaries, state shapes and
phase contracts remain structural. Custom algorithms opt in through
`Optimizer.runtime_fields` and must preserve these contracts and workspace bounds
for every supported value. Plain `OptimizerConfig` remains valid for constant
settings; directly replacing the baseline of an existing distributed task still
requires rebuilding its plan.
When invoking numerical algorithm methods directly outside an engine, pass
`resolve_optimizer_config(config, step_context)` explicitly; plan construction
and state allocation use the baseline declaration.

Checkpoints preserve the baseline configuration, bindings and optimizer state.
The caller saves scheduler state (or its deterministic recipe and step index)
and supplies the next step's controls after restoring. The nanoGPT recipe does
this for warmup/cosine schedules with both AdamW and Muon.

## Muon matrix batching

`ParameterStore` and `ParameterStore.from_plan` accept
`optimizer_matrix_batch_bytes`. A positive budget lets eager and compiled Muon process
compatible matrices together inside one ready optimizer bucket or on one
host rank inside one ready TP optimizer microgroup. Matrices
separated by other built-in calculations can share a batch when the input
and candidate buffer ranges allow the writes to move earlier. The store
receives each candidate in the original parameter order.
The default of zero keeps the existing per-parameter matrix operations. Admission charges 64
bytes per input element for packing and FP32 temporaries. For example, two
2048×2048 matrices require a budget of at least 512 MiB. The budget applies
to the explicit tensor workspace of each batched calculation. Native GEMM workspace,
other live calculations and allocator overhead also contribute to device peak
memory.

The fast path uses FP32 orthogonalization at full matmul precision. BF16
gradients can still enter through the usual FP32 gradient scaling.
The matrices must have the same shape, dtype, physical compute device (including index),
effective optimizer configuration and update count. Muon stacks them along a
new leading dimension and normalizes and orthogonalizes each independently.
The Newton–Schulz products use PyTorch batched matmul over the last two
dimensions, so each batch member forms its own Gram matrix.
Each parameter's candidate buffers receive its direction and momentum.
The storage owner still controls acceptance, updates and publication. Matmul
kernels can round differently when given a batch.

CPU-offloaded Muon may batch the continuation of an ordinary bucket on its
compute device after H2D. In a managed TP microgroup the graph first stages
complete local units or gathers shards and assembles complete gradients on
the assigned rank. The store stages the required optimizer state on that
device and can then batch matching tasks. Head-wise Muon preserves both
the task and head dimensions. Each task owns its candidate until the planned
copy and commit. Replicated optimizer states (including multiple HSDP
copies) keep their coordinated calculation on each owner. Custom optimizer
callbacks retain their own calculation and ordering. The [completed-step benchmark](runtime_profiling.md#optimizer-step-comparisons)
compares scheduling and matrix batching independently.

## Optional optimizer computation compilation

AdamW and Muon can compile their mathematical phases with `torch.compile`.
Enable this when constructing the store; the default `None` keeps eager math:

```python
store = ParameterStore.from_plan(
    layout, parameter_specs, initial_values, device=device,
    optimizer_compile_options={},  # Inductor, fullgraph=True
    optimizer_matrix_batch_bytes=16 << 20,
)
# The direct ParameterStore constructor accepts the same keyword.
```

The nanoGPT training example exposes `--compile-optimizer` and
`--optimizer-compile-backend`, independently of block computation compilation.
Preparation is lazy at the first use of each calculation region; warm it up
before measuring steady-state performance. A requested unsupported capture
reports an error rather than silently switching the whole region to eager.

For an ordinary bucket or one host's TP microgroup, the store checks the live
batching conditions before selecting a compiled calculation. Each admitted
chunk executes its stacked Newton–Schulz products in a compiled call. Separate
calls bound the lifetime of packed temporaries when the matrices require more
than one chunk. A bucket without a match keeps its grouped phase calculation.
A TP microgroup without a match uses the compiled calculation of each hosted task.
For CPU-resident TP state, the store checks the source layout and the resolved
settings before upload. A miss stages and computes each task in its original order.
CPU preparation and device continuation have separate compilation boundaries.

Current gradients, optimizer state, clipping coefficient, update count and
floating hyperparameters are inputs. Numeric host controls use fresh scalar
tensors, allowing value changes without specializing on each training step.
Static choices such as Muon's Nesterov branch, Newton–Schulz iteration count and
orthogonalization dtype select a new specialization. Compiler guards also cover
tensor layouts. Custom algorithms must explicitly opt in with
`compile_dynamic_fields`; custom lifecycle overrides are not bypassed.

Compilation writes directions and next-state candidates, using existing candidate
buffers where available. Acceptance, reader/version checks, authoritative master
and state commits, transfers and weight publication remain outside the compiled
calculation. Candidate outputs cannot overlap input gradients or optimizer state.
Prepared descriptions retain no step tensors or leases. The store keeps one cache
entry per declared boundary/mode and clears it on close; external compiler caches and
kernel workspaces remain backend costs rather than a known zero-byte allocation.

The shared runtime helper disables Inductor CUDA graphs and parameter freezing.
Inductor selects the kernels for each region. Matrix products and reductions
can use separate launches. Numerical
and compilation tests are recorded in the [validation log](validation.md).

### Replicated optimizer calculations

`ParameterStore.from_plan` admits fixed compilation choices for optimizer regions
that update duplicate state: complete DDP copies and corresponding HSDP shards.
Managed optimizer tasks use their declared `replica_key`, so different TP
regions or independent matrix batches are not mistaken for replicas. Regions
with a single owner keep their ordinary compilation configuration.

Replicated regions require full-graph, static-shape capture through `inductor`,
`eager` or `aot_eager`; custom compiler backends and conflicting native options
are rejected during coordinated setup. The Inductor profile disables measured
autotuning, benchmark-based fusion and padding choices, and fixes the supported
floating-point contraction settings. This is local to the optimizer calculation:
it does not change global Torch settings or model compilation. Sources use this
same profile, so this path compiles and validates without timing-based tuning.
Training selects the profile; [runtime's native compilation backend](../tierweave/runtime/backends/compilation.py)
implements its options and exports the selected calculation without imposing a
profile on other callers.

Compilation sources come from one nonduplicated copy of the optimizer layout.
For ordinary buckets, select the first subgroup by its ordered rank membership,
then use that subgroup's declared owner for the bucket. With HSDP subgroups
`(0, 3)` and `(1, 2)`, sources belong to `(0, 3)`; selecting the minimum rank of
each corresponding-owner set independently would incorrectly mix source copies.
Managed tasks select by copy index and group membership within each `replica_key`.

Before the first updating step executes its task graph, the engine calls
`store.prepare_optimizer_artifacts(step_context)` to coordinate preparation.
Each source compiles the declared pure calculation through
native [`torch.compile(...).aot_compile`](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_aot_compile.html),
serializes it, and distributes bytes over
the existing CPU setup communicator. All corresponding owners load the same
artifact, including the source. Independent deterministic scratch inputs verify
the loaded guards, output schema, finiteness and replica equality before any
prepared entry is installed. This is not a proof for every possible input or
external kernel. Persistent gradients, masters, optimizer states, counters and
publication versions are not used as writable warmup storage.

Native `torch.compiler.load_compiled_function` and
`torch.compiler.config.compile_on_one_rank` are required. The latter keeps local
accelerator ordinals out of the shared calculation identity. Unsupported
installations fail coordinated admission; shared cache dumps or independent
follower compilation are not substitutes for an executable owner artifact.

Existing setup exchanges compare normalized compilation options, native compute
environment and persistent tensor geometry between corresponding state owners.
Mixing compiled and uncompiled updates for the same replica is rejected. Separate
HSDP shards can use different implementations. Treat native precision settings
and compiler configuration as fixed after setup; rebuild the store to change
them. Normal updates do not exchange compilation metadata or scan replica groups.
Bound static controls such as Muon iteration count trigger coordinated preparation
before executing a changed calculation; floating controls and optimizer steps
remain fresh inputs to an installed artifact. A guard miss during execution is
an error, never permission for a follower to retrace or retune on its own.

Preparation uses at most one bucket/task's independent sample buffers at a time,
reusing runtime typed allocation recipes to preserve packed storage relationships.
Compiler workspaces and native code caches remain external allocations. Received
bytes and samples are released after installation; the store retains one prepared
call per boundary/mode. No extra per-step state synchronization is introduced.

Fixed compiler choices do not certify every external kernel as deterministic,
and compiled results need not match eager results bit for bit. An explicit
diagnostic verifies actual committed values:

```python
# All participating ranks call after train_step has completed.
store.check_replicas()
```

The diagnostic requires drained execution, captures independent CPU snapshots
and compares computation weights, masters, optimizer state and epochs. It may
perform device-to-host copies and control communication, so callers choose its
cadence; it is absent from the default training step. It neither overwrites
replicas nor inherits the checkpoint adapter's independent
[`replica_validation` policy](checkpointing.md). There is no periodic state
synchronization. A detected divergence remains a computation/state issue even
when checkpoint numerical validation is explicitly disabled.

## TP task execution

The common task path follows the host-task abstraction in
[Canzona section 4](https://arxiv.org/pdf/2602.06079#page=5). The numerical
optimizer still receives a complete gradient and its state; it contains no TP
collectives. Static planning assigns each task a compute host, allocates its full
state there, and groups tasks into bounded microgroups. Each communication group
uses two fused All-to-All exchanges: gradient shards to task hosts, then update
shards back to local master owners. Parameter values and optimizer states are
not exchanged across TP during an update.

Prepare declarations before allocating the store:

```python
from tierweave.training.adapters import collect_optimizer_parameter_shards
from tierweave.training import OptimizerConfig
from tierweave.training.planning import plan_bucket_layout

local_bindings = collect_optimizer_parameter_shards(model, parameter_names)
# Exchange these immutable records over the existing setup/control group.
all_bindings = tuple(binding for packet in bindings_from_all_ranks for binding in packet)
muon = OptimizerConfig(kind="muon", lr=0.02)
plan = plan_bucket_layout(
    global_parameter_descriptions, groups, rank_stages=rank_stages,
    optimizer_parameter_shards=all_bindings,
    optimizer_configs={"attention.qkv.weight": muon, "attention.projection.weight": muon},
    optimizer_group_bytes=256 << 20,
)
```

The config keys are original logical model paths; `parameter_names` supplies
the distinct local storage keys. Their spelling never implies a shard axis or
TP rank. Every actual replica supplies its declaration. The planner checks exact
global coverage, including disjoint QKV intervals, and derives transport sources
from the actual DP optimizer owners. It selects a registered group covering those
owners, which can differ from the model's forward TP group. Add the layout's
`optimizer_groups` to the process-group registry before native setup as usual.

`plan.optimizer_plan` contains immutable tasks, host assignments, microgroups,
rank-local splits/offsets, full math schemas and original shard declarations.
Selected local entries retain their master shards but no shard optimizer state.
Only task hosts allocate full state in `store.optimizer_unit_states`. Explicit
optimizer subgroups retain one full task-state copy per subgroup copy. Persistent
state limits include these tensors, with their actual shapes and CPU/device location.

Device-gradient DP reductions can start after each bucket's last contribution
and overlap later backward work. Managed TP optimizer groups start after all
rank-local bucket reductions, optimizer prerequisites and any global clipping
or finite check. The graph admits at most `optimizer_window` microgroups.
Within a window, a following gather can overlap the current group's math.
Each group's math waits for its gather, and its output copy waits for its
scatter. For each microgroup, a rank schedules `device_apply` if it owns a
device master shard to update or hosts optimizer state to commit on device.
Otherwise its CPU `retire` task waits directly for the output copy, reader
releases and commit dependencies. The optimizer compute lane can then start
the next ready group's math while the previous group's output is copied.
CPU-resident task state is staged on the optimizer compute lane before use.
Actual overlap depends on queue availability, backend and hardware.
Transport buffers and next-state candidates retire before reusing a window slot.
Host transfer slots and known device payload are budgeted; kernel workspace remains
explicitly unknown when the algorithm supplies no estimate. CPU-gradient/device-master
publication mirrors have a longer, separately budgeted lifetime through publication.
`optimizer_group_bytes` defaults to 256 MiB and targets the FP32 gradient
payload per microgroup. An indivisible oversized task forms its own group.
A larger target can reduce collective count, increase transfer and candidate
storage per live group, and leave fewer groups to pipeline. Eager and compiled
calculations use a separate `optimizer_matrix_batch_bytes` workspace limit.

The execution machinery also supports registered algorithms with independently
shaped FP32 state tensors. `initial_state_for_shape(shape, config, device=...)`
initializes host state without reading weights. Its default zero initializer is
available only when the old `initialize_state_` hook is unchanged; custom
weight-dependent initializers must explicitly provide the new initialization
contract. Unmanaged legacy arena updates still require same-shape state.

At the low-level planning API, omitting `optimizer_unit_layouts` keeps complete
declared global parameters, including matrix batches. The planner does not infer
heads or gates from parameter names or shapes. Model-aware callers select smaller
matrices through explicit layouts, as described below.
Task configuration, host assignment and shard layout are fixed for the store;
changing them requires rebuilding the plan and storage. The implementation does
not distribute the internal NS/SVD operations of a single task across ranks.
CPU/Gloo correctness and graph certification do not establish CUDA/NCCL overlap
or NVIDIA GPU throughput; measure those on the target hardware.

## Independent matrix units and per-head Muon

`OptimizerUnitLayout(axis, block_size)` declares equal-width independent matrices
inside a canonical 2D parameter. It is an optimizer policy, separate from physical
parameter layout and TP partitioning. Its block size stays fixed as TP changes.
The attention training example defaults to per-head Muon for QKV and O. Per-head
Muon changes the algorithm and is not claimed equivalent to applying Muon once
to a fused projection matrix.

For attention with hidden width `H` and head dimension `d`, use these policies:

| Parameter | Unit layout | Matrix consumed by each independent update |
| --- | --- | --- |
| Q, K, V, or canonical fused QKV | `OptimizerUnitLayout(0, d)` | `[d, H]` |
| Output projection O | `OptimizerUnitLayout(1, d)` | `[H, d]` |

The planner batches complete local units in a leading dimension. Momentum,
normalization, Newton–Schulz iterations and aspect-ratio scaling operate on each
matrix independently. Heads are not concatenated into a larger update matrix;
the implementation invokes the optimizer once per tensor batch, without a Python
loop launching math separately for each head. In particular, O's shape scaling
uses `[H, d]`, not the whole projection shape.

```python
from tierweave.training.optimizers import OptimizerUnitLayout

# Include explicit complete declarations so TP=1 uses the same unit policy.
local_bindings = collect_optimizer_parameter_shards(
    model, parameter_names, include_complete=True,
)
# Exchange declarations as in the TP task setup above, then:
plan = plan_bucket_layout(
    global_parameter_descriptions, groups,
    optimizer_parameter_shards=all_bindings,
    optimizer_configs={"attention.qkv.weight": muon, "attention.projection.weight": muon},
    optimizer_unit_layouts={
        "attention.qkv.weight": OptimizerUnitLayout(axis=0, block_size=head_dim),
        "attention.projection.weight": OptimizerUnitLayout(axis=1, block_size=head_dim),
    },
)
```

Layout keys are a subset of `optimizer_configs`; omitted keys keep their complete
parameter policy. The collector reads declared shard coordinates and does not infer
heads from names or shapes. A full unit is local only if the shard contains the
whole parameter, or its axis matches the unit axis and every interval boundary
aligns with the block size. This also handles disjoint fused-QKV intervals.

When all shards contain complete units, each local batch and its state stay on the
actual DP optimizer owner. Its graph has no optimizer gather/scatter or transport
buffers. Otherwise the existing task path assembles the complete parameter gradient,
applies the same independent-unit math, and returns directions to shard owners.
Changing TP never silently changes the unit dimensions. Model TP/SP communication,
DP/HSDP gradient reduction, finite checks, global clipping and publication remain.

Local and communicating batches share the bounded optimizer window. Persistent
state, candidate state, gradient/direction buffers, offload leases and a conservative
FP32 layout-conversion buffer are budgeted; local batches omit transport buffers.
Local batches cannot migrate to a different host to satisfy a memory limit.
HSDP fingerprints compare corresponding canonical unit regions across state copies,
rather than comparing different TP head batches. Layouts are part of checkpoint
signatures; changing units or topology requires an explicit conversion/rebuild.

Algorithms must declare `supports_independent_matrix_batches = True` before they
can use this policy. That promises independence across leading dimensions for all
phases, states and normalization. Muon and AdamW declare it; custom optimizers default
to false. The current layout contract supports fixed-size row/column blocks in 2D
parameters; arbitrary indexed or heterogeneous units require a further contract.

Both native and official PyTorch TP backends use the same canonical unit policy.

## Placement and offload

`cpu_offload_boundary` explicitly identifies a state-free continuation. With CPU
gradients, master and optimizer state, preceding phases run on CPU; the continuation
uses bounded H2D → optimizer computation → D2H tasks on the selected compute device.
Muon chooses the boundary after momentum and normalization, so only its normalized
matrix and FP32 result cross it. AdamW has no continuation and completes this path on CPU.

Ordinary eager AdamW updates a CPU master and its two CPU moments together with
PyTorch's fused CPU AdamW kernel. CPU-gradient buckets use their reduced gradients
in place. With device accumulation and the default reduction policy, device collectives run first.
Once its final reduction (including owner-copy synchronization) and transfer slot
are ready, each optimizer owner can download its AdamW gradients in their storage
dtype. A read-only download can overlap the global finite/norm check. In a mixed
bucket of independent built-in updates, CPU AdamW can run alongside the sibling's
device calculation and transfers. Publication waits for both commits. A custom
callback, custom optimizer controls or overlapping storage keeps the sibling
ahead of the download. Replacing a master or moment at a drained boundary also
updates this decision on the next step. On global gradient rejection, a failed
backend with outstanding owner transfers must drain before their slots can be
reused. The CPU AdamW task
waits for the download, optimizer phase, gradient acceptance and old-weight readers.
It converts the gradients to FP32, applies the accepted coefficient and updates the FP32 master
and moments. Keys with the same effective optimizer controls share a native call.
With explicit CPU reduction, each rank transfers its accumulated bucket once.
The owner consumes the reduced CPU view directly for statistics and AdamW;
ordinary Muon uses its CPU preparation and device orthogonalization. Managed TP
tasks pack the owner's reduced view into the existing gather. The update uses
the original publication order and compute-weight placement in both routes.
For this policy, `store.gradient(key)` exposes the local device accumulator
and `store.optimizer_gradient(key)` exposes the owner's reduced result after
reduction. See [gradient placement](cpu_offload.md).

A mixed gradient bucket keeps its reduction and publication. With CPU gradients,
master and state, the eager optimizer groups ordinary AdamW and Muon parameters
independently. Work can span gradient buckets within the same stage, replica group
and set of owners. `optimizer_group_bytes` bounds the FP32 gradient payload per work
bucket, allowing a single larger parameter. AdamW uses the existing owner views.
Muon packs its normalized inputs and returned directions into bounded staging slots.
If the requested Muon bucket exceeds the rank's pinned staging budget, the planner
reduces its size down to whole matrices and keeps the AdamW target. If independent
Muon and custom optimizer windows still exceed the budget, the planner tests
the original per-gradient-bucket update and shared transfer window.
Once gradients and the clipping coefficient are ready, Muon's transfers and device
calculation can overlap CPU AdamW. Each publication waits for the updates to all
its members and the existing reader and communication fences. An interleaved
collective schedule can split work further to keep earlier publications ready.
Buckets containing a custom optimizer keep their declared calculation order.
If the transform slots would exceed the pinned-memory budget, the planner
reduces Muon work size while keeping AdamW groups intact. When separate
windows for an extension and built-in Muon still do not fit, the two paths
share the original per-gradient-bucket update window.
Explicit optimizer compilation keeps the existing compiled math and replicated
artifact protocol. An unavailable CPU kernel uses the FP32 phase implementation
on CPU. A device master with CPU state keeps its component-update path.
Device-reduced Muon and device-component paths run their phase sequence on the
compute device with the corresponding state/component transfers.
A matrix phase or a state named `momentum` alone never requests a device continuation.

`optimizer_transform_in/out` slots count only parameters needing a continuation,
separately by dtype, and share bounded windows across buckets. Device storage is leased
only in the optimizer phase and released after use. Clipping dependencies,
declared state-copy ownership, PP/DP/VPP certification, reader retirement and
version fences remain framework responsibilities. Each declared state copy is
updated once. No optimizer phase may hide collectives.

Semantic phases execute inside existing optimizer tasks; declaring a phase does not
create a separate executor task or promise a fused CUDA kernel.

## Adding an algorithm

Register a stateless implementation during setup on every participating rank.
Registration cannot replace an existing identifier. This minimal example uses the
common gradient scaling and master update:

```python
from tierweave.training.optimizers.contracts import OptimizerPhaseSpec
from tierweave.training import Optimizer, OptimizerConfig, register_optimizer

class GradientOptimizer(Optimizer):
    kind = "example.gradient"
    recipe = "example.gradient.v1"

    def state_specs(self, shape, config):
        return ()

    def phases(self, config):
        return (OptimizerPhaseSpec("direction", "elementwise"),)

    def execute_phase(self, name, value, state, config, step):
        return value, {}

register_optimizer(GradientOptimizer())
config = OptimizerConfig(kind="example.gradient", lr=0.001)
```

Use `get_optimizer(config).plan(shape, config).state_names` when constructing
`ParameterLayoutSpec`. Additional configuration can use a frozen `OptimizerConfig`
subclass with its own validation.

The numerical interface supports a sequential same-shape tensor payload,
independently shaped FP32 states, and one optional state-free offload continuation.
Gradient inputs and direction outputs are FP32; intermediate payloads can be FP32
or BF16. The complete-unit task store supports factored state; legacy local arena
updates retain their same-shape restriction. Master-dependent direction phases,
cross-parameter algorithms and optimizer-internal collectives require additional
contracts and are not silently supported.

## Algorithm API and verification

`OptimizerConfig(kind="adamw"/"muon")` retains its fields/defaults. Call
`get_optimizer(config).initial_state(...)`, `.update_direction(...)`, `.prepare(...)`
and `.finish(...)` on the registered algorithm. Store split-phase methods,
generated task names and slots use `transform`.

The legacy `muon_orthogonal_dtype` override is handled by the Muon adapter. Precision
reports now include recipe and phases. Explicit resolved precision records must be
regenerated before execution; certified global registries are not silently upgraded.
Structural signatures include state/phase layout and recipe. Local arena updates
retain compatible LR changes; distributed task configurations are fixed in their plan.

Default-scope v1 checkpoints include an optimizer plan signature and reject changed
recipes or state/phase layouts. Existing v1 checkpoints without this optional field
retain their previous configuration/tensor checks. Explicitly scoped parameters
use v2 checkpoints with the subgroup and owner identities. Replicated state restore
collectively checks versions and tensor fingerprints before writing; topology
changes require a separate checkpoint conversion. Planned initialization also
checks that custom initializers produce identical master/state copies.

Distributed task stores use v3 snapshots containing the task-plan signature and
only this rank's hosted full states. Restore validates all parameter and task
records before writing, and requires identical topology and host assignment.
No-update steps preserve state and optimizer counters while advancing the training
epoch. A nonfinite rejection precedes every task-state/master write. A device or
transport failure after accepted writes is not an automatic rollback; recovery
uses a drained runtime and a validated checkpoint.

Metadata tests cover custom registration, mixed algorithms, typed slots, non-owner
behavior and VPP/module-group certification. Optional PyTorch tests compare independent
formulas, split/full paths and initialization. Metadata validation does not establish
device numerical correctness or performance. No environment is installed by these tests.
