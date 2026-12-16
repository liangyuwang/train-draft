# Configuration, capabilities and plan inspection

TierWeave exposes metadata APIs for describing supported behavior, validating a
configuration candidate and inspecting a compiled training plan. They allocate
no tensors and initialize no CUDA devices or process groups. The preview
performs Python metadata validation and graph compilation. For measurements
of actual execution, see the [benchmark coverage inventory](benchmarking.md).

## One schema for implemented controls

```python
from tierweave.training import get_training_registry

registry = get_training_registry()  # frozen
schema = registry.describe()
result = registry.validate({"engine.prefetch_depth": 1})
print(result.to_json())
```

The registry supplies defaults, types, bounds, units, scope, change timing,
constraints and effects. `EngineConfig` uses these same defaults and validation
rules; the runtime store shares the pinned-budget default. Validation records
whether each resolved value was supplied explicitly or defaulted.

| Option | Default | Accepted values | Meaning |
| --- | --- | --- | --- |
| `engine.prefetch_depth` | `2` | Integer ≥ 1 | Concurrent block-weight staging/use window |
| `engine.optimizer_window` | `2` | Integer ≥ 1 | Concurrent local bucket update/publication slots |
| `engine.grad_transfer_window` | `2` | Integer ≥ 1 | Backward gradient packets awaiting D2H and CPU accumulation retirement |
| `engine.coalescing_mode` | `"off"` | `"off"`, `"safe"`, `"ready"` | NCCL collective batching. Safe preserves consumer boundaries and ready allows whole-batch completion |
| `engine.coalescing_max_ops` | `8` | Integer ≥ 2 | Maximum compatible operations in a collective batch |
| `engine.coalescing_max_bytes` | `1048576` | Integer ≥ 1 | Maximum payload bytes in a collective batch |
| `engine.check_finite` | `true` | Boolean | Global finite-gradient acceptance |
| `engine.max_grad_norm` | `null` | Finite number > 0, or null | Optional global gradient clipping |
| `engine.max_retained_bytes` | `null` | Integer ≥ 0, or null | Saved forward state plus cached streamed weights or retained sharded views |
| [`engine.max_sharded_weight_bytes`](training_sharding.md#single-stage-fsdp) | `null` | Integer ≥ 0, or null | Rank-local padded transient and retained full views for FSDP or HSDP. Rebuild the engine collectively to change this admission limit |
| `runtime.max_pinned_bytes` | `1073741824` | Integer ≥ 1 | Shared weight/update/publication staging budget |

Effects describe update semantics, numerics, reproducibility, memory and
performance as unchanged, changed, conditional or unknown. Conditions accompany
claims that depend on adapter/runtime behavior. Larger windows can expose more
overlap and consume more memory; they do not guarantee throughput.
Coalescing options have global scope and require collective engine rebuilding.
Unsupported backends retain the original tasks. Enabling a mode alone does not
establish that native batches execute or improve performance.

### Compare declared effects

```python
from tierweave.training import get_precision_registry

diff = get_precision_registry().describe_changes(
    {"precision.grad_storage_dtype": "float32"},
    {"precision.grad_storage_dtype": "bfloat16"},
)
print(diff["changes"], diff["candidate"]["issues"])
```

The [registry comparison](../tierweave/configuration/README.md) checks both
configurations against the same schema. It reports scalar changes after
defaults and normalization. A change from inherited `null` to an explicit
dtype may resolve to the same value for a particular block. Use the block's
resolved precision to check that question. The
[gradient case](../tierweave/training/state/README.md#compare-gradient-storage)
records the declaration alongside observed gradient bytes, numerical checks
and timings on explicit dtypes.

### Per-block offload controls

Use `BlockConfig(offload=..., precision=PrecisionPolicy(...))` and
`apply_block_config` to resolve placement and precision together. Each block
then carries its effective `ResolvedBlockPrecision`; adapter computation and
communication have explicit versioned declarations. See
[block precision](precision.md) for this API and the fixed global FP32 norm
policy.

The same configuration machinery exposes init-time placement through
`get_offload_registry()`. Its four booleans select component CPU placement.
`OffloadPolicy` uses these registered defaults and constraints directly;
`offload.gradient_reduction_device` separately selects the DP reduction device.
`get_precision_registry()` describes compute-weight storage, persistent gradient
storage and Muon orthogonalization precision.

```python
from tierweave.training import BlockConfig, OffloadPolicy, get_offload_registry

offload = get_offload_registry()  # frozen, scalar view of one block's list
effects = offload.get("offload.grad").to_dict()["effects"]
candidate = offload.validate({"offload.weight": True})
if candidate.valid:
    policy = OffloadPolicy(**{
        name.removeprefix("offload."): value
        for name, value in candidate.resolved.items()
    })
    config = BlockConfig(offload=policy)
    # Supply {"block0": config} to apply_block_config before layout planning.
```

| Option | Default | Current placement choices | Numerical effect declaration |
| --- | --- | --- | --- |
| `offload.master_weight` | `true` | CPU or device owner-only FP32 authority | CPU/device arithmetic can change rounding |
| `offload.weight` | `false` | Resident or streamed | Conditional: no arithmetic/dtype change when versions and kernels match |
| `offload.grad` | `false` | Device accumulation, or D2H into CPU FP32 accumulation | Changes accumulation/reduction grouping and backend |
| `offload.gradient_reduction_device` | `null` (follow accumulator) | `cpu` or `device` for DP reduction. Reducing device gradients on CPU requires CPU master and state | Preserves accumulator/wire dtype, including BF16. Collective ordering and backend can change rounding |
| `offload.optim_state` | `true` | CPU or device owner-only FP32 state | CPU/device arithmetic can change rounding |

All controls have block scope and require coordinated store recreation and
engine rebuilding when changed. Shared-parameter uses must agree on placements
and gradient precision. `weight` still requires CPU `master_weight`; master
weights and optimizer state otherwise select their location independently.
`grad` alone requests CPU FP32 accumulation. An empty offload list selects
device authority and device gradient accumulation; precision is inherited from
existing metadata or explicitly selected through `PrecisionPolicy`. The default
parameter specifications use FP32 gradients; CPU
compute-weight mirrors may still exist for publication/checkpoints in this
implementation. See the complete forms in [CPU offload](cpu_offload.md).

For supported placements, all five offload controls preserve the mathematical
update. Their `update_semantics` effect is `unchanged` under the
declared same-model, same-dtype, same-optimizer and lifecycle conditions. A
consumer grouping tuning options should use that effect and still validate the
candidate's support constraints. The separate `numerics` effect can be `changes`
because it describes floating-point results rather than mathematical formulas.
Clipping and changes to effective precision are update-semantic changes and are
not in this group. Moving DP reduction to CPU preserves local accumulation and
its storage dtype. BF16 accumulation retains a BF16 sum.

Valid CPU gradient offload returns an `offload_rounding_difference`
warning in `ValidationResult.warnings` and its JSON `issues`; it remains valid.
Constructing the equivalent `OffloadPolicy` or component list also emits a
standard Python `RuntimeWarning`, subject to the caller's warning filters.
Missing-master dependencies remain errors; joint block configuration rejects
CPU-gradient BF16 storage. Device-gradient and weight-only policies do not
emit the CPU-rounding warning.

The numerical declarations do not rank CPU versus GPU accuracy or promise final
training quality. Both default gradient paths use FP32 buffers; switching
placement does not request BF16 accumulation or automatically enable FP64 on CPU.
Different association or backend arithmetic can change rounding
without establishing that either result is more accurate. Reproducibility is
recorded as unknown.

### Per-block precision controls

Each precision option defaults to `null`, inheriting the default block policy
and then parameter metadata. Effect declarations describe a change in the
resolved dtype. Leaving the effective dtype unchanged preserves precision.
The Muon override also has no effect on built-in AdamW parameters. All three
options have block scope and require coordinated store recreation and engine
rebuilding when their effective precision changes.

| Option | Update semantics | Numerics | Reproducibility | Memory | Performance |
| --- | --- | --- | --- | --- | --- |
| `precision.weight_dtype` | changes | changes | unknown | conditional | conditional |
| `precision.grad_storage_dtype` | changes | changes | unknown | changes | conditional |
| `precision.muon_orthogonal_dtype` | changes | changes | unknown | conditional | conditional |

`update_semantics=changes` identifies an explicit precision policy that can
change the computation weights, accumulated gradients or optimizer direction
even with the same optimizer formula. These declarations
do not promise equal training quality or rank one precision as more accurate.
Their conditions and descriptions are exported alongside each impact.

`weight_dtype` selects FP16, BF16 or FP32 compute-weight/backing storage. FP16
and BF16 both use two bytes per element, so switching between them changes
representation and range without changing the weight payload size. FP32 uses
four bytes. Master weights and optimizer state remain FP32. The selected
adapter must accept the weight dtype and separately declares its arithmetic.

`muon_orthogonal_dtype` selects FP32 or BF16 matrices after FP32 normalization
and before the Newton-Schulz iterations. Matrix accumulation follows the
selected backend. Master weights, momentum and elementwise optimizer math stay
FP32. Temporary tensor sizes, workspace and batching may change, but lower
precision does not guarantee lower peak memory or higher throughput.

Selecting `precision.grad_storage_dtype="bfloat16"` in the precision registry
reports a nonfatal `bf16_gradient_accumulation` issue. Applying a block config
with that precision and device gradients emits a `RuntimeWarning` at
configuration time, not every step. The
persistent-store setup paths also warn once per store when direct specifications
select BF16, including the affected keys. The
persistent sum is BF16: each addition computes in FP32 and rounds back to BF16,
including repeated shared-parameter contributions. Later conversion to FP32
does not recover lost low bits. This is a precision tradeoff, distinct from
placement-only rounding differences; convergence needs workload validation.
The smaller persistent gradient does not eliminate temporary gradients,
FP32 workspace or staging memory.
DP collectives of device-accumulated gradients use the configured buffer dtype,
including BF16, even when `offload.gradient_reduction_device="cpu"`. The local
FP32-addition contract does not assert FP32 reduction inside the communication
backend. CPU accumulation itself still requires FP32 storage.
Distributed use of device master/state placement or BF16 gradients requires an
explicit bucket layout shared by all participants.

### Configuration and plan ownership

The offload registry validates one block's placement policy, not a complete
training plan. It is separate from `get_training_registry()`, whose candidate
API applies engine options and a pinned-memory budget to an already described
layout. Passing `offload.*` to `validate_training_candidate()` is rejected as an
unknown option rather than accepted without applying the placement. Apply block
offload choices to the layout/store specifications first, then construct the
matching description for plan preview. No automatic search is performed.

Per-block policy is supplied through `FunctionalBlock.activation_policy`, or
`InvocationDescription.activation_policy` in metadata previews. Both accept
`recompute`/`retain`. `Invocation.activation_bytes` and the corresponding
description field declare saved-state bytes per microbatch; unknown sizes cannot
pass an explicit retained-state budget. See [activation policy](activation_policy.md).

Module communication is described by `Invocation.communication` or
`InvocationDescription.communication`, using `BlockCommunication` with whole
forward/backward contracts and resource requirements. Executable engines take a
global `block_plans` registry plus an explicit `SchedulingPolicy`; descriptions
carry the policy in `TrainingDescription.scheduling` and derive the registry
from their rank entries. Groups come from `ParallelTopology.registry`, or the
compatibility `ParallelMesh.extra_groups` constructor. Parameter replica groups
are declared independently of module participation. These are adapter
interfaces, not EP/TP/CP/SP implementations. See
[block communication](fused_operations.md#block-communication-in-training-plans).

`ParallelTopology(GroupRegistry(...), pipeline_paths=...)` supplies named groups
and stage-ordered paths without a global EP axis. The legacy
`ParallelMesh.from_logical_shape` constructor remains supported. See
[parallel contracts](parallel_contracts.md).

Resource topology is structural plan input: `ResourceTopology`
describes physical hosts, coherent CPU memory domains, selected accumulation
groups, optional strict CPU locality labels and transfer paths. Supply
the topology to the mesh and `plan_bucket_layout`; previews include both
descriptions, planned CPU allocation targets, domain memory accounting and
declared capacities. Link resources join task admission through an explicit
`SchedulingPolicy`; link costs can break balanced placement ties. These are not
scalar launch options. Changing topology requires rebuilding storage/groups and
certifying the resulting plans. A backend must support the selected domains;
metadata cannot establish shared-memory capability. See
[resource topology](resource_topology.md) for the compatibility constructor and
custom shared-memory backend interface.

Clipping requires finite acceptance even with `check_finite=false`. Validation
reports a warning, and candidate reports expose the effective behavior without
rewriting the supplied value. Distributed changes require coordinated engine
reconstruction and graph certification; a new pinned budget also requires a new
store. Rank scope identifies a local control, but the current candidate API
applies one configuration uniformly across all ranks, without per-rank overrides.

CLI and JSON parsing use the same schema:

```python
from_cli = registry.parse_args([
    "--engine.prefetch_depth=1", "--engine.check_finite=false",
    "--engine.max_grad_norm=null",
])
from_json = registry.parse_json('{"engine.prefetch_depth": 1}')
```

Names are literal, including dots and underscores. CLI booleans accept
`true`/`false`; bare boolean flags mean true. Nullable options accept `null`.
Unknown names, duplicate assignments and invalid values produce structured
issues. Parsing does not implicitly load environment variables or files.
`describe()`/`to_json()` export TierWeave's versioned schema document.

Applications can register and freeze their own controls:

```python
from tierweave.configuration import ConfigRegistry, EffectSpec, OptionSpec

application = ConfigRegistry(name="application")
application.register(OptionSpec(
    "app.worker_threads", int, 4,
    description="Workers in the application's pool.", minimum=1,
    unit="threads", scope="process", change_timing="recreate_pool",
    effects=(EffectSpec("performance", "unknown", "Requires workload measurements."),),
))
application.freeze()
print(application.to_json())
```

Register `ConstraintSpec` values before freezing for relationships between
declared options. Their callbacks receive those resolved dependencies and return
`ValidationIssue` entries. Unspecified effect domains remain unknown. Applications
must connect custom registered values to their own code; registration does not
add an engine feature.

## Declared capabilities and evidence

```python
from tierweave.training import get_training_capabilities

catalog = get_training_capabilities()
pipeline_support = catalog.get("training.pipeline").to_dict()
print(catalog.to_json())
```

Capabilities distinguish `implemented` from `unsupported`, with conditions,
limitations and separate evidence. Evidence is `not_run`, `passed` or `failed`;
a test-definition reference is not a passing result. The training catalog labels
its referenced runtime tests `not_run`. Queries never probe installed packages,
hardware or free memory; availability is `not_probed`.

Residency, PP, bucketized optimizer offload/layout, functional blocks, placement and inspection are
declared implemented. Native attention TP with SP has a restricted implemented
path; see [module parallelism](module_parallelism.md). The training engine
accepts a caller-defined loss. The [on-policy distillation example](../examples/opd/README.md)
owns teacher inference, response-token alignment and the student objective.
The training catalog lists built-in inference orchestration, distillation
workflows and automatic tuning as unsupported.

Use [logical optimizer selection](optimizers.md#select-optimizers-by-logical-name)
before building placement records. `training.optimizer_policy` describes
conditions for the resolver. `resolve_optimizer_policy(...).to_dict()` reports
the winning rule and effective settings for each logical key. The caller
supplies the global inventory and coordinates agreement across ranks.

For an optional [preview](../tierweave/training/inspection/README.md), pass
the resolved object as `TrainingDescription.optimizer_policy`. Managed units
use the optimizer plan's bindings. For direct parameters whose storage key
differs from the logical name or shape, set `ParameterDescription.logical_shard`
to the corresponding `ParameterShard`. Follow `metadata.optimizer_policy.logical_names`
from storage key to the entry in `assignments`. The preview checks declared
shapes, recipes and units. Direct storage keys for one logical parameter
must cover it exactly once, including when no policy report is requested.
A declared split with matrix or reduction phases requires a managed optimizer
task. When an optimizer binds runtime scalars, supply
the engine's [StepBehavior](step_behavior.md) as `TrainingDescription.behavior`.
The preview compiles with the declared defaults and reports the control
schema in `metadata.step_behavior`. It does not test numerical updates.

## Describe mixed-residency PP

This example declares two stages, each with resident and streamed parameters and
a repeated use of the resident parameter. Sizes are illustrative metadata.

```python
from tierweave.core import ParallelMesh, TensorSpec
from tierweave.runtime import Residency
from tierweave.training import (
    InvocationDescription, OptimizerConfig, ParameterDescription, ParameterPlacement,
    RankDescription, TrainingDescription, validate_training_candidate,
)

mesh = ParallelMesh(nodes=2, gpus_per_node=1, pp_degree=2)
parameters = tuple(
    ParameterDescription(
        ParameterPlacement(f"stage{stage}.{name}", stage, f"dense_dp/{stage}",
                           owner_rank=stage, shape=(8, 8), dtype="float32"),
        residency=policy, optimizer=OptimizerConfig(kind="adamw"),
    )
    for stage in range(2)
    for name, policy in (("weight", Residency.RESIDENT), ("projection", Residency.STREAMED))
)
ranks = tuple(
    RankDescription(rank, (
        InvocationDescription("block", (f"stage{rank}.weight", f"stage{rank}.projection")),
        InvocationDescription("shared_again", (f"stage{rank}.weight",)),
    ))
    for rank in range(2)
)
description = TrainingDescription(
    mesh, parameters, ranks, boundaries=(TensorSpec((2, 8), "float32"),),
    microbatches=3, device_type="cuda",
)
validation = validate_training_candidate(
    {"engine.prefetch_depth": 1, "engine.optimizer_window": 2},
    description=description,
)
print(validation.to_json(include_plan=True))
```

`TrainingDescription` checks complete rank coverage, unique parameter identities,
replica membership, owners, boundaries and local uses. It contains no model
modules or tensors. The adapter describes sequential functional blocks with one
tensor per boundary; it infers no architectures, arbitrary control flow, expert
routing or cross-stage shared-parameter replicas.

| Candidate status | Meaning |
| --- | --- |
| `invalid` | Registered options or supplied plan metadata were rejected |
| `needs_context` | Options are legal, but no training description was supplied |
| `valid` | Options and the complete described plan passed structural checks |

`valid` does not certify tensor math, available memory, installed runtime support
or speed. Invalid descriptor declarations raise at construction; candidate plan
rejections are returned as structured issues. Use
`preview_training_candidate(candidate, description=...)` to obtain the preview
or raise `InvalidCandidateError` with its report. Callers with a typed config can
use `compile_training_preview(description, config=EngineConfig(...))` directly.

## What a preview contains

The adapter invokes the existing `TrainingEngine` compiler with metadata stores
and stream capture disabled. It validates all rank graphs and manifests together,
then returns immutable `ExecutionPlanPreview` data without actions, tensors or
process-group handles. Generic callers can use
`tierweave.compiler.describe_execution_plan` for their own graphs.

With an explicit `layout_plan`, set `TrainingDescription.include_field_map=True`
to export [field coordinates](bucket_layout.md#inspect-field-coordinates)
under `metadata.field_map`. The default is `False`. The report links
`storage_keys`, `parameters`, `arenas`, `transfers` and `optimizer_tasks`.
Match `update_orders["reduce/" + bucket_id]` and `update_orders["publish/" + bucket_id]`
to each rank's manifest. A singleton can reserve a publication ordinal
without sending data. Without a joint plan the order table is null.
The extra report changes the preview ID. It leaves graph tasks, the bucket
layout signature and checkpoint descriptors unchanged.

In the internal [whole-owner transfer](training_sharding.md#whole-owner-transfer)
preview, multiple bucket IDs resolve to the same reduction and publication
ordinals. Read `metadata.whole_owner_transfer.wire_offsets` for key offsets
within that combined payload.

`ParameterStore.from_plan` and `compile_training_preview` accept the keyword
`optimizer_partition`. The default string `"bucket"` keeps whole owners.
`"sliced"` selects [sliced AdamW](training_sharding.md#sliced-adamw) at
allocation or preview time. See [recovery](checkpointing.md#sliced-optimizer-recovery)
for changing that choice at a checkpoint boundary.

`plan_id` is a canonical SHA256 of the versioned declared plan. Identical metadata
produces the same identifier; it does not identify executable kernels or prove
numerical equivalence. `to_dict()` returns an independent copy; `to_json()`
exports deterministic JSON containing:

- Resolved configuration, topology, placement and residency.
- Task lanes, explicit/effective dependencies and communication order.
- Structural validation results and counts by rank/lane.
- Critical-path estimates from supplied task durations. Default zero remains
  unspecified-or-zero; estimates omit contention and are not measured step
  times, throughput or proof of physical overlap.
- Known persistent storage and the exact compiler staging admission bound.
  Input/target staging, saved activations, transfer temporaries, kernel/collective
  workspace, allocator overhead and total peak memory remain explicitly unknown.

There is no candidate generation, experiment execution, calibration or automatic
tuning. See [validation boundaries](validation.md) for this change's source-only
checks.
