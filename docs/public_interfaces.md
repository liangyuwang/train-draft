# Configuration, capabilities and plan inspection

TierWeave exposes metadata APIs for describing supported behavior, validating a
configuration candidate and inspecting a compiled training plan. They allocate
no tensors and initialize no CUDA devices or process groups. Calling the preview
does execute Python metadata validation and graph compilation; none of the
examples below was run during this source-only change.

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
| `engine.check_finite` | `true` | Boolean | Global finite-gradient acceptance |
| `engine.max_grad_norm` | `null` | Finite number > 0, or null | Optional global gradient clipping |
| `engine.max_retained_bytes` | `null` | Integer ≥ 0, or null | Saved forward state plus the unique streamed retain-weight cache |
| `runtime.max_pinned_bytes` | `1073741824` | Integer ≥ 1 | Shared weight/update/publication staging budget |

Effects describe update semantics, numerics, reproducibility, memory and
performance as unchanged, changed, conditional or unknown. Conditions accompany
claims that depend on adapter/runtime behavior. Larger windows can expose more
overlap and consume more memory; they do not guarantee throughput.

### Per-block offload controls

New code can use `BlockConfig(offload=..., precision=PrecisionPolicy(...))` and
`apply_block_config` to resolve placement and precision together. Each block
then carries its effective `ResolvedBlockPrecision`; adapter computation and
communication have explicit versioned declarations. See
[block precision](precision.md) for this API and the fixed global FP32 norm
policy. The offload-only APIs below remain compatibility entry points.

The same configuration machinery exposes init-time placement through
`get_offload_registry()`. Booleans select component CPU placement and a typed
selector chooses device gradient storage precision. `OffloadPolicy` uses these
registered defaults and constraints directly.

```python
from tierweave.training import OffloadPolicy, get_offload_registry

offload = get_offload_registry()  # frozen, scalar view of one block's list
effects = offload.get("offload.grad").to_dict()["effects"]
candidate = offload.validate({"offload.weight": True})
if candidate.valid:
    policy = OffloadPolicy(**{
        name.removeprefix("offload."): value
        for name, value in candidate.resolved.items()
    })
    # Supply {"block0": policy} to apply_block_offload before layout planning.
```

| Option | Default | Current placement choices | Numerical effect declaration |
| --- | --- | --- | --- |
| `offload.master_weight` | `true` | CPU or device owner-only FP32 authority | CPU/device arithmetic can change rounding |
| `offload.master_grad` | `null` | Optional compatibility alias, resolved to `grad` | No independent arithmetic or storage choice |
| `offload.weight` | `false` | Resident or streamed | Conditional: no arithmetic/dtype change when versions and kernels match |
| `offload.grad` | `false` | Device accumulation, or D2H into CPU FP32 accumulation | Changes accumulation/reduction grouping and backend |
| `offload.optim_state` | `true` | CPU or device owner-only FP32 state | CPU/device arithmetic can change rounding |
| `offload.grad_storage_dtype` | `"float32"` | `"float32"` or device-only `"bfloat16"` | BF16 rounds after every FP32 addition |

All controls have block scope and require coordinated store recreation and
engine rebuilding when changed. Shared-parameter uses must agree on placements
and gradient precision. `weight` still requires CPU `master_weight`; master
weights and optimizer state otherwise select their location independently.
`grad` alone requests CPU FP32 accumulation. The old paired `grad`/`master_grad`
list is accepted, while a master-grad-only selection or a contradictory alias
raises `ValueError`. An omitted/null alias resolves to the selected `grad` value.
An empty list selects device authority and device FP32 gradients; CPU
compute-weight mirrors may still exist for publication/checkpoints in this
implementation. See the complete forms in [CPU offload](cpu_offload.md).

For supported placements, the boolean placement controls belong to the **mathematically
equivalent** group: their `update_semantics` effect is `unchanged` under the
declared same-model, same-dtype, same-optimizer and lifecycle conditions. A
consumer grouping tuning options should use that effect and still validate the
candidate's support constraints. The separate `numerics` effect can be `changes`
because it describes floating-point results rather than mathematical formulas.
Clipping and `grad_storage_dtype` are update-semantic changes and are not in this group.

Valid CPU gradient offload returns an `offload_rounding_difference`
warning in `ValidationResult.warnings` and its JSON `issues`; it remains valid.
Constructing the equivalent `OffloadPolicy` or component list also emits a
standard Python `RuntimeWarning`, subject to the caller's warning filters.
CPU-gradient BF16 storage, obsolete alias combinations and missing-master
dependencies remain errors. Device-gradient and weight-only policies do not
emit the CPU-rounding warning.

The numerical declarations do not rank CPU versus GPU accuracy or promise final
training quality. Both default gradient paths use FP32 buffers; switching
placement does not request BF16 accumulation or automatically enable FP64 on CPU.
Different association or backend arithmetic can change rounding
without establishing that either result is more accurate. Reproducibility is
recorded as unknown.

Selecting `offload.grad_storage_dtype="bfloat16"` with `offload.grad=false`
reports a nonfatal `bf16_gradient_accumulation` issue. Constructing that typed
policy emits a `RuntimeWarning` at configuration time, not every step. The
persistent-store setup paths also warn once per store when direct specifications
select BF16, including the affected keys. The
persistent sum is BF16: each addition computes in FP32 and rounds back to BF16,
including repeated shared-parameter contributions. Later conversion to FP32
does not recover lost low bits. This is a precision tradeoff, distinct from
placement-only rounding differences; convergence needs workload validation.
The smaller persistent gradient does not eliminate temporary gradients,
FP32 workspace or staging memory.
Device gradient collectives use the configured buffer dtype, including BF16;
the local FP32-addition contract does not assert FP32 reduction inside NCCL.
Distributed use of device master/state placement or BF16 gradients requires an
explicit bucket layout shared by all participants.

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
declared implemented. Inference orchestration, distillation, CP/SP/TP operator
adapters and automatic tuning are explicitly unsupported.

## Describe mixed-residency PP

This example declares two stages, each with resident and streamed parameters and
a repeated use of the resident parameter. Sizes are illustrative metadata.

```python
from tierweave.core import ParallelMesh, ParameterPlacement, TensorSpec
from tierweave.runtime import Residency
from tierweave.training import (
    InvocationDescription, OptimizerConfig, ParameterDescription,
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
tuning. See [the inspection example](../examples/inspect_configuration.py) for
schema, capability, validation and preview modes, and
[validation boundaries](validation.md) for this change's source-only checks.

Example commands for later use with an existing Python interpreter:

```sh
python -m examples.inspect_configuration schema
python -m examples.inspect_configuration capabilities
python -m examples.inspect_configuration validate --engine.prefetch_depth=1
python -m examples.inspect_configuration preview --engine.optimizer_window=1
```
