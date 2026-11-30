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
| `engine.check_finite` | `true` | Boolean | Global finite-gradient acceptance |
| `engine.max_grad_norm` | `null` | Finite number > 0, or null | Optional global gradient clipping |
| `engine.max_retained_bytes` | `null` | Integer ≥ 0, or null | Saved forward state plus the unique streamed retain-weight cache |
| `runtime.max_pinned_bytes` | `1073741824` | Integer ≥ 1 | Shared weight/update/publication staging budget |

Effects describe update semantics, numerics, reproducibility, memory and
performance as unchanged, changed, conditional or unknown. Conditions accompany
claims that depend on adapter/runtime behavior. Larger windows can expose more
overlap and consume more memory; they do not guarantee throughput.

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
from their rank entries. Groups come from `ParallelMesh.extra_groups`. These are
adapter interfaces, not TP/CP/SP implementations. See
[block communication](fused_operations.md#block-communication-in-training-plans).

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
