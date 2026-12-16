# Training policy

This package declares engine, precision and offload choices and resolves their
metadata constraints. Start with [config.py](config.py) for engine settings.

| File | Responsibility |
| --- | --- |
| [config.py](config.py) | `EngineConfig` using registered defaults and validation |
| [optimizer.py](optimizer.py) | Logical parameter names, tied aliases, optimizer selection and independent matrix units |
| [step_behavior.py](step_behavior.py) | Phase-owned scalar control schema and explicit optimizer-update policy |
| [options.py](options.py) | Engine/offload option schemas, effects and constraints |
| [contracts.py](contracts.py) | Precision policies, adapter profiles and resolved records |
| [precision.py](precision.py) | Block precision resolution, scalar precision effects and parameter configuration |
| [offload.py](offload.py) | Per-component placement policy |

Public entries include `EngineConfig`, `OffloadPolicy`, `PrecisionPolicy`,
`BlockConfig`, `apply_block_config` and the option registries. Existing schema
names remain stable even when their implementation module moves.
The registries describe update semantics, numerics, reproducibility, memory and
performance separately, with conditions on supported placements and effective
precision changes. Placement equivalence does not promise identical floating
results. Precision choices do not promise a speedup or equal training quality.
See [configuration effects](../../../docs/public_interfaces.md) for the exported
controls and [block precision](../../../docs/precision.md) for their execution contracts.
`StepBehavior` and `StepField` declare per-phase behavior; each execution resolves
its own controls. See [step-dependent behavior](../../../docs/step_behavior.md)
for runtime/structural boundaries and global no-update semantics.

Policy declarations are distinct from resolution: precision resolution may
inspect parameter/layout and adapter metadata. It must not construct an engine
or perform distributed execution. Candidate previews belong to
[inspection](../inspection/README.md); generic registry mechanics remain in
`tierweave.configuration`.

## Resolve optimizer names

Call `resolve_optimizer_policy` on the complete inventory of `LogicalParameter`
records before adding rank suffixes or packing tensors. Each record carries a
canonical name, global shape, any other names for the same tensor and an
optional role. The ordered rules map dotted paths to an `OptimizerChoice`
or a function of that record. A choice keeps the original optimizer config,
its runtime bindings and an optional `OptimizerUnitLayout`.

An exact name wins over patterns. Among patterns the first match wins and
each `*` matches one component. Resolve every alias against the same record.
Conflicting explicit winners fail. Supply `default=` for parameters with no
matching path. The registered optimizer validates the resulting math shape.

Read `result.assignments[name]` by canonical name. `result.to_dict()` reports
effective choices, winning rules and shadowed matches. A default has a null
winner. `result.unmatched` lists rules matching no path in the supplied
inventory. A partial stage can have no matches. Use the full inventory for
global reporting and agreement. Model-specific defaults and distributed
agreement stay with the caller. See the [training sharding design](../../../docs/training_sharding.md#resolve-names-once-before-placement).
