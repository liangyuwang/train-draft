# Training policy

This package declares engine, precision and offload choices and resolves their
metadata constraints. Start with [config.py](config.py) for engine settings.

| File | Responsibility |
| --- | --- |
| [config.py](config.py) | `EngineConfig` using registered defaults and validation |
| [step_behavior.py](step_behavior.py) | Phase-owned scalar control schema and explicit optimizer-update policy |
| [options.py](options.py) | Engine/offload option schemas, effects and constraints |
| [contracts.py](contracts.py) | Precision policies, adapter profiles and resolved records |
| [precision.py](precision.py) | Block precision resolution and parameter configuration |
| [offload.py](offload.py) | Per-component placement policy |

Public entries include `EngineConfig`, `OffloadPolicy`, `PrecisionPolicy`,
`BlockConfig`, `apply_block_config` and the option registries. Existing schema
names remain stable even when their implementation module moves.
`StepBehavior` and `StepField` declare per-phase behavior; each execution resolves
its own controls. See [step-dependent behavior](../../../docs/step_behavior.md)
for runtime/structural boundaries and global no-update semantics.

Policy declarations are distinct from resolution: precision resolution may
inspect parameter/layout and adapter metadata. It must not construct an engine
or perform distributed execution. Candidate previews belong to
[inspection](../inspection/README.md); generic registry mechanics remain in
`tierweave.configuration`.
