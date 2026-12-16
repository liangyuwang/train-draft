# Training inspection

Use this package to validate configurations and inspect their compiled plans
without allocating model tensors or running training actions.

| File | Responsibility |
| --- | --- |
| [preview.py](preview.py) | Explicit training descriptions, inert stores and plan previews |
| [field_map.py](field_map.py) | Trace storage keys to logical coordinates, transfers, arenas and optimizer tasks |
| [configuration.py](configuration.py) | Candidate validation with optional model context |
| [capabilities.py](capabilities.py) | Declared implementation conditions and test evidence |

Public entries include `compile_training_preview`, `validate_training_candidate`,
`preview_training_candidate` and `get_training_capabilities` from
`tierweave.training`.

For [field inspection](../../../docs/bucket_layout.md#inspect-field-coordinates),
use `TrainingFieldMap(layout, logical_shards=...)` directly or pass an explicit
`layout_plan` and `include_field_map=True` to `TrainingDescription`.
The default preview omits this report.
The [whole-owner transfer](../../../docs/training_sharding.md#whole-owner-transfer)
has its own report for combined wire offsets, ordinals and scratch limits.
[Sliced AdamW](../../../docs/training_sharding.md#sliced-adamw) also reports
valid per-rank intervals and the wire padding excluded from state.

Pass a [resolved optimizer policy](../policy/README.md#resolve-optimizer-names)
to `TrainingDescription` to include assignments in a preview. Managed storage
keys use the task plan. Direct keys use their names and shapes unless a
`ParameterDescription.logical_shard` provides the global coordinates.
For runtime bindings, supply the same `behavior` as the training engine.
The [public guide](../../../docs/public_interfaces.md) describes the report.

Inspection calls the normal engine compilation path using metadata-only inputs;
the engine must not import inspection. Generic plan serialization and graph
validation remain in `tierweave.compiler`. Capability declarations and supplied
cost estimates are not runtime probes or measured performance guarantees.
