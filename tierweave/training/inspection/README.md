# Training inspection

Use this package to validate configurations and inspect their compiled plans
without allocating model tensors or running training actions.

| File | Responsibility |
| --- | --- |
| [preview.py](preview.py) | Explicit training descriptions, inert stores and plan previews |
| [configuration.py](configuration.py) | Candidate validation with optional model context |
| [capabilities.py](capabilities.py) | Declared implementation conditions and test evidence |

Public entries include `compile_training_preview`, `validate_training_candidate`,
`preview_training_candidate` and `get_training_capabilities` from
`tierweave.training`.

Inspection calls the normal engine compilation path using metadata-only inputs;
the engine must not import inspection. Generic plan serialization and graph
validation remain in `tierweave.compiler`. Capability declarations and supplied
cost estimates are not runtime probes or measured performance guarantees.
