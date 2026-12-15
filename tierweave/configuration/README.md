# Configuration and declared capabilities

This package provides application-owned option schemas, candidate validation and
declared support records. It is independent of model execution, device discovery
and training policy. Imports use only the standard library and this package;
public types are exported by [__init__.py](__init__.py).

| Source | Responsibility and entry points |
| --- | --- |
| [models.py](models.py) | `OptionSpec`, `ConstraintSpec`, `EffectSpec`, structured `ValidationIssue` and `ValidationResult` records |
| [registry.py](registry.py) | `ConfigRegistry`: explicit registration, freezing, schema export, candidate validation and CLI/JSON parsing |
| [capabilities.py](capabilities.py) | `CapabilitySpec`, `CapabilityCatalog` and separately recorded `ValidationEvidence` |

Start with `OptionSpec` to declare a control's type, default, bounds, scope,
change timing and effects. Register cross-option constraints with their explicit
dependencies, then freeze the registry before publishing it. Candidate problems
return structured validation issues; invalid schema declarations raise errors.
Resolved values record whether they were supplied explicitly or defaulted.

`registry.describe_changes(reference, candidate)` accepts mappings or JSON
objects. It validates both sides with the same schema, preserves warnings
and origins, and returns each changed scalar together with its declared
effects, conditions, scope and change timing. Explicit defaults compare
equal to omitted defaults. An invalid side produces `changes=None`, distinct
from an empty list for equal resolved scalars. Inherited block values, model
compatibility and execution paths still need owner-specific checks. See the
[configuration comparison guide](../../docs/public_interfaces.md#compare-declared-effects).

`ConfigRegistry.parse_args` accepts registered names literally. It does not
implicitly read environment variables or configuration files. Applications own
those inputs and decide how a validated result changes their state. Constraints
are caller-provided checks and should remain pure metadata validation.

Capability records distinguish implemented support from validation evidence.
Describing or exporting a catalogue does not probe hardware, load optional
kernels or prove that an implementation is available in the current process.
Concrete component and communication capability selection stays with
[modeling](../modeling/README.md) and [communication](../communication/README.md).

Training's actual option definitions and policy resolution live in
[training/policy](../training/policy/README.md); metadata plan construction lives
in [training/inspection](../training/inspection/README.md). See
[public interfaces](../../docs/public_interfaces.md) for usage and
[package boundaries](../../docs/package_structure.md) for dependencies.
Return to the [repository overview](../../README.md) for other subsystems.
