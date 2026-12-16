# Shared execution contracts

`core` defines the graph, layout and execution contracts shared by the other
packages. Start here when changing what a task, parameter region, communication
operation or adapter declaration means. It depends only on the standard library
and other `core` modules; imports do not load PyTorch or initialize devices.
The main shared exports are listed in [__init__.py](__init__.py).

| Source | Responsibility and entry points |
| --- | --- |
| [graph.py](graph.py) | `Task`, `TaskContext`, `TaskGraph`, prepared `GraphExecutionPlan`, backend and completion protocols |
| [task_values.py](task_values.py) | `TaskValue`: explicit dependency joins, result aliases and exact tuple/list element references |
| [communication.py](communication.py) | `GroupSpec`, `GroupRegistry`, `ParallelTopology`, communication manifests and [indexed peer matching](../../docs/training_sharding.md#current-costs-visible-in-source). Ranks and roots are global |
| [collectives.py](collectives.py) | Shared CPU collective routes and payload/source descriptions |
| [fused.py](fused.py) | `FusedOpContract`, resource scheduling policy and completion-order requirements |
| [topology.py](topology.py), [pipeline_layout.py](pipeline_layout.py) | Physical memory/transfer topology and placement of logical pipeline chunks |
| [storage.py](storage.py), [weights.py](weights.py) | Storage arena geometry, physical weight dtype declarations and the read-only `WeightView` lease protocol |
| [tensors.py](tensors.py) | `TensorSpec` boundary shape/dtype checks and allocation through a supplied backend |
| [parameter_layout.py](parameter_layout.py) | Direct/packed parameter contracts, transfer spans and call-scoped physical views |
| [parameter_sharding.py](parameter_sharding.py) | Global-to-local parameter coordinates, explicit shard declarations and collection from composed modules |
| [parameter_execution.py](parameter_execution.py) | Prepared coverage checks for parameters injected into one execution call |
| [model_state.py](model_state.py) | Immutable state geometry and the model-facing attention state protocol; no paging, allocation or request policy |
| [precision.py](precision.py) | Immutable adapter compute/communication precision declarations |
| [module_effects.py](module_effects.py), [step_context.py](step_context.py) | Module method bindings, explicit forward RNG effects and invocation-scoped scalar controls |
| [cache.py](cache.py), [execution_bindings.py](execution_bindings.py) | Versioned metadata mappings and action bindings over reusable graph metadata |

Contracts describe obligations and coordinates; allocation lifetimes, streams and
native group creation belong to [runtime](../runtime/README.md). Shared executable
collectives live in [communication](../communication/README.md), while generic
graph certification belongs to [compiler](../compiler/README.md). Model factories
and training state remain with their respective owners.

`TaskContext.track_work` records each asynchronous operation on its task.
`track_works` requires completion handles for a nonempty batch.
`record_completion_failure` preserves an unconfirmed post or finalizer error.
`join_works` tracks attempted waits separately from completion failures.
Its [wait helper](graph.py) also serves point-to-point weight handoff and
aggregate collectives. See [runtime ownership](../runtime/README.md#ownership-and-lifetime)
for failure handling and resource retention.

Backends supply each task's immutable `Task.resources` as
`TaskContext.resources`. Actions can check their own admission before
allocating temporary storage, as in [reduce-scatter](../../docs/communication_operations.md#equal-size-shard-collectives).

`TaskValue` declares reference-only results without inspecting arbitrary Python
actions. Element projections accept only exact tuple/list values and exact int
indices; field, mapping and custom indexing callbacks remain ordinary tasks.
Existing graph preparation caches eligible declarations in
`GraphExecutionPlan.task_values`; selectors enter the execution signature, while
current values remain invocation-owned. Resource, communication and fused claims
keep normal submission. Logical IDs, dependencies and consumer lifetimes remain
visible to certification, inspection and runtime admission.

`GraphExecutionPlan.shared_resource_requests` records repeated multi-resource
claims as immutable tuples of resource names and amounts by task ID. Planning
groups identical claims within the same admission domain regardless of
declaration order. Changes to resources or lanes invalidate the plan.
[Runtime admission](../runtime/README.md#resource-admission) owns current
capacity, queue membership and completion.

Parameter packing does not define optimizer mathematics, and a TP shard is not
automatically an independent optimization unit. Capability declarations do not
establish hardware availability or numerical equivalence. Keep such distinctions
explicit when extending these records.

For a particular contract, follow [parameter layouts](../../docs/parameter_layouts.md),
[parallel contracts](../../docs/parallel_contracts.md),
[resource topology](../../docs/resource_topology.md),
[fused operations](../../docs/fused_operations.md) or
[step behavior](../../docs/step_behavior.md).
The [package rules](../../docs/package_structure.md) and
[repository overview](../../README.md) locate the owning layer for implementations.
