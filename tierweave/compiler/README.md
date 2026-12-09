# Graph validation and inspection

This package works on `core` task graphs and declared communication metadata.
It checks dependencies across ranks, produces immutable execution-plan previews
and rewrites explicitly selected collective batches. These operations execute
no tensor kernels, inspect no live process-group handles and import no model or
training implementation. Public entries are exported by [__init__.py](__init__.py).

| Source | Responsibility and entry points |
| --- | --- |
| [validation.py](validation.py) | Deterministic topological order, `describe_rank_graph`, joint manifest/dependency validation and graph certification |
| [preview.py](preview.py) | `describe_execution_plan` and `ExecutionPlanPreview`: immutable, serializable metadata with a canonical plan identifier |
| [coalescing.py](coalescing.py) | `propose_collective_batches` and `rewrite_collective_batches`: bounded graph rewrites preserving declared producer/consumer dependencies |

Begin with `describe_rank_graph` and `validate_joint_graphs` when investigating a
cross-rank ordering failure. The caller gathers complete descriptions and
manifests before certification; this package performs no distributed exchange.
Launch dependencies remain distinct from completion dependencies throughout
validation. A plan identifier describes declared structure, not measured speed
or numerical equivalence.

The existing `core.TaskGraph.execution_plan()` preparation caches eligible
`TaskValue` declarations; this is not a separate compiler rewrite pass. Previews
report their `value` semantics and `inline_candidate` status while keeping all
logical nodes and dependencies. Eligibility does not establish backend support
or fewer scheduler admissions: runtime may omit the native job while retaining
the node's completion and lifetime obligations.

Coalescing proposals are local candidates. Distributed callers must agree batch
boundaries and certify the resulting graphs before execution. Backend support,
payload ownership and native submission remain outside the compiler. See
[collective coalescing](../../docs/collective_coalescing.md) and
[communication concurrency](../../docs/communication_concurrency.md).

Training-specific lowering belongs in
[training/compilation](../training/compilation/README.md); application-facing
training previews belong in [training/inspection](../training/inspection/README.md).
Execution belongs in [runtime](../runtime/README.md). This package depends only
on [core](../core/README.md) contracts and its own modules.

For configuration-to-preview usage, read
[public interfaces](../../docs/public_interfaces.md). For the broader ownership
rules, use the [package guide](../../docs/package_structure.md) or
[repository overview](../../README.md).
