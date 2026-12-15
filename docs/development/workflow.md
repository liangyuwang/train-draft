# Development workflow

These rules apply to human and automated contributors. They complement the
[design rules](design.md), [optimization rules](optimization.md) and the
[technical development guide](README.md).

## Establish the current scope

Read the current code, relevant package README and feature contract before
changing an area. Check the branch and working-tree changes. Earlier discussion
explains intent, but does not establish what the latest commit implements.
Use existing code, documentation and local configuration before asking for
information already available there.

Distinguish discussion/review, documentation, implementation and delivery.
Respect explicit deferrals: discussing a future engine or parallel strategy is
not a request to add its implementation or placeholder API. A documentation
task must not silently remove code that contradicts a newly documented rule;
identify the discrepancy and keep the implementation change in its own scope.
Preserve unrelated work and explicit exclusions such as framework-only commits.

Honor decisions and authorization already established for the task. Resolve
routine reversible implementation choices within that scope; do not introduce
repeated confirmation gates. Ask when missing information changes a necessary
decision or an action exceeds the authorized scope, and explain the concrete
reason. Complete independent work while waiting. Permission to implement does
not by itself imply permission to publish, merge or discard other work.

## Keep experiments and examples in their place

Put reusable loading, storage and execution mechanisms in the framework owner.
Keep model definitions, architecture configs and model-specific checkpoint
formats together under `examples/model/`. The training, inference and GRPO
workflows import the shared model and own their data, launch options and
execution settings. See the [example entry points](../../examples/README.md).
Examples consume public framework APIs.

Keep sample configurations, composed workloads and their reference calculations under
[`examples/benchmarking/`](../../examples/benchmarking/README.md). Declare
[built-in comparisons](../../tierweave/modeling/gpt/components/README.md#declare-a-built-in-comparison)
with the owning operation. Reuse model and data providers from the corresponding workflow.
Follow the
[benchmark comparison rules](optimization.md#benchmark-comparison-rules)
when adding an experiment to [defaults.json](../../examples/benchmarking/defaults.json).

Do not automatically commit downloaded weights/datasets, local caches, personal
absolute paths, temporary logs, ad hoc profiles or one-off test configurations.
Keep temporary reproductions outside maintained source or in appropriate ignored
locations. Promote an experiment to a maintained script only when it has a
clear continuing purpose, reproducible inputs, documented outputs and validation.
A reusable performance-acceptance script is different from a record of one
machine's exploratory benchmark. Preserve any specifically requested exclusion.

Use an existing dependency environment. Do not silently install, upgrade or
replace dependencies just to make a test run. If a new environment is necessary,
state the missing capability and follow the task's authorization. An unavailable
library/device is a validation limitation, not permission to weaken admission
or fake a successful native run.

## Validate the actual change

Follow the [test requirements](README.md#validation). Select checks from the
changed invariants and affected consumers, not merely filenames. Shared
execution changes need training and inference coverage and the complete suite;
relevant tests should exercise the ordinary path, optimized path, invalidation
and error retirement. Test contract intersections that matter to the change,
such as retain/recompute, resident/mixed placement, shared storage, topology or
step-policy changes, without claiming that a finite test matrix proves every
combination.

Use numerical/reference tests for changed computation and lifecycle/order tests
for changed scheduling or storage. Keep tests that would catch a real regression;
avoid tests that only restate implementation details. Do not weaken a mutation,
precision or failure check to pass an optimization. Documentation-only work
requires link, structure and whitespace checks; rerunning all numerical tests
does not add evidence for unchanged execution code.

Distinguish implementation completion, logical/numerical regression coverage,
real-backend validation and performance evidence. Record what actually ran,
including versions, counts, skips and remaining hardware limits. Do not call a
mocked kernel run a GPU validation. Apply the
[performance methodology](optimization.md#performance-evidence) when making
latency or throughput claims.

## Keep documentation aligned

For a public control, document its owner, type, units, default, valid range,
dependencies, fallback behavior and when changes take effect. Use the
[registered option schema](../../tierweave/configuration/README.md) where
applicable. State the conditions for preserving the mathematical update,
any rounding or RNG differences, and the expected memory and timing effects.
Check valid and rejected configurations. Link the [coverage inventory](../benchmarking.md)
to tests and measured comparisons, marking remaining gaps explicitly.

Update source maps, public imports, examples, links and affected tests alongside
renames or ownership moves. Follow the existing
[documentation maintenance rules](README.md#documentation-maintenance).
Keep development principles here, implemented feature contracts in feature
documents, and test/measurement results in the validation record. Mark proposals
and partial support explicitly; do not present a capability declaration or
planned backend as an implemented end-to-end path.

Document a decision once in its authoritative location and link to it. Source
comments should explain the invariant or non-obvious choice, not reconstruct
the conversation. Avoid copying a changing support matrix into every README.
Keep personal machine paths, account-specific remote URLs and local delivery
settings out of tracked framework rules.

## Commit and push deliberately

When delivery is requested, inspect the final diff and staged files. Include the
authorized implementation, tests and documentation together; preserve unrelated
edits and do not stage temporary artifacts. A refactor should leave current
callers on the new paths rather than accumulating legacy forwarding interfaces.
Use a concrete commit message describing the resulting behavior, and do not
include validation or performance claims that were not established.

Respect requested branch names and submission scope. Read local Git configuration
and repository delivery instructions to identify the required remotes and refs;
do not assume that pushing one default remote completes a multi-remote request.
Do not hard-code personal remotes into the framework's architecture. Avoid force
pushes or destructive history changes unless specifically authorized.

Verify each intended push and report the commit and destination refs. If one
destination fails, state the partial result rather than claiming complete
delivery. Report the resulting working-tree state accurately; leave unrelated
work intact. Do not rerun already-passing tests solely for a commit when the
validated implementation has not changed.
