# Planning and verifying changes across TierWeave

**Design proposal.** A contributor changing an attention kernel should be able
to find out whether training needs a new backward check, a serving replica
needs a new graph, and an existing session can keep its cache. These questions
also arise when a planner changes placement without editing any code. The
proposal applies [Agent Native](design.md#agent-native) and
[Benchmark Native](design.md#benchmark-native)
to both cases. It uses existing registrations, explicit groups and the
production scheduler. Changes can be inspected without live code replacement.
This proposal adds no runtime, public API or automatic deployment.

## What can be inspected today

| Starting point | Available evidence | What still needs an owner |
| --- | --- | --- |
| [Source maps](../../tierweave/README.md), [registration rules](design.md#register-extensions-with-their-owners) and [structure checks](../../scripts/check_structure.py) | Where an implementation lives, what it declares and which imports are legal | Which selected consumers depend on the changed behavior |
| [Configuration comparison](../public_interfaces.md#compare-declared-effects) | Changed scalar options, defaults, declared effects and timing | Resolve inheritance, per-block policies and concrete layouts |
| [Training preview](../public_interfaces.md#what-a-preview-contains) | Tasks, communication order, declared resource bounds and structural plan identity | Identify the actual executable and check [value and gradient semantics](../distributed_tensor_semantics.md) |
| [Inference planning](../inference_design.md#resource-preparation-and-admission) | Resource accounting for the supplied adapter and capacities | Resolve automatic backend choices at setup and validate live bindings |
| [Saved reports](../benchmarking.md#compare-saved-reports) | Comparable work, settings, conditions and measurements | Reconstruct a candidate independently and decide whether to adopt it |

## Compare two resolved alternatives

Keep a baseline and a proposed change. Resolve each through its normal owner
with the same workload and declared budgets. Preserve validation errors from
either side. If one side cannot be built, report the failing declaration and
the comparisons that could not run. A missing plan cannot establish equality.

1. **Locate the change.** Follow registered operation, component, parameter,
   invocation and group identities. Include source and build inputs for
   implementation changes even when the option values and task graph match.
   Use declared dependencies first. An observed access can expose an omission,
   while one successful trace covers only the path it exercised.
2. **Trace affected consumers.** Compare effective choices per mode, stage
   and participant. Follow the changed fact through its readers, derived
   tensors, executable bindings, communication and publication boundaries.
   Keep unchanged consumers visible with the evidence that permits reuse.
3. **Explain the required action.** For each affected object give its owner,
   before and after values, dependency path, reason, earliest safe boundary
   and required tests. Distinguish reuse, revalidation, rebuilding, migration
   or restore, and rejection. Record unknowns and the check that could settle
   each one. Respect the owner's current rebuild requirements even if a
   smaller change might eventually be safe.
4. **Check the proposal again at admission.** A policy can propose a placement,
   collective batch or request order from an immutable snapshot. The owner
   checks the current generation, available capacity and participants before
   reserving anything. A stale proposal must be recomputed or rejected.
   Keep experiment selection outside ordinary execution.

For large jobs, group identical findings by rank role and keep explicit
exceptions for different shards, routes or resources. Allow inspection down
to an individual rank and operation. Bound report size and retain a way to
retrieve omitted detail. Generate comparisons on demand. Preserve the
[distributed checks](../training_sharding.md#preserve-correctness-as-the-world-grows)
without adding a full plan exchange on every step or token.

When ranking eligible implementations for speed, use [matching measurements](../planning.md#feeding-measured-costs-into-task-scheduling)
for the shape, precision, layout and hardware. Report missing costs, honor
explicit selections and verify the result in the caller's schedule.

## What makes reuse valid

Record the facts each consumer depends on. Reuse existing owner checks
where they already establish the required property.

| Fact | Example of a change | What to check |
| --- | --- | --- |
| Logical identity and value semantics | An alias changes or a new attention implementation expects sequence shards | Check shared uses, axes and contribution rules before sharing updates or cache entries. |
| Committed version and contents | A new policy is published into storage with the same geometry | Protect old readers and qualify KV, packed weights and derived scales against the version and values they require. A no-update step can advance a version without changing moments. |
| Layout and ownership | Experts move between slots or a checkpoint is restored on a different mesh | Preserve logical coordinates. Move or reconstruct the matching maps, replicas and field slices before exposing them. |
| Physical binding | A pool is replaced, a view changes stride or an address is recycled | Check the owner instance, allocation lifetime, range and geometry. Retire old consumers before reuse. |
| Execution and implementation | A kernel body changes under the same operation ID | Recheck the selected implementation, precision, capture inputs and dependent executables. The structural `plan_id` excludes actions. |
| Algorithm and continuation state | An update rule, RNG replay policy or recurrent checkpoint changes | Require a compatible state schema and explicit continuation, conversion or reset policy from the owning application. |

For each dependency distinguish a value read on every invocation, a borrowed
storage binding, and a value embedded or derived during preparation. A new
value in a stable input buffer may be visible on replay while a scale computed
once from that value remains stale. Rebuild the scale and check its consumers.
An owner-maintained generation can shorten repeated checks only when all
relevant mutations advance it and replacement of the owner is detectable.
Keep the [existing native guards](../native_graphs.md#runtime-mechanism)
where such evidence is unavailable.

Test a layout change by swapping two equal-shaped experts with distinguishable
weights. Rebuild the consumer and route a known input to each logical expert.
Check the outputs against the original logical order. A stale slot map must
fail this test even if every address and shape still matches. For training,
also check which gradient and optimizer state each expert receives.

### Example across training and serving

Suppose a registered attention backend changes its packed weight format and
keeps the same parameter names and output shape.

- The component identifies the source coordinates, packing, precision and
  supported modes. Trace any [changed communication group](../component_backends.md#trace-a-components-communication-groups)
  to setup and binding. A decode-only replacement leaves a separately selected
  training implementation alone. A shared implementation also needs forward,
  backward and replay checks for the affected training modes.
- When packing is derived from unchanged canonical weights, regenerate the
  affected views and recheck graph bindings. Preserve compatible optimizer
  state. A changed authoritative layout instead requires a validated transfer
  or restore. Neither case permits overwriting a view with outstanding users.
- Check the cache producer, numerical contract, model version, positions and
  cache format independently. If compatibility is unknown, finish old sessions
  on their original engine. Where the application permits reconstruction,
  rebuild from inputs under the same committed version and verify continuation
  against a fresh prefill. Keep a rollout pinned to its original policy.

For example, the following is an illustrative finding for a decode-only
change. It shows what a person or agent needs to decide the next experiment.
It does not prescribe a serialization format.

```text
Affected use     Block 7 attention, decode, replica 1
Dependency       new packing order → prepared weights → borrowed graph input
Owner action     rebuild the pack and recheck the graph at adapter setup
Reusable         canonical weights and optimizer state, same logical coordinates
Unresolved       cache producer equivalence and native workspace
Next checks      fresh-prefill comparison, replay with new bindings, peak memory
```

## Development order and failure cases

Start with existing regression cases and add the smallest comparison that
helps a real caller. The [sharding work](../training_sharding.md#change-impact-cases)
is the first training application. Other owners can proceed independently.

| Proposed increment | Acceptance case |
| --- | --- |
| Compare declarations and resolved plans offline | An inherited and an explicit value can resolve identically. A changed implementation with an unchanged structural plan still requires executable checks. Explain both outcomes. |
| Extend each owner as it changes | Apply the [training lifecycle](../integrated_training.md#proposed-changes-across-the-training-lifecycle) and [inference stages](../inference_design.md#proposed-inference-development-stages) to real consumers. Reject a stale policy decision before it mutates state. |
| Exercise failure and recovery | Replay delayed completion, lost acknowledgement, a replaced worker and a stale binding. Check the last committed version, retained resources and who can safely resume. |
| Verify and retain decisions | Follow the [benchmark plan](../benchmarking.md#benchmark-native-development-plan). Reproduce a candidate from recorded inputs and retain failures as well as accepted results. |
| Evaluate optional resident experiments | Only after independent verification works, measure whether keeping state resident saves iteration time. Count reset, drain and revalidation costs. Keep a clean restart available. |

For a coordinated change, distinguish the proposed version, the committed
decision and each participant's readiness to resume. A missing acknowledgement
after commit leaves readiness uncertain. Do not infer rollback or issue a
second update. Quarantine affected resources and coordinate recovery if
completion cannot be established. Keep this reasoning at existing transition
boundaries, outside the per-operation path.

Use small CPU state machines to enumerate event orders and replay them against
the real owner with controlled completions. Include a deliberately broken
transition such as freeing a buffer on submission. An independent assertion
must detect it. Real transport progress, numerical behavior and device
completion still need their own checks.
