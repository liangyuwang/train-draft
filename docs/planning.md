# Placement and scheduling

`tierweave.training.planning` provides the public placement and owner-assignment
API; placement lives in `training/planning/placement.py`, and bucket/storage
planning in `training/planning/buckets.py`. Training profile contracts live in
`training/planning/profiles.py`; `training/planning/cost_model.py` supplies typed
segment summaries, affinity validation, transfer costs and shared-window
accounting to both ordinary PP and VPP.
The planners retain their own search policy and schedule-liveness aggregation.
Existing imports from `tierweave.planning` and its leaf modules remain valid
through lazy compatibility exports; new callers use `tierweave.training.planning`.
The model separates
unique parameter storage from execution invocations. There are no built-in
assumptions about layer count, model size, expert count, or a named model family.

## Profiles and units

All sizes are **bytes**, all times are **seconds**, and bandwidths are **bytes per
second**. Supply profiles for local work after any EP/TP partitioning. An
`InvocationProfile` is one execution site; several sites may reference the same
`ParameterProfile.id`. This is how repeated use is represented without counting
the weight storage multiple times.

`ParameterProfile` records:

- Compute weight and accumulated gradient bytes.
- Compute-weight storage dtype (`weight_dtype`, default `float32`), used by both
  planners to budget independent typed transfer-slot families.
- Persistent CPU optimizer state bytes, including the master weight when used.
- Measured optimization time and temporary GPU optimizer workspace bytes.

`InvocationProfile` records:

- Unique invocation ID and referenced parameter IDs.
- Forward/backward service times for the selected input shape and recomputation
  policy. Include local communication that cannot be overlapped with that work.
- Retained activation bytes per outstanding microbatch, temporary workspace,
  and output bytes at a potential PP boundary.

The planner cannot infer activation memory from parameter size. Profiles must
include retained inputs, intermediate state and outputs appropriate to the
chosen block adapter. Shared storage must be accounted for consistently by the
profiler. Model-internal state and nonparameter buffers are the caller's
responsibility.

## Concrete placement

`partition_pipeline(parameters, invocations, config, schedule_factory=...)` performs dynamic
programming over **contiguous, nonempty** invocation partitions. It minimizes
the largest estimated per-microbatch stage service time under per-stage GPU
memory limits. Deterministic cut-point tie breaking makes results reproducible.

The schedule factory is a required keyword argument. It receives the stage and
microbatch counts and returns the training `PipelineScheduleView` contract. The
caller supplies the current training policy explicitly:

```python
from tierweave.training.planning import partition_pipeline, search_pipeline_plans
from tierweave.training import make_1f1b_schedule

placement = partition_pipeline(
    parameters, invocations, config, schedule_factory=make_1f1b_schedule,
)
candidates = search_pipeline_plans(
    parameters, invocations, configs, schedule_factory=make_1f1b_schedule,
)
```

These planners live in training because their costs and liveness describe
forward/backward work. They retain an explicit schedule input rather than
constructing a policy internally. Concrete 1F1B operations live in
`training.schedules`, while the view contract lives in
`training.schedule_contracts`. This refactor adds no inference placement
algorithm.

Every reference to a shared parameter must stay in the same stage. A cut through
the first-to-last use span is forbidden. This conservative rule avoids silently
creating cross-stage replicas without gradient synchronization. General
cross-stage sharing is expressible in the lower-level task graph, but its
replication and synchronization are not automatically synthesized here.

The current planner models CPU optimizer state, GPU accumulated gradients, and
either resident or streamed compute weights. Set
`PlacementConfig.residency[parameter_id]` to `"resident"` or `"streamed"`;
unspecified parameters are resident. Mixed policies are supported.

GPU peak memory is budgeted as:

```text
unique resident weights
+ unique accumulated gradients
+ streamed weight windows
+ unique streamed weights cached for retain blocks
+ all live microbatches' retained activations
+ compute workspace
+ optimizer workspace windows
+ fixed workspace reserve
```

Streamed weight windows reserve the largest invocation's uncached working set
**per dtype**, summed across dtype families and multiplied by `streaming_slots`.
Streamed keys used by
any retain block occupy a separate deduplicated step cache. Slots include the current working
set and prefetched windows. This bound assumes the runtime actually limits the
number of simultaneously held windows. Optimizer workspace conservatively sums
the declared per-parameter bounds for the stage, multiplied by `optimizer_slots`;
the largest single parameter cannot bound a bucket containing several parameters.
Profiles must include any padding from packed optimizer state schemas. Both
compute and optimizer workspace are included
because they may execute concurrently.

The activation count comes from the generated synchronous 1F1B schedule. Early
stages retain more microbatches than late stages; activation memory does **not**
automatically shrink in inverse proportion to PP degree. Allocator fragmentation,
CUDA/NCCL allocations, model buffers, and unrelated tensors require an explicit
`fixed_workspace_bytes` reserve.

CPU optimizer bytes are reported **before DP owner sharding**. CPU compute-weight
backing bytes are reported separately for all parameters, including resident
weights whose CPU backing is retained by the runtime. These quantities are not a total
host-RAM budget: pinned staging pools, inputs, checkpoints and operating-system
memory need separate limits.

These shared bounds also apply to ordinary PP: compared with the earlier model,
mixed-dtype windows and multi-parameter optimizer buckets can require more
declared memory and cause previously accepted tight budgets to be rejected.
The ordinary planner still omits explicit PP boundary buffers; include those in
its fixed reserve. The VPP planner reports its separate conservative boundary
budget below. The two planners intentionally retain their different liveness
aggregation and search objectives.

## Virtual pipeline planning

`partition_virtual_pipeline(parameters, invocations, topology, config,
schedule_factory=...)` chooses contiguous, nonempty chunks for an explicit
physical topology and virtual chunk count. Pass `VirtualPipelineConfig` and
`training.make_interleaved_1f1b_schedule`. Every physical rank hosts the same
number of chunks; invocation counts, byte sizes and service times may differ.
No parameter is split, and all uses of a shared parameter stay in one chunk.

The result contains a canonical `PipelineLayout`, chunk stop offsets (`cuts`),
per-stage forward/backward costs, and a memory report for every physical rank.
Feed `plan.layout` and `plan.stage_costs` into `PipelineConfig`, or into
`TrainingDescription.pipeline_layout` and `stage_costs` for inspection. Adapters
still declare actual boundary shapes, parameter replicas and module groups.
The planner does not infer those contracts from profiles. See the runnable
[metadata-only example](../examples/inspect_virtual_pipeline.py).

Unlike ordinary stage partitioning, all chunks on one physical GPU share one
`rank_memory_bytes` limit. Accounting sums their persistent weights, gradients
and retained caches, then adds shared windows and workspace. Streaming windows
use the largest local working set **per dtype**, multiplied by
`streaming_slots`. Retained activations and input buffers use the maximum byte
size of all occupants of each physical activation slot in the supplied schedule.
Boundary accounting additionally reserves the receive window and conservatively
counts possible outbound payloads for the entire step; it can overestimate
actual peak usage.

Supply endpoint `input_bytes` explicitly. Optimizer scratch is conservatively
bounded by the sum of local per-parameter workspace profiles per optimizer slot;
profiles must include padding from the packed bucket's state schema. Targets,
weight publication buffers, input conversions, allocator fragmentation,
CUDA/NCCL storage and unprofiled workspace need `fixed_workspace_bytes` or an
equivalent deduction from the available limit. The memory report is a bound on
the **declared model**, not proof that an arbitrary runtime configuration fits.

This planner currently models device-resident accumulated gradients and CPU
authoritative master/optimizer state, with resident or streamed compute weights.
Those modeling assumptions are narrower than the runtime's placement options.
Profiles describe a representative path after module-level partitioning and are
repeated across PP paths; use conservative bounds when paths differ. CPU state
bytes are reported before replica-owner sharding. The planner neither selects
EP/TP mappings nor changes parameter ownership.

Selection minimizes the full forward/backward schedule's estimated critical
path, with declared H2D/PP costs and overlap fractions. It excludes DP reduction,
the optimizer tail, resource-admission delays and shared hardware contention.
Retained-cache loading is amortized across microbatches. Missing bandwidth for
nonzero traffic is rejected. Supplied `stage_costs` also guide the deterministic
communication ordering; manually constructed layouts without costs retain the
unit-forward/double-backward heuristic.

Small spaces are exhaustively evaluated. Above `max_candidates`, the planner
uses a work-balanced seed and bounded deterministic sampling. Check
`search_complete`, `evaluated_candidates`, and `total_partitions`: an incomplete
search does not establish the best partition or prove infeasibility.
`PipelineSearchLimitError` distinguishes an unsuccessful bounded search from
`InfeasiblePlacementError`. `evaluate_virtual_pipeline(..., cuts=...)` validates
manual boundaries using the same model. `search_virtual_pipeline_plans` compares
explicit V/config candidates on the same topology and microbatch workload.
There is no automatic profiling, experiment loop or repartition during a step.

## Communication cost model

Set `InvocationProfile.activation_policy` to `recompute` or `retain`. Uncached
streamed weights are charged one H2D load for forward and one for backward per
invocation, even when shared across recomputed invocation sites. Streamed keys
used by retain blocks are cached once per step and shared by every invocation
using those keys. `h2d_bytes_per_microbatch` reports recurring uncached traffic;
`retained_weight_bytes` reports both cache capacity and the once-per-step load.
Its estimated time is amortized across microbatches on the forward side. Supply
forward/backward service times and activation storage for the selected policy;
the planner does not derive replay cost from module types. See
[activation policies](activation_policy.md) for runtime admission boundaries.

PP boundary cost assumes equal activation and activation-gradient byte sizes.
Traffic at both stage boundaries is charged, and both participating stage
endpoints account for that cost. This is conservative accounting, not an exact
network simulation. Measured `h2d_overlap_fraction` and
`pipeline_overlap_fraction` can discount exposed transfer time. Their defaults
are zero. A bandwidth required by nonzero traffic must be supplied explicitly;
missing bandwidth is never treated as an infinitely fast link.

`PlacementPlan.estimated_step_seconds` evaluates the logical 1F1B dependency
critical path using these service times. It excludes DP gradient/weight
synchronization and the optimizer tail, and does not resolve shared NIC/PCIe
contention across stages. It must not be presented as measured tokens/s.
Use `tierweave.profiling.simulate` on a lowered task graph to model explicit
shared-resource contention, then calibrate with runtime traces on the target
hardware.

## Feeding measured costs into task scheduling

The public `tierweave.profiling` package exports the measurement database
and simulator; their implementations are `profiling/database.py` and
`profiling/simulation.py`. They inspect core graphs and have no runtime or
training-store dependency.

`tierweave.profiling.ProfileDatabase` stores explicit measurements keyed by
operation, concrete input shapes/dtypes, and caller-specified context attributes
such as hardware identity and recompute mode. Measurement sources remain
separate: `CUDA_EVENT`, `CPU_WALL`, `HOST_OBSERVED`, and `EXTERNAL` observations are
never averaged together.

`record` updates duration EWMA, mean/min/max, sample counts, and the maximum
observed memory peak. Unmeasured peaks stay `None`. Maximum observed memory is
evidence from those runs, not a proof that an unseen input cannot require more.
Peak scope must remain consistent within a signature; use attributes to
distinguish workspace-only and whole-operation memory measurements.

`attach_estimates(graph, task_id_to_profile_key, source=...)` returns a new graph
with only the selected `Task.estimated_seconds` values replaced by measured
EWMA estimates. Task actions, resource claims, and dependencies remain intact.
A `task_id -> ProfileBinding` map can choose a different source for each task.
Missing signatures raise an error instead of fabricating a duration.

The executor's host-observed spans include queueing, waits and host polling.
Using those spans as device service costs is rejected by default and requires
`allow_host_observed=True`. For CUDA event measurements, the caller must select
the relevant device stream and exclude unrelated queued work or dependency
waits when the intent is to measure isolated service time. The database neither
adds synchronization to training nor collects device timings automatically.

`save(path)` atomically writes versioned JSON; `load(path)` checks schema, source,
sample counts, finite durations, shape types and duplicate entries. These APIs
require only the standard library and never download a profiler or environment.

## Comparing PP candidates fairly

`search_pipeline_plans(parameters, invocations, configs, schedule_factory=...)` ranks feasible
candidates by the estimated schedule time. For fixed microbatch shape and all
other parallel dimensions, it requires the following to remain constant:

```text
microbatches × data_parallel_degree     # global training work
pipeline_stages × data_parallel_degree # worker allocation
```

Infeasible memory/affinity candidates are skipped. Invalid profiles and missing
bandwidth fail explicitly. The returned ranking inherits the cost model's
limits; it is not a fully automatic production topology selector.

## Synchronous pipeline schedule

`tierweave.training.make_1f1b_schedule(stages, microbatches)` returns a
`PipelineSchedule` containing:

- `per_stage`: warmup, steady-state 1F1B, and cooldown operations.
- `dependencies()`: local order plus cross-stage forward and backward edges.
- `topological_order()`: a deterministic legal global ordering.
- `max_live_microbatches(stage)`: the retained activation-window bound.

Each `PipelineOperation` has a stage, microbatch and `Phase`, with a stable ID
such as `stage2.mb3.backward`. Every microbatch executes forward and backward
exactly once at every stage. Validation checks this and detects dependency
cycles. All operations within one step use the same parameter version. The
caller lowers cross-stage edges into matched send/receive actions; this API
alone does not launch distributed communication or mutate weights.

## Optimizer ownership

For planned training storage, use `plan_bucket_layout` to form compatible
whole-parameter buckets first, balance bucket owners across replica domains,
and assign contiguous arena regions. Its immutable result supplies placements
and allocation metadata to `ParameterStore.from_plan`. Details and the explicit
capacity-rejection policy are in [bucket layout](bucket_layout.md).

`assign_optimizer_owners(parameters, ranks, ...)` assigns complete parameter
optimization units to explicit **global ranks** using deterministic
largest-first balancing. It supports CPU state-memory limits and balances either
state bytes or measured optimizer computation time. It never cuts a matrix into
element ranges. The caller must provide ranks from the parameter's actual
replica group. The assignment is a greedy heuristic; rejection under tight
memory limits does not prove that every possible packing is impossible.

## Dependency executor and simulator

`Task` snapshots dependency IDs and resource claims. `TaskGraph` has explicit
data edges and a predetermined communication sequence. Validation augments the
graph with that sequence and checks for cycles before execution. A communication
task cannot jump ahead merely because its local inputs are ready sooner.

`Executor` uses backend events to submit work as soon as dependencies can be
expressed safely. CUDA consumers may wait on events in their stream; CPU
consumers must observe actual completion. Resource claims are held through
completion, and task results remain alive until all consumers have submitted
and captured their inputs. Host-observed trace spans are not CUDA kernel timing.

`ThreadBackend` runs Python actions for orchestration tests and waits any tracked
asynchronous work before completing a task. It does not emulate CUDA streams.
`simulate` instead models one server per lane and explicit shared-capacity
claims without calling actions. Use measured durations and resource claims;
neither an extra stream nor an extra lane creates physical bandwidth.

The following commands are for later execution; they are not part of the
current static-only refactor validation:

```sh
python -m examples.plan
python -m unittest discover -s tests -p 'test_planning.py' -v
python -m unittest discover -s tests -p 'test_executor.py' -v
```

These commands do not install an environment, but they do execute framework
code. For the current source-only workflow, use only
`python3 scripts/check_structure.py`. See [package structure](package_structure.md)
for the public imports and [validation boundaries](validation.md) for remaining
runtime checks.
