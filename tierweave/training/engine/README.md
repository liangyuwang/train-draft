# Engine lifecycle

This package owns one `TrainingEngine` instance's phases, cache, version and
distributed selection protocol. Start at `train_step()` in [engine.py](engine.py).

| File | Responsibility |
| --- | --- |
| [engine.py](engine.py) | Construction, public properties and the step lifecycle |
| [benchmark.json](benchmark.json) | Declare local training step comparisons for the benchmark suite |
| [phases.py](phases.py) | Phase registration, setup/storage mutation guards and admission checks |
| [admission.py](admission.py) | Metadata-only storage signatures and prepared layout guards |
| [plans.py](plans.py) | Compile requests, unbound template cache and cache records |
| [communication.py](communication.py) | Capability negotiation, collective setup errors and graph certification |
| [coalescing.py](coalescing.py) | Typed DP batch bindings and participant agreement |

The private phase/plan/communication method groups share the engine's existing
state; they are not independent engines and do not import `TrainingEngine`.
Cached templates must not retain per-step inputs. Those inputs are attached by
[compilation/bindings.py](../compilation/bindings.py) after plan selection.

Phase admission resolves layouts, precision and transfer slots once. Warm steps
check adapter contracts and immutable storage descriptions without rebuilding
them. Single-owner local updates can reuse plans after compatible optimizer
scalar replacements. Multiple owners retain their [agreed base configuration](../../../docs/step_behavior.md#distributed-agreement)
and use step controls for schedules. Custom optimizers without an explicit structural
cache declaration and custom adapter validation hooks remain dynamically checked.
Retained-memory descriptions are bounded by `plan_cache_size` and keyed by phase
and microbatch count. Public capacity descriptions are defensive copies. These
caches contain metadata only; every step still participates in distributed
selection and validates live versions, leases and execution ownership.

Each phase owns a `StepBehavior`. Runtime `controls` resolve into fresh
`StepBindings.step_context`; they do not change template identity. All ranks
agree on effective values and the schema before execution. The phase's fixed
`update_parameters` policy selects the optimizer or no-update lowering.
See [step-dependent behavior](../../../docs/step_behavior.md).

Before executing an updating graph, the engine calls the state's
`prepare_optimizer_artifacts(step_context)` operation. State owns source
selection, independent samples and atomic installation; native compilation stays
in the runtime backend. Unchanged static controls reuse the prepared calls.

The engine consumes state, policy, pipeline and compilation interfaces. It does
not import inspection tools. Generic execution belongs to `runtime.Executor`.
Public entry points remain `tierweave.training.TrainingEngine` and
`tierweave.training.engine.TrainingEngine`; the package also retains legacy
configuration/step-record exports.

## Compare completed training steps

From the repository root, select a named comparison in [benchmark.json](benchmark.json)
with [the CLI](../../benchmarking/README.md#run-a-comparison).

```sh
python scripts/benchmark.py run tierweave/training/engine/benchmark.json --name weight_prefetch
```

This compares prefetch depths 2 and 4 separately against depth 1, with
weight offload enabled throughout. To compare just depths 1 and 2, call
the [training step workload](../../../benchmarks/workloads/training_step.py)
directly.

```python
from benchmarks.workloads.training_step import training_step_case
from tierweave.benchmarking import run_benchmark

case = training_step_case(
    workload="gpt", microbatches=4, batch_size=8, width=16,
    reference={"offload.weight": True, "engine.prefetch_depth": 1},
    candidate={"offload.weight": True, "engine.prefetch_depth": 2},
)
report = run_benchmark(case, [case.variable], warmup=2, repeats=5)
```

The [configuration helper](../../../benchmarks/workloads/_training_config.py)
accepts mappings or JSON objects for `reference` and `candidate`. It resolves
each side independently against the [registered defaults](../../../docs/public_interfaces.md).
Repeat shared overrides on both sides. Omit `reference` for the defaults.
Alternatively pass only `option` to enable one of the first three controls
below against its baseline. With no configuration arguments the shortcut
is `offload.weight`. Read `conditions.configuration.changes` for scalar
differences and their declared effects. `effective_changes` lists names
after resolving inherited FP32 storage. Identical effective settings,
unsupported controls and invalid joint precision/placement choices fail
before model allocation. A combined change measures its joint effect.

| Control | Workload behavior |
| --- | --- |
| `offload.weight` | Stream compute weights from CPU for forward and recompute. |
| `offload.grad` | Transfer each block's contributions and accumulate on CPU in FP32. |
| `precision.grad_storage_dtype` | Linear supports FP32 and BF16 device accumulation. GPT uses FP32 so the first update can establish identical state across schedules. |
| `engine.prefetch_depth` | Bound in-flight weight operations. Resident weights can still have release dependencies. |
| `engine.optimizer_window` | Bound concurrent update and publication slots. One bucket can change capacity without changing dependencies. |
| `engine.grad_transfer_window` | Bound pending gradient transfers. Changing this requires CPU gradient accumulation on at least one side. |

The default `linear` workload uses a square FP32 layer with bias. Its first
step produces gradients of 1/128 for the weights and 1/16 for the bias, exactly
representable in both storage formats. The next step measures mean squared
error on uniform inputs and targets in [-1, 1]. The `gpt` workload uses four
heads, SDPA, zero dropout and next-token cross entropy on two distinct seeded
batches of length eight. Choose a width divisible by four and a positive
`num_layers` (default 2). GPT initialization requires the default PyTorch
dtype to be `torch.float32`.

Both use one rank, FP32 compute weights, CPU AdamW master weights and moments,
and recomputation. The case builds invocation and layout declarations, applies
block policies, then uses [bucket planning](../planning/README.md) and
`ParameterStore.from_plan`. Each sample starts with a drained restore and a
fresh engine. The first update primes the plan. The measured second
`train_step` includes trace collection, transfers, forward, backward, update
and publication through completion. Each runner warmup repeats the same pair.
After the timer stops, each sample must show a complete task trace, a finite
loss, the expected storage and scheduling choices, plan reuse and version 2
with all weight leases retired.

The untimed observation checks each implementation against an unsplit model
using [PyTorch autograd and unfused CPU AdamW](../../../benchmarks/references/adamw.py).
This reference shares model kernels with training and checks the training
integration. Checks cover starting master weights, loss, gradients, moments
and updated master weights. BF16 gradients
must match the per-addition recipe exactly. Each versioned export must match
its new FP32 master exactly. Version and optimizer counters must reach two.
Completed task records check that streaming and CPU accumulation ran when
requested. Both paths must start the measured step with identical master weights
and moments.
Only the `drift.*` comparisons of final values across policies use the caller's
tolerances. Defaults are relative 1e-5 and absolute 1e-7, or relative zero
and absolute 0.001 when changing gradient dtype. The BF16 default is a
diagnostic budget for this small workload.
It can fail at other shapes or seeds even when both implementations are correct.

The executor records whether the two submitted steps reused their immutable
execution plan. For window-only changes, `window_effect` compares the actual
completion and launch dependencies and the nonempty slots in `staging_slots`.
It reports a mismatch and withholds speedup if neither changed. A changed
dependency or capacity alone does not demonstrate increased overlap.

`metadata.tensor_bytes` and `tensor_devices` describe the live persistent
tensors by role. `arena_bytes` counts the underlying arenas by physical
device including any padding. Their views are already included, so do not
add these totals together. `peak_bytes.host_staging` and `peak_bytes.device_staging`
are high-water marks of simultaneously leased bytes in the two staging pools
over that implementation's trials, including preparation steps. They exclude
unleased capacity and do not measure total allocator peaks. On CPU both
pools use host memory. A CPU run exercises the scheduling paths without
measuring a GPU link. This case excludes distributed reduction, handoff to
inference, and convergence. See the [coverage inventory](../../../docs/benchmarking.md).
