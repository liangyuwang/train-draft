# Engine lifecycle

This package owns one `TrainingEngine` instance's phases, cache, version and
distributed selection protocol. Start at `train_step()` in [engine.py](engine.py).

| File | Responsibility |
| --- | --- |
| [engine.py](engine.py) | Construction, public properties and the step lifecycle |
| [benchmark.py](benchmark.py) | Compare complete local training steps under a single change to placement or gradient precision |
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

Use [the CLI](../../benchmarking/README.md#run-a-comparison) or run the case directly.

```python
from tierweave.benchmarking import run_benchmark
from tierweave.training.engine.benchmark import training_step_case

case = training_step_case(option="offload.grad", microbatches=4, batch_size=8, width=16)
report = run_benchmark(case, [case.variable], warmup=2, repeats=5)
```

The baseline trains a square FP32 linear layer with bias on one rank.
Compute weights and FP32 gradients reside on the execution device. AdamW
master weights and both moments reside on CPU. The block recomputes its
forward during backward. Each candidate changes one [registered control](../../../docs/public_interfaces.md).

| Option | Candidate | Default cross-policy tolerances (relative, absolute) |
| --- | --- | --- |
| `offload.weight` | Stream compute weights from CPU for forward and recompute | 1e-5, 1e-7 |
| `offload.grad` | Transfer each microbatch's contributions and accumulate on CPU | 1e-5, 1e-7 |
| `precision.grad_storage_dtype` | Round the device gradient to BF16 after each FP32 addition | 0, 0.001 |

Each sample starts with a drained restore and a fresh engine. An untimed
first step uses one nonzero row to produce gradients of 1/128 for the weights
and 1/16 for the bias. Both storage formats represent these exactly. This
establishes nonzero AdamW moments and primes the plan for the same input shapes.
The measured second `train_step` uses fresh bindings and mean squared error
on fixed uniform inputs and targets in [-1, 1]. It includes host task tracing,
transfers, forward, backward, update and publication through completion.
Each runner warmup repeats the same pair of steps.

The untimed observation compares each implementation separately to eager
PyTorch derivatives and unfused CPU AdamW. Checks cover starting master
weights, loss, gradients, moments and updated master weights. BF16 gradients
must match the per-addition recipe exactly. Each versioned export must match
its new FP32 master exactly. Version and optimizer counters must reach two.
Completed task records check that streaming and CPU accumulation ran when
requested. Both paths must start the measured step with identical master weights
and moments.
Only the `drift.*` comparisons of final values across policies use the caller's
tolerances. The BF16 default is a diagnostic budget for this small workload.
It can fail at other shapes or seeds even when both implementations are correct.

`metadata.tensor_bytes` and `tensor_devices` describe the live persistent
tensors by role. `peak_bytes.host_staging` and `peak_bytes.device_staging`
are high-water marks of simultaneously leased bytes in the two staging pools
over that implementation's trials, including preparation steps. They exclude
unleased capacity and do not measure total allocator peaks. On CPU both
pools use host memory. A CPU run exercises the scheduling paths without
measuring a GPU link. This case excludes distributed reduction, handoff to
inference, and convergence. See the [coverage inventory](../../../docs/benchmarking.md).
