# Pipeline graph runtime

The 1F1B schedule, pipeline graph builder, stage lowerer and joint PP/update
planner belong to `tierweave.training`. They encode backward and update
semantics. Generic dependency ordering and rank-graph certification belong to
`tierweave.compiler`; tensor/mesh contracts belong to `core`, and process
groups and communication execution belong to `runtime`.

`PipelineGraphBuilder` lowers a synchronous ordinary or interleaved 1F1B schedule to an
executable rank-local `TaskGraph`. It handles warmup, steady state, drain,
activation sends/receives, backward-gradient sends/receives, and a step-version
fence. It uses the same `Executor`, `TorchBackend`, and `Communicator` as the
offload engine. Importing or compiling these plans does not require PyTorch.

The compiler supports both explicit runtime callbacks and **compile-time stage
lowering**. The latter expands stage-local input copies, resident/streamed weight
loads, recomputation, gradients and releases into the same task graph as PP
transfers. An enclosing training compiler attaches optimizer reduction, update
and publication nodes to that graph. There is no nested executor or separate
stage-local step boundary.

It does not automatically trace or partition an arbitrary PyTorch module, infer
boundary shapes, or synthesize an expert router. Those remain explicit model
and placement descriptions.

## Integrated training engine

`TrainingEngine` accepts `PipelineConfig` to combine stage-local functional
blocks, resident/streamed weights, PP transfers, owner updates and publication.
Each rank supplies only its local store and invocations, together with the same
global parameter registry and boundary specifications:

```python
from tierweave.core import TensorSpec
from tierweave.training import EngineConfig, Microbatch, ParameterPlacement, PipelineConfig, TrainingEngine

# All ranks construct the same tuples from the model/placement description.
# Each ParameterPlacement(key, stage, group, owner_rank, shape, dtype) describes
# one complete optimization unit, its actual replica group and global owner.
pipeline = PipelineConfig(
    boundaries=global_activation_specs,      # tuple[TensorSpec, ...], PP - 1 entries
    gradient_boundaries=global_gradient_specs,
    parameters=global_parameter_registry,   # tuple[ParameterPlacement, ...]
)
engine = TrainingEngine(
    local_store, local_invocations, executor,
    communicator=communicator,
    pipeline=pipeline,
    config=EngineConfig(prefetch_depth=2, optimizer_window=2, max_grad_norm=1.0),
)
result = engine.train_step(
    local_microbatches,                     # sequence[Microbatch]
    last_stage_loss_fn_or_none,
    loss_scale=global_loss_scale,
    control_group=gloo_world_group,
)
```

Only the first stage supplies `Microbatch.input`; other stages may use `None`.
Only the last stage supplies targets and a scalar `loss_fn`. Thus an intermediate
stage can use `Microbatch(None, None)` placeholders with the globally agreed
microbatch count. All ranks use the same parameter order, defaulting to registry
order. Parameters shared by several local invocations have one registry key;
cross-stage shared parameters require a separate synchronization design and are
rejected by this adapter.

The functional engine uses matching activation/gradient shapes and dtypes at
each boundary. Unlike custom stage callbacks, it does not implicitly cast a
gradient to a different wire dtype; an adapter that changes communication dtype
must emit that conversion explicitly.

The engine calls `FunctionalStageLowerer` during compilation and appends the
shared optimizer compiler's tasks. It assigns one communication order across PP,
parameter reductions, optional global gradient statistics, publications and the
final commit fence. This is a launch order; independent device queues may
overlap after capability negotiation. Before the first distributed run, its Gloo preflight checks
the global configuration, manifests and fully lowered cross-rank dependency
graph. One executor submits the resulting graph. Compilation does not constitute
a numerical or performance validation of that graph.

For inspection without execution, `engine.compile_step(...)` returns a
`CompiledStep` with `graph`, `manifest`, `pipeline_plan`, `joint_plan` and a global
configuration `certificate`. The `pipeline_plan` retains its PP compilation
metadata; use `CompiledStep.graph` and `manifest` for the complete reordered
training step, including offload updates and the version-commit fence.

## Virtual pipeline chunks

Set `PipelineConfig.virtual_chunks=V` to use static interleaved 1F1B. The physical
`ParallelTopology` and its process groups remain unchanged. Logical stage
`c * P + p` belongs to physical stage `p` on each PP path, where `P` is physical
PP degree and `c` is the local chunk index. For `P=4, V=2`, rank-stage 0 owns
logical stages 0 and 4; the forward boundary 3 → 4 wraps from physical stage 3
to physical stage 0. A parameter's `stage` now denotes its **logical** stage.

The schedule requires equal positive chunk counts on all ranks, nonempty
chunks of complete blocks, and `microbatches % P == 0` when `V > 1`. Chunk sizes,
parameter counts and execution costs may differ. Boundaries can be selected
automatically from profiles or supplied explicitly. `V=1`
preserves the existing schedule, task identities and communication manifests,
including arbitrary positive microbatch counts. `P=1, V>1` is supported with
local boundary edges and no self-send, but provides no pipeline speedup.

`core.PipelineLayout` is the immutable logical/physical mapping shared by
planning, engine, PP lowering and joint communication certification. To specify
boundaries manually, declare each rank's ordered chunk invocation IDs once:

```python
# Two physical stages, one path, two chunks per rank:
# forward model order: block0 -> block1 -> block2 -> block3.
from tierweave.core import PipelineLayout

layout = PipelineLayout(
    topology,
    virtual_chunks=2,
    chunks=(
        (("block0",), ("block2",)),          # global rank 0
        (("block1",), ("block3",)),          # global rank 1
    ),
)
pipeline = PipelineConfig(
    boundaries=(boundary_0_1, boundary_1_2, boundary_2_3),
    parameters=global_parameter_registry,   # logical stages 0, 1, 2, 3
    layout=layout,
)
# Rank 0 passes invocations [block0, block2]; rank 1 passes [block1, block3].
# Each rank creates ONE store, engine and executor for all its local chunks.
storage_layout = plan_bucket_layout(
    parameter_layout_specs, topology.groups(),
    rank_stages=layout.rank_stages,
    bucket_target_bytes=bucket_bytes,
)
```

For arbitrary rank ordering or multiple paths, `layout.stages_for_rank(rank)`
resolves hosted logical stages. Legacy `PipelineConfig(virtual_chunks=..., chunks=...)`
inputs remain supported and resolve to the same contract and certificate.
Replica groups must
belong to the corresponding physical stage; module participation groups retain
their explicit adapter contracts. Block communication plans list the same
flattened invocation order as each rank's chunks. Parameter sharing within a
chunk is supported; using a parameter from another chunk is rejected. Complete
matrix shapes and unique optimizer owners are unchanged for both Muon and AdamW.

`RankLoweringContext` owns one `begin_step` and the shared dependency state for
retained-weight lifetime, weight prefetch and gradient transfers. The rank's
single store owns their buffers and the optimizer window. Activation slots are shared
across chunks; reuse waits for the former occupant's actual CPU retirement.
The declared saved-activation bound sums each physical slot's largest possible
chunk occupant, then adds retained weights once. It is a conservative payload
bound and excludes boundary buffers, inputs and kernel workspace. Gradient
receive buffers use a separate shared two-operation window.

The VPP compiler builds one physical-rank compute order and matched transfer
events before assigning communication ordinals. PP wraparound, adapter calls,
parameter reductions and publication join the existing global certification
and serial/concurrent backend policy. Gradient reductions remain chunk-ready;
publication ordering conservatively waits for all chunks on its replica ranks.
CPU-offloaded optimizer state is staged only after all local chunks and records
retire. Local FP32 norm statistics retain their final-gradient dependencies;
global clipping and one version commit apply to the entire step.

`TrainingDescription(pipeline_layout=layout, stage_costs=costs, ...)` uses the same
contract for offline preview; legacy `virtual_chunks` and `chunks` remain accepted.
Low-level `PipelineGraphBuilder(..., layout=layout, stage_costs=costs)` accepts
`lowerer={logical_stage: lowerer}` or a corresponding `StageCallbacks` mapping.
Its task maps use `(logical_stage, microbatch)` keys for `V>1`, and retain integer
microbatch keys for `V=1`. Use `make_interleaved_1f1b_schedule(P, M, V)` to inspect
`per_rank`, `per_stage`, `max_live_on_rank()` and `activation_slots()` without a
tensor runtime. Bucket layouts with multiple hosted stages use schema 6; ordinary
layouts retain their existing schema 5 signatures.

## Automatic chunk boundaries

`training.planning.partition_virtual_pipeline` chooses contiguous nonempty chunks of
whole invocations from supplied profiles. It evaluates the full logical F/B
schedule critical path and checks the combined memory of every physical rank,
including all of that rank's chunks. Shared-parameter affinity forbids cutting
between uses of the same parameter. It does not force equal block counts.

```python
from tierweave.training.planning import VirtualPipelineConfig, partition_virtual_pipeline
from tierweave.training import make_interleaved_1f1b_schedule

plan = partition_virtual_pipeline(
    parameter_profiles, invocation_profiles, topology,
    VirtualPipelineConfig(
        rank_memory_bytes=device_budgets,  # global rank -> available device bytes
        microbatches=8, virtual_chunks=2,
        bandwidth=measured_bandwidth,
    ),
    schedule_factory=make_interleaved_1f1b_schedule,
)
pipeline = PipelineConfig(
    boundaries=selected_boundary_specs,
    parameters=selected_parameter_registry,
    layout=plan.layout,
    stage_costs=plan.stage_costs,
)
```

The adapter derives boundary TensorSpecs and parameter replica/owner declarations
at the chosen `plan.cuts`; these are not inferred from byte counts or group names.
The same selected layout supplies bucket planning's `rank_stages` and rank-local
invocation order. Explicit `evaluate_virtual_pipeline(..., cuts=...)` validates
manual cuts with the same model; `search_virtual_pipeline_plans` compares supplied
V/window candidates for the same topology and microbatch workload.

`plan.search_complete` reports whether all legal cuts were evaluated. Beyond
`max_candidates`, the planner uses a work-balanced seed and deterministic samples;
it does not claim optimality. An unsuccessful incomplete search raises
`PipelineSearchLimitError`, distinct from infeasibility under an exhaustively
checked model. Planning occurs before storage allocation and graph certification;
changing boundaries during a step is not supported.

`stage_costs` are shared per-logical-stage F/B estimates. The VPP communication
ordering consumes these values; without profiles it retains its F=1/B=2 fallback.
They participate in the immutable config and cross-rank certificate. Whole block
task durations remain their own invocation estimates, so stage summaries are not
added a second time in the functional lowerer.

See [the planning model](planning.md#virtual-pipeline-planning) for budget details
and explicit limitations. Profiles are caller-supplied; this does not run an
automatic profiler or claim measured throughput.

VPP reduces pipeline bubbles at the cost of more chunk boundary traffic and
different activation lifetimes. It does not reduce CPU staging bytes by itself.
The existing executor admission limit (`max_in_flight`) can introduce additional
waiting when more chunk tasks share a rank. Its effect must be measured together
with offload windows and memory budgets; VPP does not silently increase it.
The static graph tests establish scheduling contracts, not target-device speedup.
The runnable offload example accepts `--virtual-chunks`; its `--verify` mode
compares against serial AdamW using FP32 norm and the same clipping epsilon.

For an existing four-GPU single-host environment, this small synthetic example
exercises PP=4, V=2 (it does not download a model or data):

```bash
torchrun --standalone --nproc-per-node=4 -m examples.train_pipeline_offload \
  --device cuda --gpus-per-node 4 --pp 4 --virtual-chunks 2 \
  --microbatches 8 --global-batch-size 64 --residency mixed --verify
```

Opt-in two-rank numerical tests cover Gloo and, when available, NCCL, two cached
steps, mixed retain/recompute and window sizes 1/2:

```bash
TIERWEAVE_RUN_VPP_TESTS=1 python -m unittest discover -s tests -p test_vpp_runtime.py
```

## Stage adapter contract

```python
import torch.distributed as dist
from tierweave.compiler import certify_rank_graph, describe_rank_graph
from tierweave.core import SchedulingPolicy, TensorSpec
from tierweave.training import PipelineGraphBuilder, StageCallbacks

builder = PipelineGraphBuilder(
    mesh, rank,
    boundaries=[TensorSpec((batch, hidden_a), "bfloat16"),
                TensorSpec((batch, hidden_b), "bfloat16")],
    gradient_boundaries=[TensorSpec((batch, hidden_a), "float32"),
                         TensorSpec((batch, hidden_b), "float32")],
    communicator=communicator,
)
plan = builder.build(
    microbatches,
    StageCallbacks(forward=stage_forward, backward=stage_backward),
    input_fn=lambda microbatch: device_inputs[microbatch],
    loss_grad_fn=last_stage_loss_gradient,
)
backend = executor.backend
offers = [None] * mesh.world_size
dist.all_gather_object(offers, backend.communication_capability(groups), group=gloo_control_group)
concurrent = all(offer.supported for offer in offers)
backend.configure_communication(groups, concurrent=concurrent)
plan.graph.communication_concurrency = concurrent
plan.graph.scheduling = SchedulingPolicy(executor.capacities, executor.max_in_flight)
descriptions = [None] * mesh.world_size
dist.all_gather_object(descriptions, describe_rank_graph(plan.graph), group=gloo_control_group)
graph = certify_rank_graph(mesh, rank, plan.graph, dict(enumerate(descriptions)), plan.manifests)
executor.run(graph, outputs=(plan.completion_id,))
```

CUDA setup must establish capability before NCCL initialization; see
[communication concurrency](communication_concurrency.md). The integrated
`TrainingEngine` performs the negotiation and certification above automatically.

Every rank supplies the same mesh, boundary specifications, microbatch count,
and synchronization settings. Boundary shapes may differ between stages;
forward and backward dtypes can differ, but the corresponding shapes must agree.
Each payload is a single contiguous floating-point tensor. The model adapter
must make its returned boundary tensors conform to those specifications.

The first stage's `input_fn(microbatch)` runs on the H2D lane. It returns the
tensor that forward consumes; pinned input backing must remain unmodified until
the transfer completes. The last stage's `loss_grad_fn(ctx, microbatch, output)`
returns the normalized derivative with respect to the last stage output. No
global-batch or token normalization is inferred by the builder.

`forward(ctx, microbatch, input)` returns an activation. The adapter retains any
autograd or recomputation record keyed by microbatch. `backward(ctx, microbatch,
output_gradient)` returns an input gradient and retires that record. All calls
use one parameter version per step. Callbacks enqueue CUDA work on the current
task stream; they must not perform hidden distributed communication or optimizer
updates. For model blocks requiring expert routing, explicit EP operations must
be lowered into the schedule with agreed global communication order.

## Compile-time offload lowering

The integrated path passes a `StageGraphLowerer` instead of callbacks:

```python
plan = builder.build(
    microbatches,
    lowerer=stage_lowerer,
    synchronize_step=False,  # enclosing compiler supplies the update/version fence
)
# The enclosing compiler appends optimizer/commit work to plan.graph, assigns
# the joint communication order, and preflights that complete plan before run.
```

The lowerer implements these graph-construction methods:

| Method | Required emitted result |
| --- | --- |
| `setup(graph)` | Local initialization tasks, once per graph |
| `input(graph, task_id, microbatch, dependencies)` | Raw input Tensor at `task_id` |
| `forward(graph, task_id, microbatch, input_id, dependencies)` | Stage output Tensor at `task_id` |
| `backward(graph, task_id, microbatch, gradient_id, dependencies)` | Stage input-gradient Tensor at `task_id` |
| `loss_gradient(graph, task_id, microbatch, output_id)` | Normalized output-gradient Tensor at `task_id` |

These methods run during compilation. They add actual H2D, compute, D2H and CPU
tasks; they must not execute kernels or recursively run an executor. Each public
result transitively preserves the provided entry dependencies, including local
1F1B order. The builder validates that contract before execution. Prefetch tasks
may be ready before stage inputs arrive, while the kernels consuming those
weights still wait for both the activation and the weight-copy event.

`backward` can return a CPU retirement task ID. It completes only after old
weight leases and saved activation records have been released. The builder adds
that retirement dependency to activation and gradient window gates, and exposes
the mapping as `plan.retirement_ids`. This matters because backward kernel
completion alone need not imply that asynchronous CPU cleanup has run.

Callback and lowerer paths are mutually exclusive. When a lowerer is supplied,
separate `input_fn` and `loss_grad_fn` hooks are rejected because the lowerer owns
those nodes. Lowerers cannot inject unplanned COMM tasks. The enclosing compiler
must add any additional collectives together with global ordering and manifest
entries, rather than letting a local adapter issue them opportunistically.

## Why communication does not circularly wait

The compiler first builds a **global logical graph** containing local 1F1B
order, forward/backward dependencies and receive-window gates. At boundary
`s -> s+1`, let `W = min(PP - s - 1, microbatches)`. Steady-state forward
transfer `F(m + W)` and backward transfer `B(m)` become one atomic exchange.
The upstream rank submits `(send F, recv B)` and the downstream rank submits
`(recv F, send B)` in one `batch_isend_irecv` call. Both directions are posted
before the backend inserts completion waits on its communication stream.

Warmup forwards and drain backwards remain individual transfers. The compiler
also preserves each stage's local communication sequence, so a future receive
cannot be ordered ahead of the preceding outgoing send. A deterministic
topological order assigns communication identifiers before rank projection.

The rank-local graphs use those identifiers as their `communication_order`.
PP calls share their PP group's queue and retain FIFO completion dependencies.
Independent device groups may use separate streams while preserving the global
host launch order; explicit completion dependencies still govern data and slot
reuse. Serial fallback restores the single device communication completion
chain before certification. `CommunicationCall(operation="batch_p2p", transfers=...)` keeps
each exchange atomic during preflight and joint PP/update ordering. Each
`P2PMessage` declares direction, peer, shape and dtype; mismatched message order
or batch boundaries are rejected. Regression definitions cover short and long
microbatch schedules and batch dependencies on actual CPU slot retirement.

This removes a serialized wait between the two directions of an exchange. It
does not make all P2P traffic independent: an exchange still waits for its local
send tensor, receive slot and preceding ordered communication. Hardware overlap
and throughput require measurement in the target environment. See the
[NCCL grouped P2P contract](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/p2p.html).

`ProcessGroups.create(warmup=True)` initializes the process-group communicators
at setup. This allows later `batch_isend_irecv` calls by the two ranks participating
in a boundary exchange without relying on first-use collective participation by
every member of a larger PP group. Every peer/root is a **global** rank. The
Gloo graph certification checks signatures, shapes, dtypes, peer order, queue
dependencies and admission limits before execution. A manifests-only preflight
does not certify concurrent queues. Full certification is a setup/plan-change
operation, not a per-microbatch synchronization.

The runtime can overlap a stage's next compute operation with an earlier
activation send when the dependencies allow it. It does not assume that NIC,
PCIe or compute resources provide perfect physical overlap. CUDA/NCCL behavior
and end-to-end performance still need validation on the target hardware.

## Buffer lifetime and parameter-version safety

CUDA dependencies normally use stream events without blocking the host. That
alone does not bound memory: a host can allocate many future receive buffers
before their stream waits complete. The compiler therefore adds **CPU completion
gates** before reusing each stage's activation window. A gate becomes ready only
after the preceding microbatch in that slot has actually completed backward and,
on the lowerer path, its explicit CPU retirement has completed.
Gradient receives use a bounded two-window scheme. This permits useful prefetch
while preventing arbitrary allocation ahead of device execution.

Completion handles retain transfer buffers through actual device completion.
The executor retires outputs after all consumers are submitted. The final fence
depends on the last local backward, explicit CPU retirements and lightweight
completion tokens for every communication queue. It does not depend directly
on every earlier receive, which would keep all activations alive until the end
of the step. Retirement tasks
should return lightweight completion values rather than saved activation records.

By default a scalar world all-reduce follows local compute and transfer work.
A CPU completion gate then waits for its actual completion. `plan.completion_id`
is therefore the boundary for an external synchronous optimizer. Disable
`synchronize_step` only when an equivalent all-stage clipping/version-commit
fence is provided elsewhere. Shared parameters across stages need explicit
gradient ownership/reduction and weight publication in that external update
plan; the PP builder does not infer those relationships.

## Extending the compiler

`PipelineGraphPlan` exposes `forward_ids`, `backward_ids`, `input_ids`, `grad_ids`,
`output_ids`, `retirement_ids`, `completion_id`, per-rank communication `manifests`, the merged
`global_dependencies`, and its `global_communication` order. A stage compiler can
use the `StageGraphLowerer` protocol to emit a forward/backward subgraph directly,
preserving original entry/exit dependencies and buffer-lifetime gates. The
`global_dependencies` metadata describes the abstract PP graph; actual lowered
rank-local graphs also contain residency and cleanup dependencies. Joint global
cycle validation must include those lowered dependencies.
Adding distributed operations requires recompiling the **global** communication
order and manifests; inserting rank-local collectives opportunistically is unsafe.

## Executable example and validation status

In an existing environment with PyTorch, from the repository root:

```sh
torchrun --standalone --nproc-per-node=2 -m examples.train_pipeline --device cpu --verify
torchrun --standalone --nproc-per-node=2 -m examples.train_pipeline --device cuda --verify
```

The example uses different linear-layer widths at adjacent boundaries, saves
autograd contexts per microbatch, accumulates gradients, executes a version-fenced
SGD update, and optionally compares the first update with a serial CPU reference.
One rank owns one stage; the mesh's one-GPU nodes are logical for this demo and
can be on the same physical host. This demonstrates PP independently of the
offload store. It downloads and installs nothing.

The development machine has no PyTorch/CUDA training environment. The executed
standard-library regressions cover graph cycles, matching peer order,
buffer-window retirement, compile-time lowering contracts, boundary metadata,
automatic chunk planning and complete rank-graph certification. The metadata-only
example and `python3 scripts/check_structure.py` also run without installing
dependencies. Optional tensor and distributed tests are skipped locally;
numerical equivalence and CUDA overlap remain to be validated in the target
environment.
