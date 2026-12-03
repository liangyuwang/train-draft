# Pipeline parallelism and CPU offload in one training graph

`TrainingEngine` composes parameter residency, optimizer ownership, pipeline
parallelism and data parallelism. Resident weights (scheme 1), streamed weights
(scheme 2), and mixtures of the two use the same stage compiler and update
compiler. FP32 master parameters and optimizer state belong to each parameter's
designated owner and independently select CPU/device storage, defaulting to CPU.
Device masters require resident compute weights. GPU optimizer work remains an
explicit part of the graph; see [component placement](cpu_offload.md).

Pipeline degree one uses this same engine with an empty boundary list. Changing
pipeline degree changes stage placement and the communication graph; it does not
select a separate training loop or a separate optimizer implementation.

## Model and placement contracts

Each rank provides its local `Invocation` sequence and `ParameterStore`, plus
the same global `PipelineConfig` metadata as every other rank:

```python
from tierweave.core import TensorSpec
from tierweave.runtime import Communicator, Executor
from tierweave.training.adapters import FunctionalBlock
from tierweave.training import (
    EngineConfig, Invocation, ParameterPlacement, ParameterStore, PipelineConfig, TrainingEngine,
)

engine = TrainingEngine(
    store,
    local_invocations,
    Executor(backend),
    communicator=Communicator(groups),
    config=EngineConfig(prefetch_depth=2, optimizer_window=2, max_grad_norm=1.0),
    pipeline=PipelineConfig(
        boundaries=activation_specs,
        parameters=global_parameter_registry,
        gradient_boundaries=gradient_specs,  # Optional; defaults to activation_specs.
    ),
)
```

Every `ParameterPlacement` identifies a key, pipeline stage, replica group,
actual global owner rank, full tensor shape and compute-weight dtype. The
registry includes parameters absent from the current rank. Replica groups must
stay inside one pipeline stage; their optimizer owners must be actual group
members. A shared parameter has one key and may be used repeatedly within that
stage. Sharing one parameter across pipeline stages is currently rejected.

With a `BucketLayoutPlan`, use `layout.placements` for this registry; the engine
derives parameter and bucket orders from the plan and rejects conflicting
orders. Bucket dependencies include every member's last backward contribution
and old-version readers. See [bucket layout](bucket_layout.md).

For legacy singleton registration, the registry order is the default global
parameter order. A caller can supply
`parameter_order` explicitly, containing every registry key exactly once. For a
chain, reverse the order of each parameter's earliest forward use: this reflects
when its last backward contribution arrives, including repeated uses. Local
replicas must not independently reorder collectives based on observed readiness.

Boundary `TensorSpec` values describe one local microbatch. Different boundaries
can have different dimensions. The functional engine requires matching activation
and gradient shapes and dtypes at each boundary: autograd returns input gradients
in the input dtype. Different wire dtypes need explicit casting in a custom
stage lowerer. Parameters, costs and shapes are metadata;
the compiler does not assume a fixed layer size or model family. The supplied
placement is validated and scheduled; automatic model partition search is a
separate planning concern.

`FunctionalBlock` adapts pure, buffer-free, single-input/single-output Tensor
modules with per-block `recompute` or `retain` policies. The default recomputes
forward during backward; retain consumes the saved graph with a protected weight
lease. See [activation policy](activation_policy.md) for memory admission and
streamed-cache behavior. The module is a
blueprint. `ParameterStore` composes runtime `WeightStore` storage with training
gradients and owner state. The adapter receives a core `WeightView` and uses the
`GradientSink` protocol for version checks and accumulation; it does not import
the training store. Arbitrary
Python model control flow, dynamic boundary shapes, cross-stage tied weights and
hidden collectives inside a block require a different explicit adapter.

## Scheduling and dependencies

`FunctionalStageLowerer` expands every local PP operation into the shared
`TaskGraph`: input/target staging, parameter staging, H2D copies, forward or
recomputed backward, gradient accumulation and CPU buffer retirement. It does
not run a nested executor. `PipelineGraphBuilder` adds the stage-level 1F1B
schedule and matched activation/gradient sends and receives around those tasks.

`train_step` reuses bounded, engine-local graph templates and supplies fresh
per-step inputs, versions, loss adapters and stream events. `TaskGraph` caches
action-free dependency metadata; the executor advances a ready queue as work
is submitted and completed, retaining backend and resource admission checks.
`compile_step` still builds an independent graph for explicit compilation and
inspection. These mechanisms share the same lowering and lifetime rules.

`UpdateGraphBuilder` consumes each parameter's last backward producer and all
of its old-version reader-release tasks. It adds owner reduction, optional global
statistics, required state transfers, optimizer computation, authoritative
CPU/device commits, weight publication and version commits. The same builder
serves PP=1 and PP>1. The following diagram shows the default CPU-master/state
path with device gradient accumulation:

```mermaid
flowchart LR
    F[Weight stage and H2D] --> C[Forward or backward]
    C --> R[Old-version reader release]
    C --> G[Last gradient contribution]
    G --> D[Reduce to owner]
    D --> N[Global finite check and optional clipping]
    B[Local backward phase complete] --> S
    S[CPU state stage and H2D] --> O[GPU optimizer]
    D --> O
    N -->|When clipping| O
    O --> H[D2H update]
    H --> A[Apply FP32 master on CPU]
    R --> A
    N --> A
    A --> P[Publish compute weights to replicas]
    P --> V[Commit local versions]
    V --> W[Final world version fence]
```

The joint communication planner orders PP transfers, replica reductions,
statistics, publication broadcasts and the final fence together. Its abstract
reduction readiness follows a stage's final backward; ready PP transfers receive
priority during ordering. Local dependencies still identify the precise last
contribution for each parameter. A single deterministic host launch order
avoids incompatible per-rank collective and P2P launch orders. After collective
capability negotiation, independent device queues may overlap; same-queue
completion, buffer dependencies and local publication order remain enforced.
Global statistics and the final commit fence remain completion boundaries.
See [communication concurrency](communication_concurrency.md) for serial fallback.

H2D, D2H, model compute, communication and optimizer work use separate execution
lanes. CUDA events and tracked communication work carry dependencies across
streams. CPU actions wait for actual completion before reading copied data or
retiring a buffer; a queued CUDA wait alone does not make a CPU read safe.
Receive-window reuse similarly waits for activation and weight-lease retirement.

Prefetch depth and optimizer windows bound concurrency, and the host staging
pool enforces a byte limit. They are scheduling constraints rather than a claim
that all communication is hidden: achievable overlap depends on link bandwidth,
kernel duration, device resources and the selected placement. When optimizer
state is offloaded, its GPU staging starts only after the local backward phase,
including the final shared-parameter contributions and CPU accumulation tasks.
Device optimizer scratch slots are capacity declarations at initialization;
they allocate on lease and release storage after their device consumers and DMA
complete. The state remains owner-sharded and Muon runs once per complete owned
parameter. Different buckets still pipeline state H2D, Muon computation and
direction/new-state D2H within the configured update/publication window.

With clipping, optimizer compute additionally waits for the global norm.
Without clipping, the default CPU-authoritative path may compute speculative
GPU candidates after its local phase gate; authoritative commits still wait for
finite acceptance, reader retirement and the step's commit dependencies.
Device-master/state component updates wait for acceptance before preparing
their inputs. Device-resident authoritative state remains resident; temporary
component packets are separately allocated on lease. These gates preserve the
existing PP/replica communication order and add no new collective.

The default two-bucket optimizer window exposes pairwise overlap. Three distinct
buckets simultaneously performing H2D, computation and D2H require at least
three in-flight bucket slots under the current whole-update/publication gate.
Larger windows admit more temporary storage. A released device slot no longer
holds its tensor allocation, although the CUDA allocator may cache that memory
for subsequent work; no `empty_cache()` is required between phases.

Every microbatch uses the same parameter version for that step. Publication
waits for the necessary old-version readers even on nonowner replicas. The final
world fence follows old-version PP work, local commits and cleanup. A successful
`train_step` therefore returns only after ranks can enter the next version.

Explicit alternatives can be registered with
`register_phase(name, invocations=None, *, config=None, block_plans=None)` and
selected through `train_step(..., phase=name)` or `compile_step(..., phase=name)`.
Names are unique and registration requires a healthy, drained engine. Phases
preserve parameter storage and the retained streamed-key set; their host/device
slot requirements must fit the initial reservation. No storage is resized at
selection time. See [reusable schedules](scheduling.md) for cache identity,
configuration snapshots and phase admission.

## Normalization, finite checks and clipping

Replica gradients are summed to the designated owners. The loss scale is
explicit and must describe the global objective. For this example's squared
error sum:

```text
dense_DP = world_size / PP
global_batch = dense_DP * microbatches * local_microbatch_size
loss_scale = 1 / (global_batch * final_output_width)
```

Only the last stage evaluates the loss. Stage zero supplies microbatch input
tensors, the last stage supplies target tensors, and intermediate stages supply
`Microbatch(None, None)` placeholders. For PP=1 the local microbatch supplies
both. All ranks supply the same number of microbatches and the same loss scale;
only the last stage receives a `loss_fn`.

Global statistics count each reduced gradient on its unique optimizer owner.
Finite-only validation combines one FP32 nonfinite flag with world MAX; it does
not calculate a norm. Clipping uses one world SUM of FP32
`[sum_of_squares, nonfinite_flag]`, then computes
`min(1, max_grad_norm / (sqrt(sum_of_squares) + 1e-6))`. CPU and device owners
scan their reduced gradients where stored, in partial tasks grouped by bucket
and final block contribution. Shared keys are counted only at their final use.
Each partial waits for its bucket's final accumulation and reduction, allowing
independent CPU work and device scans on the `AUX_COMPUTE` stream to overlap other
blocks' backward work. Per-location scalar merges join these partials; no
per-block collective is added. Packed buckets and existing PP communication
order may still delay a partial and are not changed by this split.
If any global bucket has CPU
gradients, only device summary scalars move to CPU for merging and the world
collective; all-device plans reduce their summaries on the device. Nonfinite
gradients or squared-norm overflow reject the update. Clipping covers all stages
without counting DP replicas twice. The clipping
coefficient is applied in FP32 optimizer math before computing an AdamW or Muon
update; BF16 gradient storage is not clipped in place. Authoritative CPU/device
master and optimizer-state mutations wait for global acceptance. A failed execution marks
the engine unusable; rebuilding/recovering collectively is required before
issuing further communication.

## Preflight and example

Before the first distributed step, provide a world-sized Gloo control group.
Preflight uses `tierweave.compiler` to check the combined communication
manifests and expanded rank graphs, including implicit communication order
edges. The 1F1B schedule and the PP/reduction/publication plan remain in
`tierweave.training` because they encode training dependencies. It validates operation
matching, metadata agreement and cross-rank dependency cycles before launching
the planned training work. Every distributed step with an explicit mesh first
exchanges the selected phase, version, microbatch count and cached certification
generation. Missing certificates or differing generations trigger a collective
full preflight; matching cached selections reuse the certificate. This allows
admitted phases and microbatch counts to select different cached templates while
preserving common collective participation. Placement and incompatible memory
requirements still require rebuilding storage and the engine.

The initial control group is retained and must remain the same object on later
calls; it remains caller-owned. Legacy communicator adapters without a mesh
retain their fixed-manifest path and do not support named phase switching.

`examples/train_pipeline_offload.py` constructs unequal-width local stages with
deterministically identical replica initialization. Whole-parameter buckets
receive balanced owners drawn from their actual stage DP group before arena
allocation. `--bucket-kib` sets the FP32 gradient-byte target; zero selects a
small target appropriate for this example. `--residency` accepts
one policy or one comma-separated policy per stage; `mixed` keeps alternate
blocks resident and streams the others. The example holds global batch size
fixed across topology choices and derives the local microbatch size from DP.

The following commands are for a future machine with PyTorch already available.
They were not executed as part of this code-only implementation.

CPU/Gloo: emulate four logical nodes, two pipeline stages and two dense replicas:

```bash
torchrun --standalone --nproc-per-node=4 -m examples.train_pipeline_offload \
  --device cpu --gpus-per-node 1 --pp 2 --residency resident,streamed \
  --widths 16,24,12 --global-batch-size 64 --microbatches 4 --verify
```

CPU/Gloo: PP=1 with mixed residency uses the identical engine entry point:

```bash
torchrun --standalone --nproc-per-node=2 -m examples.train_pipeline_offload \
  --device cpu --gpus-per-node 1 --pp 1 --residency mixed --verify
```

Two physical GPU nodes, four processes per node, PP=2 and four dense replicas;
run on both nodes with a shared rendezvous address and the corresponding node
rank:

```bash
torchrun --nnodes=2 --nproc-per-node=4 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29500 \
  -m examples.train_pipeline_offload --device cuda --gpus-per-node 4 --pp 2 \
  --residency mixed,streamed --global-batch-size 64 --microbatches 4 \
  --dtype bfloat16 --optimizer muon
```

`--optimizer muon` uses complete matrix Muon updates and AdamW for vectors.
`--verify` requires float32 and AdamW. After the first step's final version
fence, it gathers owner FP32 masters and compares them with a full CPU serial
AdamW step over every dense replica's inputs. The reference uses the same global
loss scale and clipping rule, and also compares the global mean loss. Reporting
and verification use the Gloo control group after the training graph completes;
they are diagnostics, not additional optimizer communication inside the DAG.

No performance claim follows from static checks. Numerical comparisons,
multi-process deadlock checks, CUDA lifetime checks and overlap profiling still
need an existing CPU/Gloo or CUDA/NCCL execution environment.
