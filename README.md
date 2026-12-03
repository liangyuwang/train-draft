# TierWeave

TierWeave combines a shared heterogeneous execution runtime with a PyTorch
training engine. It provides explicit parameter ownership, bounded offload and
dependency-driven execution. It is implemented from `main`; it does not depend
on the repository's other development branches.

The implementation separates **what exists**, **where it lives**, and **when it
executes**. There are no model-size, expert-count, or named-architecture presets.
Unique parameter identities and execution invocations are separate: repeated
uses share parameter storage, while each use contributes computation,
activations and gradients.

## Implemented components

| Component | Concrete implementation |
| --- | --- |
| Resident weights (scheme 1) | GPU compute weights; device FP32/BF16 gradient storage or CPU FP32 accumulation; owner-only FP32 master/state independently placed on CPU or GPU |
| Streamed weights (scheme 2) | Per-parameter policy, bounded pinned staging, weight leases, forward/backward reload under one version |
| Mixed residency | Both policies in the same store and training step |
| Optimizer placement | CPU/GPU master and optimizer state choices, bounded component transfers, accepted owner updates and versioned weight publication |
| Optimizer extension | Common lifecycle with registered elementwise/reduction/matrix phase composition; built-in AdamW and Muon |
| Bucketized ZeRO-1 | Whole-parameter buckets; configurable subgroup sharding with synchronized state copies across subgroups, or full-replica-group sharding by default |
| Planned memory layout | Shared contiguous replica arenas, compact owner state arenas and bounded reusable host/device transfer slots |
| Activation policy | Per-block recompute/retain, with separate streamed-weight caches, reader retirement and declared saved-state budgets |
| CPU/GPU overlap | Dedicated compute, H2D, D2H, communication and optimizer CUDA streams, plus CPU workers |
| Dependency safety | Device event waits, actual completion before CPU consumers, bounded windows and explicit versions |
| Distributed safety | Certified cross-rank launch order, independent device communication queues and collectively negotiated serial fallback |
| Pipeline parallelism | Explicit stage-ordered rank paths, 1F1B, offload, owner updates and P2P compiled into one graph |
| Parallel contracts | Module participant groups and whole-parameter replica groups supplied independently; legacy mesh conversion |
| Placement | Profile-driven contiguous stage partitioning under memory constraints, shared-parameter affinity and whole-parameter owner balancing |
| Profiling | Measured-cost database, resource simulator, host traces and opt-in staging/lock/CUDA transfer-lane timings |
| Configuration and inspection | Registered controls, declared capabilities, structured candidate validation and immutable plan previews |
| Precision contracts | Per-block storage policies and resolved records, adapter compute/communication recipes, FP32 global clipping statistics |
| Fused operation interface | Block phase contracts join PP/update planning, with registered completion adapters and certified resource admission; no bundled fused kernels |
| Recovery primitives | Drained-boundary owner-sharded state serialization and validated restore |
| Reference GPT | Replaceable component/block/model factories, default pre-norm GPT, causal SDPA/eager attention, and explicit training boundaries |
| Module parallelism | EP token dispatch/combine and CP causal Attention using native PyTorch operations, with declared training communication protocols |

Separate streams permit overlap; they do not create bandwidth or guarantee that
all transfers are hidden. Link contention, kernel occupancy and the available
dependency window determine actual performance.
See [communication concurrency](docs/communication_concurrency.md) for capability
negotiation, initialization requirements and the limits of automatic overlap.

## Package structure

The Python package and distribution name are `tierweave`.

```text
tierweave/
  core/               Graph, tensor, weight, storage and communication contracts
  runtime/            Executor, CUDA backend, process groups, memory and weights
  compiler/           Generic rank-graph certification and inert plan descriptions
  configuration/      Option schemas, validation and capability metadata
  modeling/           Reference GPT and replaceable mathematical components
    gpt/components/   Functional packages: attention, ffn, norm, embedding and head
  training/           Training API and functional packages (see training/README.md)
    engine/           Step lifecycle, phase guards, plan cache and agreement
    state/            Parameters, gradients, optimizer storage and publication
    planning/         Training placement, bucket ownership and storage planning
    compilation/      Block/update lowering and complete step graph construction
    pipeline/         Ordinary/VPP builders and 1F1B schedule policies
    policy/           Engine options, offload and precision resolution
    inspection/       Metadata previews, candidate validation and capabilities
    optimizers/       Optimizer contracts, registry and numerical update rules
    adapters/         Functional/recomputing PyTorch adapter and GPT partitioning
  profiling/          Measured-cost database and resource simulation
examples/             Planning, single-device, DP, PP and integrated offload examples
tests/                Dependency, storage, planning and optional numerical tests
scripts/check_structure.py  Standard-library-only static architecture checks
docs/                 Contracts, package ownership and validation boundaries
```

Shared execution mechanisms live in `runtime`; training policy stays in
`training`. `WeightStore` owns compute-weight storage and leases, while the
training `ParameterStore` composes it with gradients, owner masters and optimizer
state. `training.adapters.FunctionalBlock` consumes a shared `WeightView` and
training block/gradient protocols rather than importing a concrete store.
Training layouts project generic storage arenas and CPU communication routes;
the runtime does not require gradients, master weights or optimizer state.
Generic graph certification lives in `compiler`; 1F1B scheduling and PP/update
ordering remain training-specific.

Importing the shared packages or `modeling` does not load `training`. Training
contracts, adapters and planners are imported directly from their owning
training packages. The [training source map](tierweave/training/README.md)
lists responsibilities and file entry points. Public `tierweave.training`
exports remain stable; internal imports use the owning leaf module. This package
includes a small reference GPT; inference engines and RL are not implemented.
The [future inference and KV cache agreement](docs/inference_design.md) records
model reuse, explicit cache access, cross-layer sharing and ownership boundaries.

`ParallelTopology` receives a neutral group registry and explicit pipeline paths.
Adapters declare module participants; parameter records independently declare
replicas and optimizer owners. `ParallelMesh` remains a compatibility constructor.
See [parallel contracts](docs/parallel_contracts.md) and the metadata-only
[module-group example](examples/inspect_module_groups.py).

Optimizer sharding scope is independently configurable with
`plan_bucket_layout(optimizer_shard_groups=...)`. Each subgroup owns a sharded
set of complete parameters' master/state copies; corresponding owners synchronize
gradients across subgroups. The full parameter replica group still determines
the training update and loss normalization. See the executable metadata example
in [optimizer sharding scope](docs/optimizer_sharding.md).

PP also supports [static interleaved virtual chunks](docs/pipeline.md#virtual-pipeline-chunks).
Chunks share one rank's storage and offload windows; `V=1` preserves ordinary
1F1B. The first VPP version requires microbatches divisible by physical PP degree.
The [profile-driven planner](docs/planning.md#virtual-pipeline-planning) chooses
unequal chunk sizes under shared physical-rank memory budgets. Its immutable
`PipelineLayout` also supports manual boundaries. Run the metadata-only
[planning and certification example](examples/inspect_virtual_pipeline.py) with
`python -m examples.inspect_virtual_pipeline`.

[Optimizer algorithms](docs/optimizers.md) declare their state and computation
phases; placement, transfer scheduling and versioned commits remain in the framework.

Use explicit subpackage APIs:

```python
from tierweave.core import TensorSpec
from tierweave.runtime import Executor, Residency, TorchBackend
from tierweave.training import (
    EngineConfig, Invocation, ParameterPlacement, ParameterStore, PipelineConfig, TrainingEngine,
)
from tierweave.training.adapters import FunctionalBlock
```

The top-level `tierweave` package exposes only the small graph API. See
[package structure](docs/package_structure.md) for module ownership and dependencies.

## Reference GPT

```python
from tierweave.modeling.gpt import GPTConfig, GPTComponents, build_gpt

model = build_gpt(
    GPTConfig(vocab_size=4096, hidden_size=256, num_heads=8),
    GPTComponents(attention="sdpa", mlp="swiglu", norm="rms_norm"),
)
```

Registered names or directly supplied factories provide embedding, attention,
MLP, norm and output projection implementations. Ordinary block/model factories
can change residual structure, mix layer implementations, or own cross-layer data flow. Existing
libraries can be used through the same interfaces. The default GPT uses learned
embeddings, SDPA, GELU MLP, RMSNorm and an untied linear head. LayerNorm and its
Liger implementation have been removed. Components are organized by function,
with one file per mathematical family; dense MLP and MoE live under `ffn` while
retaining the `mlp` selection slot. See the [component source map](docs/component_backends.md).
`training.adapters.gpt_invocations` uses declared execution boundaries or wraps
the whole model, without introducing training dependencies into modeling. See
[the GPT component guide](docs/gpt.md) and [training example](examples/train_gpt.py).
See [EP/CP module implementations](docs/module_parallelism.md) for already-sharded
input contracts, parameter replicas and distributed training integration.
These are ordinary Attention/MoE components: explicit module declarations feed
the existing group and communication contracts through the training adapter.

Optional FlashAttention-2/4, Transformer Engine CP, Liger, ScatterMoE, SonicMoE,
DeepEP + DeepGEMM, FlashComm and FLA Gated DeltaNet
implementations use the same component interface and `use_components` selection.
TE CP requires explicit DualChunkSwap inputs and its dedicated training adapter.
Each implementation declares supported mode/precision combinations, forward and
backward arithmetic guarantees, and communication group requirements. These
can be listed without loading PyTorch or kernel dependencies:

```sh
python -m examples.list_components --mode training
python -m examples.list_components --kind norm --json
python -m examples.list_components --mode training --input-dtype bfloat16 --output-dtype bfloat16
```

See [component backends and capabilities](docs/component_backends.md) for
properties, installation and explicit selection. Inference remains unimplemented.
Explicit `bind_component_contract` selections feed the existing training
precision profiles and validate final weight storage and runtime tensors;
selection does not cast tensors or enable automatic precision alignment.

## Configuration and plan inspection

Registered controls cover prefetch depth, gradient-transfer and optimizer
windows, collective coalescing, finite checks, gradient clipping, retained-state
admission and the pinned staging budget. Defaults and validation are
shared with the existing engine/store; the registry exports schema, CLI and JSON
interfaces. Declared capability status is separate from validation evidence and
does not probe installed hardware or runtime dependencies.

```python
from tierweave.training import get_training_registry, validate_training_candidate

schema = get_training_registry().describe()
report = validate_training_candidate({"engine.prefetch_depth": 1})
# report.status is "needs_context" until a TrainingDescription is supplied.
```

With explicit rank/parameter/boundary metadata, candidate validation compiles the
same PP/offload graph and returns an immutable plan preview with a stable ID,
effective dependencies and communication order. Its storage bounds and supplied
duration estimates do not establish actual peak memory or throughput. No
automatic tuning or training execution occurs. See
[public interfaces](docs/public_interfaces.md) for a mixed-residency PP example,
custom registries and capability/validation contracts.

Per-block placement and precision are resolved together by `BlockConfig` and
`apply_block_config` before allocation. Plans record actual CPU/device storage,
framework arithmetic and optional adapter compute/communication declarations.
Global norm statistics use FP32 without requiring FP64 device support. See
[precision configuration and adapter contracts](docs/precision.md).

## Static validation without a training environment

Use an existing Python interpreter to inspect source without importing the
framework:

```sh
python3 scripts/check_structure.py
```

The script uses the standard library to parse and compile source without
executing it, resolve internal imports and exported names, reject dependency
cycles and layer violations, and detect eager PyTorch imports. It does not run
tests, examples or training, install dependencies, or create an environment.
The original feature notes recorded source-only validation, with their
configuration/preview examples left unexecuted in those development sessions.
See [validation](docs/validation.md) for the recorded checks and their limits;
static consistency does not establish numerical execution or performance.

Python 3.10+ is the supported package target; PyTorch 2.5+ is an optional runtime
dependency. API compatibility, numerical correctness and performance still need
validation against the selected PyTorch/CUDA/NCCL versions. Nothing here downloads
PyTorch.

## Run later in an existing training environment

```sh
# CPU correctness/debugging, if PyTorch is already available
python -m examples.train_toy --device cpu --residency mixed
python -m examples.train_gpt --device cpu --residency streamed

# GPU reference integration: scheme 1, scheme 2, or a mixture
python -m examples.train_toy --device cuda --residency resident --dtype bfloat16
python -m examples.train_toy --device cuda --residency streamed --dtype bfloat16
python -m examples.train_toy --device cuda --residency mixed --trace trace.json
python -m examples.train_toy --device cuda --residency mixed --profile-runtime --trace runtime-trace.json

# Two local GPUs, dense DP and bucket optimizer owners
torchrun --standalone --nproc-per-node=2 -m examples.train_distributed --gpus-per-node 2

# PP + owner-sharded updates, with a residency policy for each stage
torchrun --standalone --nproc-per-node=2 -m examples.train_pipeline_offload \
  --pp 2 --gpus-per-node 1 --residency resident,streamed
```

These commands target a provisioned runtime; they are not evidence of GPU
execution in the development environment. See [validation](docs/validation.md).

## Integration boundaries

`TrainingEngine` composes a block sequence on every pipeline stage with repeated
parameter uses, mixed residency, gradient accumulation, owner reduction and
publication. Adding `PipelineConfig` selects the integrated 1F1B path. A global
`ParameterPlacement` registry defines each unique key's stage, replica group,
canonical norm owner and optional optimizer subgroup owners; each rank supplies
only its local blocks and store. `FunctionalBlock`
accepts one Tensor input and
output and pure buffer-free modules. Each block selects `recompute` or `retain`;
retained graphs use resident weights or a separate shared streamed-weight cache.
See [activation policies and budgets](docs/activation_policy.md). Other model graphs,
mutable buffers and activation offload need another adapter; the task runtime is not
restricted to this adapter.

`PipelineGraphBuilder` supports explicit forward/backward callbacks and a
`StageGraphLowerer` extension for fine-grained tasks. The integrated engine uses
that extension to emit offload and compute tasks into the same graph as P2P,
then adds updates using a joint communication order. It never runs a nested
executor inside a callback. Arbitrary MoE routing still requires an explicit
adapter; its `Invocation.communication` declares whole forward/backward protocols
for the joint planner, including replay when selected. The global block registry
and scheduling policy are explicit; callbacks may not hide collectives. Existing
primitives include variable-split all-to-all, reduce, broadcast and batched P2P.
The bundled EP module supplies reference routing with native all-to-all and
per-expert computation; specialized grouped-GEMM kernels remain external.

Placement chooses contiguous partitions and keeps all uses of a shared parameter
in one stage; cross-stage parameter replicas are not automatically synthesized.
Optimizer communication uses contiguous whole-parameter buckets with
reduce/broadcast and, for replicated state, an owner-group all-reduce;
reduce-scatter/all-gather is not implemented. Build a
`BucketLayoutPlan` before `ParameterStore.from_plan` to allocate final arenas and
derive optimizer ownership together. Incremental registration retains singleton
buckets. See [bucket layout and ZeRO-1](docs/bucket_layout.md) for allocation,
copy boundaries and arbitrary named module-internal group interfaces.

Optional [collective coalescing](docs/collective_coalescing.md) groups compatible
DP calls through the scheduler. `EngineConfig(coalescing_mode="safe")` preserves
declared producer and consumer boundaries; `"ready"` permits shared completion.
The default is `"off"`. Batch limits, all-rank agreement and backend capability
checks precede execution; unsupported environments retain the original calls.

See [integrated training](docs/integrated_training.md),
[architecture](docs/architecture.md), [package structure](docs/package_structure.md),
[placement](docs/planning.md), and
[pipeline integration](docs/pipeline.md) for contracts and extension points.
See [runtime profiling](docs/runtime_profiling.md) to distinguish CPU copies,
lock waits, gradient accumulation, transfer-lane durations and window dependencies.

Custom compute/communication kernels can use the
[fused operation contract](docs/fused_operations.md). Launch order, task stream
and full completion are represented separately, with explicit backend support
and cross-rank certification required before execution. Its original
implementation validation consisted of source inspection and static compilation;
that work did not execute fused kernels or runtime regressions. See the
[validation record](docs/validation.md) for subsequent checks and remaining limits.
