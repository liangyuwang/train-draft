# CUDA dependencies and migration map

This map locates TierWeave's current CUDA/NCCL assumptions for a future
Torch-compatible device port. It describes TierWeave's admitted configurations.
The prepared device boundary currently supports CPU and CUDA. Additional
accelerators need native operations as well as support declarations.

**Checkpointing is a CUDA-dependent migration boundary.** Its public RNG
selection, saved descriptors and restore checks still encode CUDA devices.
CPU-only checkpointing remains supported; see the
[checkpoint boundary](#checkpointing) below.

## Contents

- [Backend ownership rule](#backend-ownership-rule)
- [Runtime execution and memory](#runtime-execution-and-memory)
- [Communication and TP placement](#communication-and-tp-placement)
- [Modeling and fused adapters](#modeling-and-fused-adapters)
- [Checkpointing](#checkpointing)
- [Support declarations and remaining assumptions](#support-declarations-and-remaining-assumptions)
- [Maintaining this map](#maintaining-this-map)

## Backend ownership rule

Put new CUDA and NCCL integration code in the owning package's `backends/`
directory. Reuse an existing adapter when its contract and layer dependencies
allow it. This rule applies to benchmarking as well as runtime, modeling,
inference, training and communication.

- Backend adapters own native imports, availability and capability probes,
  device and transport binding, streams, events, synchronization, allocator
  counters and device-specific RNG operations. Load optional dependencies
  only when the caller selects the corresponding execution path.
- Shared code can describe supported devices, validate configuration syntax
  and consume prepared operations. Keep workload semantics, reference formulas,
  measurement policy and reporting with their owners. Keep imports, discovery,
  configuration inspection and ordinary CPU paths free of CUDA probes.
- Bind stable choices at preparation. Ordinary training and inference must
  avoid benchmark imports, repeated discovery and extra synchronization.
  Check live operands, leases, group lifetimes and current streams when used.
  Keep existing failure drains and completion checks before storage reuse.

[The structure check](../scripts/check_structure.py) flags direct `torch.cuda`
access, known CUDA kernel imports and private coalescing manager access
outside the owning packages' `backends/` directories throughout `tierweave/`.
[Benchmarking](../tierweave/benchmarking/backends/README.md) also restricts
direct `torch.distributed` access to its backends. Reading `torch.version.cuda`
is permitted. Review indirect library behavior separately.

**CPU exceptions observed with PyTorch 2.5.1.** With explicit
`torch.compile(..., backend="eager")`, the first CPU specialization can call
`torch.cuda.is_available()` and `torch.cuda.device_count()`. The next call in the local
check did neither. Synchronous and asynchronous [DCP writes](#checkpointing)
can also query CUDA availability in PyTorch's `FileSystemWriter`. These
upstream checks depend on the selected feature and PyTorch version.

## Runtime execution and memory

The [benchmark device adapter](../tierweave/benchmarking/backends/torch.py)
owns CUDA selection, index checks before narrowing, BF16 support, RNG isolation,
completion, current-stream events and process-wide allocator peak counters.
For an unqualified `cuda` request, event and allocator probes use the
concrete `metadata.device` supplied by the fixture when available. Explicit
ordinals must agree before the probe can access a stream or reset counters.
[Module](../tierweave/benchmarking/modules.py), [tensor](../tierweave/benchmarking/tensors.py)
and [group](../tierweave/benchmarking/groups.py) cases bind completion at preparation.
Group recipes declare `requires_bfloat16` for measured BF16 operands. These include
[communication](../tierweave/communication/group_inputs.py),
[parallel modules](../tierweave/modeling/gpt/components/parallel_inputs.py),
[cached attention](../tierweave/modeling/gpt/components/attention/inference.py)
and [low-precision projections](../tierweave/modeling/gpt/components/low_precision.py).
The runner checks support in the selected device scope before allocating
operands. High-precision CPU references skip the check.

The [group adapter](../tierweave/benchmarking/backends/torch_distributed.py)
borrows a caller-initialized Gloo group on CPU or NCCL group on CUDA.
NCCL agreement uses the group's bound device when present. For an unbound
group, supply a valid local ordinal or set the current device on each rank.
An invalid ordinal can use that current device to exchange an exclusion.
It cannot redirect a measurement. Agreement requires a working control
channel on every rank. The caller owns transport timeouts and recovery.
[Event timing](../tierweave/benchmarking/measurement.py) and
[resource observation](../tierweave/benchmarking/resources.py) are opt-in.
Resetting allocator peaks requires exclusive access to those counters.
CPU timing and metadata inspection do not probe CUDA. The
[prefix case](../examples/benchmarking/workloads/inference.py) uses the engine's completed
CPU outputs as its timing boundary. The [gradient storage case](../examples/benchmarking/workloads/gradient_accumulation.py)
uses the store's prepared external completion operation on the current stream.

| Source / entry | CUDA dependency or migration obligation |
| --- | --- |
| [backends/torch.py](../tierweave/runtime/backends/torch.py): `TorchBackend`, `_CudaCompletion` | Direct `torch.cuda` device contexts, streams and events; stream dependency waits, completion polling, cleanup and device timing. Same-stream wait elision uses native device/handle equality and retains the stream; submission-ordered polling stops at each stream's first unfinished event for that sweep. This is the native execution boundary, including communication queues. Preserve cross-stream waits, per-task completion and retained tensor lifetimes when replacing it. |
| [backends/placement.py](../tierweave/runtime/backends/placement.py): `parse_device`, `resolve_device`, `prepare_transfer` | Reject explicit ordinals that PyTorch would narrow. An unspecified CUDA index uses the current device. Live execution also checks availability and bounds. Transfers bind a device scope at setup and obtain completion on the caller's stream for each transfer. |
| [backends/device.py](../tierweave/runtime/backends/device.py): `get_device_capabilities`, `prepare_device_operations`, deferred operations | Inert CPU/CUDA capabilities, pinned staging, nonblocking copies and external event record/wait. Preparation retains owners and readers while completion is unconfirmed. A caller stream cannot discharge a failed private capture stream. |
| [backends/streams.py](../tierweave/runtime/backends/streams.py) | External CUDA stream validation, task-stream waits and failed-launch device drains. Training adapters own invocation lifetimes and decide when cleanup is required. |
| [backends/rng.py](../tierweave/runtime/backends/rng.py): `prepare_rng` and checkpoint helpers | CPU/CUDA-only RNG binding; `torch.cuda.get_rng_state`/`set_rng_state`, CUDA-index-based `fork_rng`, default CUDA generators and device-specific RNG byte-format validation. Recompute replay and checkpoint restore share these mechanics. |
| [backends/compilation.py](../tierweave/runtime/backends/compilation.py): `compile_environment`, `compile_artifact`, `run_compile_validation` | Native Inductor/Triton options, CUDA target/precision inspection, artifact device relocation and explicit CUDA device/current-stream scopes. Preparation completes the sample stream before releasing scratch. Training selects replica policy; the backend owns these native requirements. |
| [backends/graphs.py](../tierweave/runtime/backends/graphs.py): `prepare_cuda_graph`, `PreparedCUDAGraph` | Native CUDA capture, private scratch, explicit stable borrowed inputs/mutable resources, context/storage guards, replay and stream/event retirement. Owners admit the atomic calculation and preparation writes; the generic Executor is unchanged. Pending external buffer updates participate in retirement. Owned payload bytes exclude borrowed storage and are reported separately from unknown graph-pool allocation. |
| [inference/backends/computation.py](../tierweave/inference/backends/computation.py): `PreparedComputation` | Prepared native Linear/MoE/head variants, warmup operands, weight-version binding and graph lifetime. The GPT adapter supplies admitted implementation requests and weight names without calling CUDA capture. Reusable mathematical kernels remain in modeling backends. |
| [memory.py](../tierweave/runtime/memory.py), [host_memory.py](../tierweave/runtime/host_memory.py), [weights.py](../tierweave/runtime/weights.py), [parameter_layout.py](../tierweave/runtime/parameter_layout.py) | Pool and host arena sizing use `dtype.itemsize` independently of the default device. Allocation, pinning, storage layout, asynchronous copies and weight leases remain with these owners. Preserve completion before buffer reuse. |
| [profiling.py](../tierweave/runtime/profiling.py), [benchmarking/database.py](../tierweave/benchmarking/database.py), [executor.py](../tierweave/runtime/executor.py) | CUDA event timing originates in `TorchBackend`; collectors/exporters retain device timings separately from host spans. `MeasurementSource.CUDA_EVENT` explicitly identifies that measurement source. The profile database itself does not import CUDA or time kernels. |

The shared [device boundary](../tierweave/runtime/README.md#prepared-device-operations)
owns reusable pin/copy/event/RNG mechanics. The executor and training compiler
consume completion and lane contracts; mentions of CUDA in their documentation
do not make their graph algorithms CUDA kernels.

## Communication and TP placement

| Source / entry | CUDA/NCCL dependency or remaining assumption |
| --- | --- |
| [backends/torch_distributed.py](../tierweave/communication/backends/torch_distributed.py) | Inert NCCL/CUDA and Gloo/CPU mappings, explicit availability probes, process group validation and creation. `group_device` resolves placement without changing the current device. `transport_device` places Gloo buffers on CPU and checks the explicit CUDA endpoint against any bound NCCL device. |
| [orchestration/weight_handoff.py](../tierweave/orchestration/weight_handoff.py) | Setup checks participants and binds endpoint, wire and status placement separately, including Gloo control with NCCL data. Publication waits for P2P Work and completes copies before reuse, using that invocation's current stream on CUDA. Unconfirmed work retains wire storage. Unconfirmed copy retirement retains source readers. |
| [inference/backends/distributed.py](../tierweave/inference/backends/distributed.py): `DistributedInferenceBackend`, `native_distributed_fused_implementations` | Borrows the native execution group and shared NCCL/CUDA or Gloo/CPU binding. Fixed agreement and bounded serving-command buffers use runtime pools; host inspection joins each control collective before reuse. Idle command arrival uses a caller-owned public Store on CPU before tensor broadcast, without private group/store discovery. Bundled native TP/EP computation is synchronous on CPU or joined to the task's current CUDA stream; runtime records actual completion. This does not certify external kernels or background streams. |
| [inference/backends/pipeline.py](../tierweave/inference/backends/pipeline.py): `PipelineTransport` | Admits the prepared device through shared group-backend metadata; stage payload allocation uses runtime `TensorSpec`, transfers use registered P2P/broadcast and all native Work is tracked by COMM tasks. Group-wide setup precedes subset NCCL P2P. Inference graph policy contains no direct CUDA calls; its sequential schedule adds no overlap guarantee. |
| [collectives/common.py](../tierweave/communication/collectives/common.py): `register` | Generic PyTorch registrations read device conditions from `describe_group_backend`. Each operation still declares its allowed transports, dtypes and completion modes. |
| [collectives/all_gather.py](../tierweave/communication/collectives/all_gather.py), [collectives/reduce_scatter.py](../tierweave/communication/collectives/reduce_scatter.py) | Native into-tensor all-gather, differentiable all-gather and native reduce-scatter are registered for NCCL only. Explicit list-gather and all-reduce/slice alternatives have separate contracts; preserve their formulas and completion conditions. |
| [backends/nccl.py](../tierweave/communication/backends/nccl.py), [runtime/communication_policy.py](../tierweave/runtime/communication_policy.py), [runtime/distributed.py](../tierweave/runtime/distributed.py) | NCCL version and initialization evidence, `NCCL_LAUNCH_ORDER_IMPLICIT`, device ownership and queue admission. Overlapping checks share availability and version readings within one local admission. Execution takes fresh readings after preflight. |
| [backends/coalescing.py](../tierweave/communication/backends/coalescing.py), [collectives/coalesced.py](../tierweave/communication/collectives/coalesced.py) | The backend owns PyTorch's private `_coalescing_manager`, native batch submission and aggregate Work completion, including partial launch failure. The collective owns conditions and comparison semantics. |
| [runtime/backends/coalescing.py](../tierweave/runtime/backends/coalescing.py), [runtime/coalescing.py](../tierweave/runtime/coalescing.py), [training admission](../tierweave/training/engine/communication.py), [batch planning](../tierweave/training/engine/coalescing.py) | Runtime probes the manager and local NCCL routes for training admission. At submission it checks current tensors and storage intervals against the planned batch. The previous `runtime.coalescing.CoalescingCapability` import path remains available to serialized descriptors. |
| [TP attention](../tierweave/modeling/gpt/components/attention/softmax.py), [parallel_linear.py](../tierweave/modeling/gpt/components/parallel_linear.py), [parallel adapter](../tierweave/training/adapters/parallel.py) | Official TP linears receive the prepared device type for `DeviceMesh.from_group`. The mesh borrows the group. Gloo-specific sequence-parallel formulas remain with the operation. |

[Group validation](../tierweave/communication/backends/torch_distributed.py)
resolves WORLD and checks membership, rank order and transport at setup.
Prepared guards for native groups check the live world and local rank on
reuse. Other handles retain full revalidation. See the
[communication catalogue](communication_operations.md) for operation conditions.

Host tensors for [serving tokens](../tierweave/inference/serving/scheduler.py),
[command headers and bytes](../tierweave/inference/backends/distributed.py)
and [FlashInfer page indices](../tierweave/inference/backends/flashinfer.py)
use explicit CPU placement even when the ambient default device is CUDA.

The [serving connection backend](../tierweave/inference/backends/connection.py)
uses bounded JSON bytes over caller-established trusted CPU connections. It has
no CUDA dependency; the server's engine and distributed backends own device work and its
completion. DP routing also remains independent of native-device APIs.

Inference [execution](../tierweave/inference/engine/execution.py),
[graph construction](../tierweave/inference/engine/graph.py),
[logical cache state](../tierweave/inference/state/cache.py) and
[serving policy](../tierweave/inference/serving/README.md) consume these prepared
mechanisms. [Model guards](../tierweave/inference/adapters/guards.py)
validate the model contract while the execution backends own native operations.

## Modeling and fused adapters

Component factories and registrations describe supported devices, precision
and layouts beside each mathematical reference. [Modeling backends](../tierweave/modeling/backends/README.md)
load optional libraries on selection and own native kernel calls and checks.
The [device helper](../tierweave/modeling/backends/device.py) checks explicit
ordinals and caches up to 128 successful CUDA architecture readings by
provider and concrete ordinal. Ambient device selection and streams stay
dynamic. Model trials also use this helper for RNG isolation during
construction and completion before releasing borrowed resources.

Inference adapters own prepared FlashInfer instances and bind weight versions
until runtime completion. Paged Attention planning belongs to inference because
it consumes current page tables, lengths and phase.

GPT's automatic cached-Attention selection does not add CUDA operations to
modeling, the generic engine or logical KV management. The adapter resolves
choices before resource planning; the FlashInfer backend owns device/library
eligibility checks, stable buffers and native preparation. Metadata-only resource
previews do not probe hardware or import FlashInfer. Automatic decode graphs
use the same runtime capture/completion mechanism as explicit shapes, including
preparation failure quarantine and completion-safe retirement. See
[automatic selection and graph options](native_graphs.md#flashinfer-decode-and-prepared-computation).

| Implementation | Source | Current integration dependency |
| --- | --- | --- |
| FlashAttention 2 / 4 | [flash_attention.py](../tierweave/modeling/backends/flash_attention.py), [attention/softmax.py](../tierweave/modeling/gpt/components/attention/softmax.py) | Bind the selected native API at preparation. Check projected FP16/BF16 QKV and NVIDIA architecture at use. FA4 requires the operand's device to be current and validates the CuTe result. |
| FlashInfer paged attention | [inference/backend](../tierweave/inference/backends/flashinfer.py), [GPT adapter](../tierweave/inference/adapters/gpt.py) | The backend prepares native plans and stable metadata on the compute lane before model execution. An admitted local dense GPT can capture append and attention inside its full decode forward. Pinned staging follows upload completion. Plan reuse checks exact lengths and ordered pages. Logical page allocation and commit belong to inference state and engine. |
| FlashInfer FP8/NVFP4 projections | [low-precision backend](../tierweave/modeling/backends/flashinfer_linear.py), [GPT adapter](../tierweave/inference/adapters/gpt.py), [projection helper](../tierweave/modeling/gpt/components/utils.py) | Attention QKV/output, FFN and head share backend-owned NVIDIA GPU checks and lazy FlashInfer 0.7.6.x imports. Floating-weight variants derive quantized copies; `_quantized` variants lease declared payload/scale slots and only cache native layout conversions. FFN/head encoded activations take explicit scale kwargs; outputs are FP16/BF16. Native GEMM workspaces remain external caches. |
| FlashInfer FP8/NVFP4 MoE | [MoE backend](../tierweave/modeling/backends/flashinfer_moe.py), [GPT adapter](../tierweave/inference/adapters/gpt.py), [MoE family](../tierweave/modeling/gpt/components/ffn/moe.py) | Local BF16 input/output/router; NVIDIA GPU, FlashInfer 0.7.6.x and widths divisible by 128. Floating or prequantized expert slots use the same fused-kernel backend; prequantized FP8 is borrowed, NVFP4 layout conversion is prepared once. Native temporary workspace and JIT resources remain library-managed. No inference EP support is implied. |
| Transformer Engine context-parallel attention | [native backend](../tierweave/modeling/backends/transformer_engine.py), [attention/softmax.py](../tierweave/modeling/gpt/components/attention/softmax.py), [TE adapter](../tierweave/training/adapters/transformer_engine.py) | TE loading, NCCL/CUDA/precision guards, native core construction and compute-stream ordering. The component retains projections and CP declarations. The training adapter retains auxiliary streams and joins them before task completion. |
| FLA Gated DeltaNet | [fla.py](../tierweave/modeling/backends/fla.py), [attention/gated_delta.py](../tierweave/modeling/gpt/components/attention/gated_delta.py) | FLA/Triton chunk recurrence, NVIDIA architecture, current-device and output checks. The reference retains independent CPU/CUDA support. |
| Liger SwiGLU / RMSNorm | [liger.py](../tierweave/modeling/backends/liger.py), [ffn/dense.py](../tierweave/modeling/gpt/components/ffn/dense.py), [norm/rms.py](../tierweave/modeling/gpt/components/norm/rms.py) | Liger/Triton calls check live local CUDA operands and parameter views. Existing projection paths and the native RMSNorm weight and settings are preserved. |
| ScatterMoE / SonicMoE | [local_moe.py](../tierweave/modeling/backends/local_moe.py), [ffn/moe.py](../tierweave/modeling/gpt/components/ffn/moe.py) | Native expert calls and CUDA tensor, precision and autocast checks. SonicMoE checks architecture and current device and passes the current stream handle on each call. |
| DeepEP + DeepGEMM | [DeepEP backend](../tierweave/communication/backends/deep_ep.py), [routing](../tierweave/communication/collectives/moe_routing.py), [DeepGEMM backend](../tierweave/modeling/backends/deep_gemm.py), [MoE component](../tierweave/modeling/gpt/components/ffn/moe.py), [training adapter](../tierweave/training/adapters/deep_ep.py) | DeepEP validates borrowed EPBuffer capacity and NCCL binding and issues native dispatch/combine. Routing owns lease checks and adjoints. The component maps received rows to experts. DeepGEMM owns aligned BF16 grouped GEMMs and backward math. Training retains the buffer through completion. |
| Triton-distributed FlashComm | [flash_comm.py](../tierweave/modeling/backends/flash_comm.py), [MoE component](../tierweave/modeling/gpt/components/ffn/moe.py), [training adapter](../tierweave/training/adapters/flash_comm.py) | Borrowed overlap kernels, single-node NCCL group, architecture and current-device checks. Control tensors use the prepared device. The component supplies differentiable backward replay. |

Training adapters call [runtime stream operations](../tierweave/runtime/backends/streams.py)
for native waits and failure cleanup. Successful DeepEP and FlashComm phases
already join the calling stream. A failed external phase may leave hidden work
and require a device drain. Preserve those obligations when changing a kernel
or its transport. Exact versions, shapes and dtypes remain in the registrations
and [component backend guide](component_backends.md).

## Checkpointing

CPU-only save and restore work with payloads staged on CPU. Device descriptors
and RNG formats remain part of the checkpoint compatibility contract. Restore
across accelerator backends requires an explicit migration policy.

| Source | Dependency to address during migration |
| --- | --- |
| [checkpointing/states.py](../tierweave/training/checkpointing/states.py) | The `RNGState` version 1 schema retains `cuda_streams`, `cuda_devices` and the `torch_cuda` payload. Named generators are limited to CPU/CUDA. Omitting `cuda_devices` avoids enumerating default CUDA generators. |
| [runtime/backends/rng.py](../tierweave/runtime/backends/rng.py) | Normalization of CUDA indices, access to selected default CUDA generators, and validation/restoration of backend-specific RNG byte states. Moving calls here did not generalize checkpoint schema or make RNG formats interchangeable. |
| [checkpointing/store.py](../tierweave/training/checkpointing/store.py), [state/snapshots.py](../tierweave/training/state/snapshots.py), [checkpointing/manager.py](../tierweave/training/checkpointing/manager.py), [checkpointing/resharding/](../tierweave/training/checkpointing/resharding/README.md) | Exact-layout resume checks device and allocation metadata. [Resharded training restore](checkpointing.md#resharded-restore) preserves device type and selected application-state descriptors across supported partition changes. |
| [checkpointing/dcp_backend.py](../tierweave/training/checkpointing/dcp_backend.py), [lifecycle.py](../tierweave/training/checkpointing/lifecycle.py) | Distributed Checkpoint (DCP) writes staged CPU state. Distributed I/O uses an isolated Gloo group. The upstream writer can still [query CUDA availability](#backend-ownership-rule). |

Preserve validation before live writes, restore ordering and compatibility
with historical descriptors. This separation changes no checkpoint format or
API. See [checkpointing](checkpointing.md#cuda-migration-boundary) for the
owning feature's contract.

## Support declarations and remaining assumptions

`devices=("cpu", "cuda")`, optimizer `supported_devices`, accepted transport
names and default `device="cuda"` arguments describe admitted configurations.
They are separate from direct CUDA API use. Keep component declarations in
[modeling](../tierweave/modeling/README.md) and optimizer declarations in
[optimizers/contracts.py](../tierweave/training/optimizers/contracts.py).
Preview and resource compilation consume the shared device/transport metadata;
they must continue to work without importing Torch or probing hardware.

TP optimizer lowering stages update directions for CPU masters when the execution
device declares a D2H path. The store's host pool selects pinned or pageable
storage for that transfer. See [optimizer task lowering](../tierweave/training/compilation/optimizer_tasks.py)
and [device capabilities](../tierweave/runtime/backends/device.py).

## Maintaining this map

When a CUDA-specific call, capability check or saved-state field moves, update
its source link and owning boundary here. Review direct native operations,
declarations and persistent-state compatibility separately. A text search for
`cuda`/`nccl` is useful for locating candidates, but also finds documentation,
inert metadata and implementations that have independent CPU paths.

For a future Torch-compatible port, validate target-device numerical behavior,
RNG/recompute/checkpoint restore, asynchronous transfer lifetimes, collective
ordering and steady-state performance. Existing CPU/Gloo checks and CUDA
metadata previews do not establish those target-device results; see the
[validation record](validation.md). Resolve new bindings during preparation
and preserve the [repeated-execution contract](development/README.md#repeated-execution).
