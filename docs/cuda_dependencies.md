# CUDA dependencies and migration map

This map locates TierWeave's current CUDA/NCCL assumptions for a future
Torch-compatible device port. It describes the repository's implementation and
admitted configurations, not every platform supported by upstream libraries.
The prepared device boundary currently supports CPU/CUDA only; changing its
metadata table alone does not enable another accelerator.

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
inference and communication.

- Backend adapters own native imports, availability and capability probes,
  device and transport binding, streams, events, synchronization, allocator
  counters and device-specific RNG operations. Load optional dependencies
  only when the caller selects the corresponding execution path.
- Shared code can describe supported devices, validate configuration syntax
  and consume prepared operations. Keep workload semantics, reference formulas,
  measurement policy and reporting with their owners. Keep imports, discovery,
  configuration inspection and CPU execution free of CUDA probes and initialization.
- Resolve capabilities during preparation. Ordinary training and inference
  must incur no benchmark imports, instrumentation, per-step checks or extra
  synchronization. Test CPU behavior and unavailable targets when adding a
  backend. Record remaining exceptions and migration work in this map.

For `tierweave/benchmarking`, [the structure check](../scripts/check_structure.py)
flags direct access to `torch.cuda` and `torch.distributed` outside
[backends/](../tierweave/benchmarking/backends/README.md). This includes
imports inside functions. Reading a version string such as `torch.version.cuda`
is allowed. Review indirect calls and initialization behavior separately.

## Runtime execution and memory

The [benchmark device adapter](../tierweave/benchmarking/backends/torch.py)
owns CUDA selection, index checks before narrowing, BF16 support, RNG isolation,
completion, current-stream events and process-wide allocator peak counters.
For an unqualified `cuda` request, event and allocator probes use the
concrete `metadata.device` supplied by the fixture when available. Explicit
ordinals must agree before the probe can access a stream or reset counters.
[Module](../tierweave/benchmarking/modules.py), [tensor](../tierweave/benchmarking/tensors.py)
and [group](../tierweave/benchmarking/groups.py) cases bind completion at preparation.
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
CPU calls and metadata inspection do not probe CUDA. The
[prefix case](../examples/benchmarking/workloads/inference.py) uses the engine's completed
CPU outputs as its timing boundary. The [gradient storage case](../examples/benchmarking/workloads/gradient_accumulation.py)
uses the store's prepared external completion operation on the current stream.

| Source / entry | CUDA dependency or migration obligation |
| --- | --- |
| [backends/torch.py](../tierweave/runtime/backends/torch.py): `TorchBackend`, `_CudaCompletion` | Direct `torch.cuda` device contexts, streams and events; stream dependency waits, completion polling, cleanup and device timing. Same-stream wait elision uses native device/handle equality and retains the stream; submission-ordered polling stops at each stream's first unfinished event for that sweep. This is the native execution boundary, including communication queues. Preserve cross-stream waits, per-task completion and retained tensor lifetimes when replacing it. |
| [backends/device.py](../tierweave/runtime/backends/device.py): `get_device_capabilities`, `prepare_device_operations`, deferred operations | Fixed CPU/CUDA capabilities; CUDA current-device selection, pinned input staging, nonblocking host/device copies and external event record/wait. Explicit preparation completion retains owners/readers when native work cannot be confirmed; completing an unrelated caller stream cannot discharge a failed private capture stream. Callbacks are prepared before repeated execution; this file does not replace `TorchBackend`'s native stream/completion machinery. |
| [backends/rng.py](../tierweave/runtime/backends/rng.py): `prepare_rng` and checkpoint helpers | CPU/CUDA-only RNG binding; `torch.cuda.get_rng_state`/`set_rng_state`, CUDA-index-based `fork_rng`, default CUDA generators and device-specific RNG byte-format validation. Recompute replay and checkpoint restore share these mechanics. |
| [backends/compilation.py](../tierweave/runtime/backends/compilation.py): `compile_environment`, `compile_artifact`, `run_compile_validation` | Native Inductor/Triton options, CUDA target/precision inspection, artifact device relocation and explicit CUDA device/current-stream scopes. Preparation completes the sample stream before releasing scratch. Training selects replica policy; the backend owns these native requirements. |
| [backends/graphs.py](../tierweave/runtime/backends/graphs.py): `prepare_cuda_graph`, `PreparedCUDAGraph` | Native CUDA capture, private scratch, explicit stable borrowed inputs/mutable resources, context/storage guards, replay and stream/event retirement. Owners admit the atomic calculation and preparation writes; the generic Executor is unchanged. Pending external buffer updates participate in retirement. Owned payload bytes exclude borrowed storage and are reported separately from unknown graph-pool allocation. |
| [inference/backends/computation.py](../tierweave/inference/backends/computation.py): `PreparedComputation` | Prepared native Linear/MoE/head variants, warmup operands, weight-version binding and graph lifetime. The GPT adapter supplies admitted implementation requests and weight names without calling CUDA capture. Reusable mathematical kernels remain in modeling backends. |
| [memory.py](../tierweave/runtime/memory.py), [weights.py](../tierweave/runtime/weights.py), [parameter_layout.py](../tierweave/runtime/parameter_layout.py) | Torch allocation, pinning, storage identity/layout and asynchronous copies remain in these owners. `WeightStore` consumes the prepared device binding; pool/layout helpers use their device and pinning arguments. These are not all direct CUDA calls, but transfer completion must remain compatible with leases, buffer reuse and the selected backend. |
| [profiling.py](../tierweave/runtime/profiling.py), [benchmarking/database.py](../tierweave/benchmarking/database.py), [executor.py](../tierweave/runtime/executor.py) | CUDA event timing originates in `TorchBackend`; collectors/exporters retain device timings separately from host spans. `MeasurementSource.CUDA_EVENT` explicitly identifies that measurement source. The profile database itself does not import CUDA or time kernels. |

The shared [device boundary](../tierweave/runtime/README.md#prepared-device-operations)
owns reusable pin/copy/event/RNG mechanics. The executor and training compiler
consume completion and lane contracts; mentions of CUDA in their documentation
do not make their graph algorithms CUDA kernels.

## Communication and TP placement

| Source / entry | CUDA/NCCL dependency or remaining assumption |
| --- | --- |
| [backends/torch_distributed.py](../tierweave/communication/backends/torch_distributed.py): `describe_group_backend`, `default_group_backend`, `group_device` | Built-in NCCL-to-CUDA and Gloo-to-CPU mappings, concrete current-device placement and explicit native availability/version probes. Metadata lookup is inert; it does not initialize a device or group. |
| [inference/backends/distributed.py](../tierweave/inference/backends/distributed.py): `DistributedInferenceBackend`, `native_distributed_fused_implementations` | Borrows the native execution group and shared NCCL/CUDA or Gloo/CPU binding. Fixed agreement and bounded serving-command buffers use runtime pools; host inspection joins each control collective before reuse. Idle command arrival uses a caller-owned public Store on CPU before tensor broadcast, without private group/store discovery. Bundled native TP/EP computation is synchronous on CPU or joined to the task's current CUDA stream; runtime records actual completion. This does not certify external kernels or background streams. |
| [inference/backends/pipeline.py](../tierweave/inference/backends/pipeline.py): `PipelineTransport` | Admits the prepared device through shared group-backend metadata; stage payload allocation uses runtime `TensorSpec`, transfers use registered P2P/broadcast and all native Work is tracked by COMM tasks. Group-wide setup precedes subset NCCL P2P. Inference graph policy contains no direct CUDA calls; its sequential schedule adds no overlap guarantee. |
| [collectives/common.py](../tierweave/communication/collectives/common.py): `register` | Collective implementation declarations separately associate NCCL with CUDA and the current other built-in backend, Gloo, with CPU. A backend-table edit does not update these applicability conditions. |
| [collectives/all_gather.py](../tierweave/communication/collectives/all_gather.py), [collectives/reduce_scatter.py](../tierweave/communication/collectives/reduce_scatter.py) | Native into-tensor all-gather, differentiable all-gather and native reduce-scatter are registered for NCCL only. Explicit list-gather and all-reduce/slice alternatives have separate contracts; preserve their formulas and completion conditions. |
| [backends/nccl.py](../tierweave/communication/backends/nccl.py), [runtime/communication_policy.py](../tierweave/runtime/communication_policy.py), [runtime/distributed.py](../tierweave/runtime/distributed.py) | NCCL version and initialization evidence, `NCCL_LAUNCH_ORDER_IMPLICIT`, process-local device ownership and independent communication-queue admission. The distributed runtime also supports CPU/Gloo; its NCCL concurrency evidence is backend-specific. |
| [collectives/coalesced.py](../tierweave/communication/collectives/coalesced.py), [runtime/coalescing.py](../tierweave/runtime/coalescing.py) | CUDA/NCCL tensor/group validation and PyTorch's private `_coalescing_manager` hooks. Aggregate Work, partial-launch failure and completion lifetimes are part of the adapter contract. Training [coalescing admission](../tierweave/training/engine/coalescing.py) consumes this capability. |
| [attention/softmax.py](../tierweave/modeling/gpt/components/attention/softmax.py): TP builders; [parallel_linear.py](../tierweave/modeling/gpt/components/parallel_linear.py): `make_torch_parallel_linears` | Attention preparation uses shared `group_device`. Official TP linears still choose `DeviceMesh`'s device type with a local NCCL-to-`cuda`/otherwise-`cpu` expression. This remaining placement assumption must be reviewed when adding a backend. Gloo-specific SP formulas also remain with their implementation. |

These are TierWeave's current selected routes, not a claim that all upstream
Gloo/NCCL capabilities are represented. See the
[communication catalogue](communication_operations.md) for operation conditions.

The [serving connection backend](../tierweave/inference/backends/connection.py)
uses bounded JSON bytes over caller-established trusted CPU connections. It has
no CUDA dependency; the server's engine and distributed backends own device work and its
completion. DP routing also remains independent of native-device APIs.

Inference [execution](../tierweave/inference/engine/execution.py),
[graph construction](../tierweave/inference/engine/graph.py),
[logical cache state](../tierweave/inference/state/cache.py) and
[serving policy](../tierweave/inference/serving/README.md) consume these prepared
mechanisms. Moving them into feature packages does not move native-device work
out of backends or make model guards in
[adapters/guards.py](../tierweave/inference/adapters/guards.py) a CUDA backend.

## Modeling and fused adapters

Component factories stay beside their mathematical reference family. Their
device, precision, architecture and layout requirements belong to each
registration, rather than to a global promise that every component works on
every Torch device. External kernel libraries are dependencies, not vendored
implementations.

Reusable FlashInfer Linear/MoE quantization, TE Attention and DeepGEMM grouped
kernel adaptation live in `modeling/backends`; their native-device checks and
optional imports stay with those implementations. Other integrations retain
their current owners listed below. Inference adapters own FlashInfer's prepared
instances and pass an explicit device, then bind model versions and release storage after runtime
completion. Paged Attention planning remains inference-owned because it consumes
current cache page tables, lengths and phase.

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
| FlashAttention / FlashAttention 4 | [attention/softmax.py](../tierweave/modeling/gpt/components/attention/softmax.py) | External kernels, NVIDIA CUDA tensor and architecture guards; FA4 also binds the current CUDA device. |
| FlashInfer paged attention | [inference/backend](../tierweave/inference/backends/flashinfer.py), [GPT adapter](../tierweave/inference/adapters/gpt.py) | The backend prepares native plans and stable metadata on the compute lane before model execution. An admitted local dense GPT can capture append and attention inside its full decode forward. Pinned staging follows upload completion. Plan reuse checks exact lengths and ordered pages. Logical page allocation and commit belong to inference state and engine. |
| FlashInfer FP8/NVFP4 projections | [low-precision backend](../tierweave/modeling/backends/flashinfer_linear.py), [GPT adapter](../tierweave/inference/adapters/gpt.py), [projection helper](../tierweave/modeling/gpt/components/utils.py) | Attention QKV/output, FFN and head share backend-owned NVIDIA GPU checks and lazy FlashInfer 0.7.6.x imports. Floating-weight variants derive quantized copies; `_quantized` variants lease declared payload/scale slots and only cache native layout conversions. FFN/head encoded activations take explicit scale kwargs; outputs are FP16/BF16. Native GEMM workspaces remain external caches. |
| FlashInfer FP8/NVFP4 MoE | [MoE backend](../tierweave/modeling/backends/flashinfer_moe.py), [GPT adapter](../tierweave/inference/adapters/gpt.py), [MoE family](../tierweave/modeling/gpt/components/ffn/moe.py) | Local BF16 input/output/router; NVIDIA GPU, FlashInfer 0.7.6.x and widths divisible by 128. Floating or prequantized expert slots use the same fused-kernel backend; prequantized FP8 is borrowed, NVFP4 layout conversion is prepared once. Native temporary workspace and JIT resources remain library-managed. No inference EP support is implied. |
| Transformer Engine context-parallel attention | [native backend](../tierweave/modeling/backends/transformer_engine.py), [attention/softmax.py](../tierweave/modeling/gpt/components/attention/softmax.py), [TE adapter](../tierweave/training/adapters/transformer_engine.py) | Backend-owned TE loading, NCCL/CUDA/precision guards, native core construction and compute-stream ordering. Component retains projections and CP declarations; training adapter retains completion and failure synchronization. |
| FLA Gated DeltaNet | [attention/gated_delta.py](../tierweave/modeling/gpt/components/attention/gated_delta.py) | FLA/Triton integration with NVIDIA CUDA, architecture and current-device guards. The reference implementation has its own CPU/CUDA support checks. |
| Liger SwiGLU / RMSNorm | [ffn/dense.py](../tierweave/modeling/gpt/components/ffn/dense.py), [norm/rms.py](../tierweave/modeling/gpt/components/norm/rms.py), [utils.py](../tierweave/modeling/gpt/components/utils.py) | External Liger/Triton kernels and local CUDA tensor validation. |
| ScatterMoE / SonicMoE | [ffn/moe.py](../tierweave/modeling/gpt/components/ffn/moe.py) | CUDA tensor/precision/autocast constraints. SonicMoE additionally checks NVIDIA architecture/current device and passes the raw CUDA stream handle upstream. |
| DeepEP + DeepGEMM | [DeepGEMM backend](../tierweave/modeling/backends/deep_gemm.py), [ffn/moe.py](../tierweave/modeling/gpt/components/ffn/moe.py), [DeepEP adapter](../tierweave/training/adapters/deep_ep.py), [moe_routing.py](../tierweave/communication/collectives/moe_routing.py) | Backend-owned DeepGEMM loading, CUDA/BF16/alignment guards and grouped mathematical forward/backward. Component composes caller-owned NCCL/EP bindings, routing and receive-layout mapping; expanded dispatch/combine primitives stay in communication. Training adapter owns completion and failure cleanup. |
| Triton-distributed FlashComm | [ffn/moe.py](../tierweave/modeling/gpt/components/ffn/moe.py), [FlashComm adapter](../tierweave/training/adapters/flash_comm.py) | Current CUDA device, architecture checks, CUDA control tensors, single-node NCCL groups and caller-owned overlap kernels; CUDA failure cleanup. |

Keep fused compute/communication implementations and their completion adapters
consistent during migration. Replacing an isolated collective does not replace
the external kernel's stream, buffer or lifetime protocol. Exact admitted
versions/shapes/dtypes remain in the source registrations and
[component backend guide](component_backends.md).

## Checkpointing

**Status: CUDA-dependent interface and saved-state contract; not yet decoupled
for cross-device-backend restore.** This label includes checkpointing in the
migration scope even though checkpoint payload tensors are staged on CPU and
CPU-only save/restore works.

| Source | Dependency to address during migration |
| --- | --- |
| [checkpointing/states.py](../tierweave/training/checkpointing/states.py): `RNGState` | Public `cuda_devices` selection, CUDA stream/device descriptors and `torch_cuda` state payload; named generators are restricted to CPU/CUDA. These fields and their validation are part of the saved-state contract. |
| [runtime/backends/rng.py](../tierweave/runtime/backends/rng.py) | Normalization of CUDA indices, access to selected default CUDA generators, and validation/restoration of backend-specific RNG byte states. Moving calls here did not generalize checkpoint schema or make RNG formats interchangeable. |
| [checkpointing/store.py](../tierweave/training/checkpointing/store.py), [state/snapshots.py](../tierweave/training/state/snapshots.py), [checkpointing/manager.py](../tierweave/training/checkpointing/manager.py), [checkpointing/resharding/](../tierweave/training/checkpointing/resharding/README.md) | Exact-layout resume checks device and allocation metadata. [Resharded training restore](checkpointing.md#resharded-restore) preserves device type and selected application-state descriptors across supported partition changes. |
| [checkpointing/dcp_backend.py](../tierweave/training/checkpointing/dcp_backend.py), [lifecycle.py](../tierweave/training/checkpointing/lifecycle.py) | DCP persistence operates on staged CPU state and an isolated Gloo group for distributed I/O. Persistence alone is not the CUDA coupling; staging, device/RNG descriptions and restore compatibility must be considered together. |

A future port needs an explicit compatibility/migration decision for saved
descriptors and RNG formats, while preserving validation before live-state
writes and restoration ordering. This map changes no checkpoint format or API.
See [checkpointing](checkpointing.md#cuda-migration-boundary) for the owning
feature's contract.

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
