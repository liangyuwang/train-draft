# Runtime backends

This directory implements tensor execution and prepared device/RNG mechanics.
Start with the [runtime source map](../README.md) for graph execution, storage
ownership and completion, then follow the relevant entry below.

| File | Responsibility and entry points |
| --- | --- |
| [torch.py](torch.py) | `TorchBackend`, CPU workers, CUDA lane streams/events, tracked Work, fused finalization and completion cleanup |
| [coalescing.py](coalescing.py) | Resolve the execution device and validate registered NCCL routes against the loaded communication adapter |
| [streams.py](streams.py) | External stream validation, native waits and failed-launch cleanup |
| [placement.py](placement.py) | Lossless device selection for storage, RNG, compilation and execution. Explicit CUDA metadata does not query hardware. |
| [device.py](device.py) | `get_device_capabilities`, `prepare_device_operations` and `device_operations_for`: CPU/CUDA metadata, staging, copies and external-event callbacks |
| [rng.py](rng.py) | `prepare_rng`, selected CUDA RNG device normalization and scratch-generator state validation |
| [compilation.py](compilation.py) | Native Torch compilation options, environment metadata, executable artifacts and preparation completion |
| [graphs.py](graphs.py) | Explicit atomic CUDA calculation preparation, private operands, replay and completion-safe retirement |
| [module.py](module.py) | Prepared parameter/buffer injection, module calls and exception-safe restoration |

Use `TorchBackend` with an explicit CPU or CUDA device in an existing PyTorch
environment. The standard-library `ThreadBackend` lives in
[executor.py](../executor.py). Package imports leave Torch unloaded; native
operations load it when needed. The backend does not initialize distributed
state or select process ranks.

`TorchBackend.validate_graph` checks that every `COMM` and `CPU_COMM` task
declares `communication_order` before any action runs. Direct submissions
enforce the same requirement.

`Executor` owns graph dependency/resource admission. `TorchBackend` owns native
submission and completion: CUDA dependencies use stream/event waits, while CPU
consumers wait for actual completion. Tracked work and fused finalizers finish
before resources are released, including failure cleanup. External implementations
integrate through the [fused operation contract](../../../docs/fused_operations.md).
If recording a task's CUDA completion event fails after submission, `close()`
drains the submission stream before retiring that task's storage.
If restoring the previous CUDA stream or device fails after launch, the
backend keeps the completion record and drains it on close. An earlier
action error still takes precedence.
An observed action exception does not establish native event completion. If
draining a CUDA event fails, close retains unfinished completions and the device
claim and continues reporting the drain error on later close calls.
The same [ownership rules](../README.md#ownership-and-lifetime) apply if
a tracked wait or fused finalizer fails even when local synchronization succeeds.

Native completions retain the stream on which their final event was recorded.
CUDA dependencies on that same native stream omit a redundant event wait;
stream equality includes the device and handle, not the logical lane. Other
streams, unknown completions and completion subclasses keep their explicit
waits. Internal kernel streams and tracked Work still join before the final
event, and CPU consumers still require actual completion.

The executor supplies a submission-ordered snapshot to `_poll_completed`.
Within one sweep, the first incomplete event on a stream suppresses queries
for later events on that stream; other streams and CPU futures remain eligible.
The next sweep queries again. No negative result is cached between sweeps and
no earlier completion waits for a later event. Overridden submission paths and
unknown completion types retain per-handle polling. Every native CUDA task keeps
its own event, timing, error and resource retirement; this adds neither host
blocking nor event pooling or task merging.

`TaskValue` candidates bypass native submission only on supported execution
paths. Torch CPU and the standard `ThreadBackend` support them directly. CUDA
requires an explicit `SchedulingPolicy`: its effective lane-order dependencies
preserve the stream waits that an omitted native task would otherwise establish.
Without that policy, or with overridden submission/admission methods, declarations
execute as ordinary callable tasks. Subclasses do not inherit submission elision:
they must explicitly override `supports_task_values` to accept the contract,
including device eligibility and rejecting unknown subclasses of that override.
Omitting a native submission must lose no custom hooks, tracked work or resource
obligations. Capability is checked once per execution with prepared candidates;
empty candidate tables skip the query. There is no per-task backend-method
inspection. CUDA consumers expand logical completions to their native
prerequisites and retain the existing event-wait rules; CPU
consumers still wait for actual completion. No CUDA operation enters the shared
descriptor or graph-preparation code.

Device capabilities are inert setup/compilation metadata. Native stores and
backends bind device callbacks once; repeated execution reuses them without
registry lookup. Callers retain staged inputs; host-download callbacks retain
both ends of a copy. Callbacks use the current native stream, and the task backend
owns completion. Metadata-only/custom owners can
use deferred operations without importing Torch during preview. Changing device
requires rebuilding the owning backend/store and its plans.

RNG preparation binds callbacks without taking state snapshots. Training decides
when recomputation needs capture/replay; checkpointing owns its RNG schema and
restore ordering. The helpers operate on CPU and explicitly selected CUDA
streams and validate native state formats without changing live generators.

`compilation.compile_callable` prepares an isolated Torch calculation region,
with copied options validated by `prepare_compile_options`. Callers select the
region and own its input/output lifetimes. Training optimizer phases reuse this mechanism
without moving optimizer policy or mathematics into runtime.

`prepare_compile_options(..., fixed_choices=True)` fixes supported compiler
choices for one full, static-shape calculation region. Inductor uses explicit
non-benchmarking selection and arithmetic settings; conflicting choices or
unverifiable custom compiler backends are rejected. Named `eager` and `aot_eager`
backends remain available for capture diagnostics. Training explicitly selects
this profile for replicated optimizer calculations; the backend translates it
into native options. The profile does not mutate Torch's global determinism
policy or apply to other compiled regions.
`compile_environment(device)` describes native precision, target and CPU-thread
settings for caller-owned setup agreement. It contains no tensors or device
model names. Matching these declarations is not a proof that external kernels
are deterministic; callers own replica identity, input/layout agreement and
optional numerical verification.

`compile_artifact` and `load_compile_artifact` use native executable-function
serialization. Export consumes the caller's compilation options without selecting
the fixed-choice profile. Owner compilation converts examples
to fake tensors with their alias/stride/offset metadata and uses native
`compile_on_one_rank` device operands. Loaded calls keep native guards and never
fall back to `torch.compile`. Unsupported native capabilities fail admission.
Callers choose source ranks, transport trusted bytes, validate independent
samples and retain only the installed calls. Temporary export files are removed;
native compiler caches remain externally owned.
`run_compile_validation` binds the target device and waits for the sample's
current stream before returning or propagating an error, so callers can release
scratch storage safely. It runs only at preparation boundaries.

`module.ParameterInjection.compile` calls `compilation.compile_callable` for an
optional model calculation callable; parameter installation and exception-safe
restoration remain outside it. Callers
own schema/hook admission and state policy. The default Inductor path keeps
weights dynamic and ordinary RNG operations, and disables CUDA graphs because
this callable does not own runtime slots or output lifetimes. Unsupported
custom attribute schemas reject explicit compilation. External compiler caches
and workspaces retain their own memory accounting; no weight lease or invocation
tensor is cached by parameter injection. See the adapter's
[compilation contract](../../../docs/gpt.md#optional-block-computation-compilation).
`ParameterInjection.has_compiled_call` inspects native compilation only during
adapter preparation, using the adapter's discovered module tree and already
loaded compiler types. Eager inspection does not import Dynamo. Adapters own
admission of compilation combined with native graph capture.

Transport selection belongs to [communication backends](../../communication/backends/README.md),
and training policy belongs to [training](../../training/README.md). Keep model
kernels, optimizer mathematics and scheduling decisions with those owners.
See [prepared device operations](../README.md#prepared-device-operations),
[development rules](../../../docs/development/README.md) and the
[CUDA dependency map](../../../docs/cuda_dependencies.md) before extending this
boundary.

`graphs.prepare_cuda_graph` prepares one explicitly admitted calculation, not an
arbitrary task callback. Inputs default to private copies; explicit borrowed
operands reuse stable owner-managed storage. Mutable native scratch is declared
separately, with non-overlap and address checks. Outputs remain detached owned
copies; shape/context misses permit caller-selected ordinary execution.
Passing `allow_miss=True` checks the bindings once and returns `None` for a
pre-submission miss. Native replay and completion errors propagate.
Failed or closed instances raise. Capture occurs only at a quiescent setup
boundary, with live-state policy owned by the adapter. Stream/event reuse and
drained retirement preserve the existing task completion contract. No second
Executor or cross-task region is introduced. See [native computation graphs](../../../docs/native_graphs.md)
for current training/inference entry points and memory limits.

`TorchDeviceOperations.complete_external_event` completes a supplied event or
the bound device's current preparation stream. It is used only at setup/retirement,
not per task or token. Failure quarantines declared owners/resources until a
successful retry confirms completion; it never synchronizes an entire device.
`IncompleteNativeCompletion` reports preparation work whose own completion
could not be established, including a private capture stream. Its retained
owners keep logical readers as well as physical storage alive; a different
stream's successful completion cannot authorize their release.
