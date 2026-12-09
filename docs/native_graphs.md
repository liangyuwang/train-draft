# Prepared native computation graphs

TierWeave's task graph remains the dependency, communication-order and resource
description. Native graph replay is an optional implementation of an explicitly
admitted calculation inside that graph. The same Executor, task completion and
state owners remain in use. This first implementation does not combine tasks,
capture a whole training step or capture a model's KV transaction.

## Declarations and admission

`ComponentContract.native_graph_backends` and
`CommunicationConditions.native_graph_backends` describe supported native execution
mechanisms for one complete implementation/precision/layout combination. The
default empty tuple declares no native graph support. Existing catalogue
queries accept `native_graph_backend="cuda_graph"`; a declaration neither imports a
native library nor enables capture. A component training recipe's declaration
covers both forward and backward. Different supported combinations need separate
records, not an unconditional flag on an entire library.

TierWeave's task graph is the enclosing execution mechanism, so it is implicit
and is not listed as a native graph backend. An empty declaration still permits
ordinary execution through TierWeave.

The implementation owner promises that graph mathematics consumes current
explicit tensor inputs and guarded configuration, without per-invocation Python
effects or CPU synchronization. Mutable closures and ambient `StepContext`
values must not become frozen calculation inputs. Dynamic numerical controls
need explicit operands before such an implementation can declare support.
Read-only operands and explicitly declared mutable native storage have distinct
lifetimes. The runtime cannot prove the semantics of arbitrary Python callbacks;
request/KV transactions and model-state writes need their owner's admission.

The adapter admits a concrete calculation boundary. All children having a
capability does not establish that their parent's Python composition is safe.
Likewise, communication completion on the calling stream does not establish
capture support. No communication implementation is enabled for capture in this
first execution path; TP/EP/CP/PP retain their ordinary execution.

## Runtime mechanism

[`prepare_cuda_graph`](../tierweave/runtime/backends/graphs.py) prepares one
bounded callable at an explicit quiescent boundary. It accepts a flat tuple of
dense CUDA tensor operands and returns a `PreparedCUDAGraph`.
The callable returns a tensor or a nonempty tuple of tensors/`None`. It must
not communicate, mutate undeclared external state or leave untracked native work.

Preparation clones operands into private scratch, warms up on a side stream,
then uses native Torch CUDA capture. It preserves the default CPU and selected
device RNG states; additional generators and state require their owner's
explicit admission. Autocast with its weight cache enabled is rejected, since
reusing a warmup cast could freeze a weight conversion outside capture.

By default repeated calls copy current operands, replay, and return independent
detached output copies. No weight lease, request reservation or autograd graph
is cached. Reusing the private buffers on another stream waits for the previous
output copies. The surrounding runtime task still records its normal completion
and retains resources through actual completion. The returned output does not
alias a reusable graph buffer and does not expose higher-order autograd.

`borrowed_inputs=(...)` selects read-only operands with stable owner-managed
storage. They are retained without copying, and replay checks their storage
bindings as well as geometry. Borrowed operands may alias each other; copied
operands may not overlap other inputs, though disjoint views in one arena are
allowed when borrowing. `resources=(...)` declares owner-managed storage
that the calculation may mutate, including workspace or admitted cache pages.
These must not overlap
operands or each other. The retained calculation may own a prepared native
wrapper, never an invocation or request. The owner accounts borrowed bytes and
keeps allocations valid until graph close completes; holding a tensor does not
authorize returning its runtime slot to a pool.
Preparation executes warmup and capture against declared mutable storage too;
the owner must ensure those writes are safe before admitting preparation. This
mechanism does not snapshot or roll back application state.

Before updating borrowed storage or resources outside replay, the serialized
owner calls `graph.wait()` on the consuming stream. This inserts dependencies
without a host wait and includes pending updates in close/failure retirement.
Native initialization and weight conversion occur at setup. Shared device
operations confirm preparation completion and quarantine the owner and lease
if that completion fails; this is not a per-token synchronization.

`matches(args)` checks tensor geometry and the native execution context. A
geometry/context miss permits ordinary execution before submission. A failed or
closed graph raises instead; an execution failure is never retried eagerly.
`close()` drains actual use before releasing storage. Failed drains retain
references; a preparation whose cleanup cannot complete is quarantined rather
than freeing in-flight buffers.
An `IncompleteNativeCompletion` also preserves this distinction for callers:
completing the outer preparation stream does not establish completion of a
failed private capture stream. Inference retains the engine and its weight
reader in that case, so an external `WeightStore` cannot publish over it.

`nbytes` counts graph-owned persistent input/output storage, excluding borrowed
operands/resources already counted by their owners. Private CUDA graph pools,
intermediates and opaque library allocations are additional unknown memory.
Callers must budget for them and bound the number of variants. Static input
copies and output copies are real costs: this mechanism does not by itself
establish a speedup.

## Training integration

[`FunctionalBlock.prepare_graph`](../tierweave/training/adapters/functional.py)
prepares a single input shape at a drained setup boundary:

```python
# component already has an explicit local training recipe binding.
block = FunctionalBlock(component, parameter_names, activation_policy="recompute")
block.prepare_graph(sample_input, sample_weight_lease)
# Existing forward/backward invocations and GradientSink remain unchanged.
# After all invocations have retired:
block.close_graph()
```

Initial admission requires a whole-component `cuda_graph` training declaration,
uncompiled module calls, explicit RNG-free computation, no hooks, ordinary
registered parameter slots and direct storage. The two independent graphs contain
forward math and atomic recompute plus `autograd.grad`, respectively. Backward
uses the current input, original-version weights and upstream gradient. It holds
no saved activation graph between calls, so several forwards may precede their
backwards.
The upstream gradient is a first-order value operand: its autograd history is
detached without copying or modifying the caller's tensor. A gradient with
`requires_grad=True` therefore does not cause a graph miss merely for that flag.

Preparing both graphs currently retains two private copies of the component's
calculation-weight operands. Every replay refreshes its own copy from the live
lease; this is explicit extra storage and transfer, not a resident-weight reuse
optimization.

Retain, packed parameter storage, undeclared compositions and communication are
not admitted for this optional path. Their ordinary behavior is unchanged.
Different tensor shapes execute normally without online capture. Configuration,
hooks, implementation, parameter mapping or mode changes invalidate the adapter;
they do not authorize stale replay. The declared RNG-free contract must cover
backward too; unknown custom backward randomness is not eligible.

This initial adapter also rejects `compile_options`, native compiled module
wrappers, in-place `module.compile()` and compiled `forward` wrappers before
native graph allocation. Training and inference reuse the native compilation
inspection in `ParameterInjection`; each adapter owns this admission policy.
This restriction describes the currently supported combinations, not an inherent
incompatibility between compilation and CUDA Graphs. Ordinary compiled execution
remains available. Compilation after graph preparation invalidates the adapter.

Weight readers, version checks, gradient submission, optimizer policy and
publication remain in training. Per-block offload placement is unchanged:
the current lease supplies graph operands on each call. Private graph storage
is additional to placement storage, reported through `graph_nbytes`, and must
be included in caller reserves alongside the unknown native pool. This is not
an automatic planner choice. The caller owns closing explicitly prepared block
graphs; the engine does not discover or silently prepare them.

## Inference integration

[`gpt_adapter`](../tierweave/inference/adapters/gpt.py) accepts explicit bounded
vocabulary-head shapes:

```python
adapter = gpt_adapter(model.eval(), head_graph_shapes=((1, 1), (1, 128)))
```

Each pair is `(batch, query_tokens)`. The existing adapter preparation creates
native graphs for the local baseline linear head. The component uses the
existing computation-kernel binding; unmatched shapes execute ordinary linear
math. Preparation occurs before serving, never on a decode cache miss. This
option does not enable whole-model capture and rejects distributed or already
compiled model execution. The default empty selection prepares no graphs.

Weights are current tensor operands, including tied vocabulary weights. KV
reads/writes, positions, reservation/commit/rollback, sampling and request
scheduling keep their existing owners and paths. Head graphs close with the
adapter after runtime completion. Adapter memory descriptions report bounded
known graph buffers separately from unknown native graph allocation.

### FlashInfer decode and prepared computation

For eligible local inference, GPT's default `auto` Attention selects FlashInfer
and enables bounded decode graphs during engine setup. This requires compatible
NVIDIA GPU execution, matching FP16/BF16 query/KV dtypes, supported geometry and
installed native interfaces. The backend owns those checks; model construction,
metadata inspection and training do not probe CUDA or load FlashInfer. Explicit
`attention="sdpa"` retains SDPA. See the
[component selection contract](component_backends.md#flashinfer-cached-attention).

In `gpt_adapter` backend options, omitted or `None` `decode_graph_batch_sizes`
requests automatic shapes: powers of two up to
`min(max_batch_size, num_pages)`, plus that exact bound when needed. These are
exact batch variants, not padding buckets. Unlisted batches use ordinary
FlashInfer execution. Automatic graph selection currently covers uncompiled
local engines and independent DP replicas. Model-parallel TP/EP/PP requires
explicit graph shapes within the admission table below.

Use `decode_graph_batch_sizes=()` to disable graphs while retaining FlashInfer,
or select bounded exact decode batch sizes explicitly:

```python
adapter = gpt_adapter(
    model.eval(),
    backend_options={"flashinfer": {"decode_graph_batch_sizes": (1, 2, 4)}},
    compute_graph_rows=(1, 2, 4),  # Optional; requires FlashInfer Linear/MoE components.
)
```

`compute_graph_rows` and `head_graph_shapes` still default to empty; neither
low-precision computation nor whole-model capture is enabled automatically.
Omit `compute_graph_rows` for a model using only FlashInfer Attention. Variants
are prepared before requests begin; unsupported shapes use ordinary math without
online capture. Known unsupported automatic choices use ordinary execution
before preparation; native capture or execution failures are never hidden by a
retry.

The engine calls the adapter's optional `resolve_execution` hook before memory
planning and native allocation. The hook returns an immutable selection for setup
agreement, and the resolved buffers enter the existing capacity calculation.
Standalone memory previews remain metadata-only: unresolved automatic backend or
graph costs are reported as unknown rather than zero. Reusing a resolved adapter
with different device/cache/batch capacity requires rebuilding it. There are no
per-token environment probes or new scheduling tasks.

Decode uses FlashInfer's native graph-compatible wrapper and persistent metadata.
Each cache-state identity has its own captured KV binding; compatible layers
share one wrapper/plan per batch size. The captured region appends current K/V
and runs Attention. Q/K/V use bounded scratch; the whole KV pool is never copied.
KV storage is an explicitly mutable resource, with current page tables, positions
and valid lengths supplied through stable metadata. Initial warmup/capture writes
only unassigned pages before any request exists; it cannot prepare over live
session history. Python validation, `plan()`, reservation/commit/rollback and
scheduling remain outside capture. Prefill keeps ordinary execution. The
Attention component does not claim its entire cache-aware Python forward is
capturable; its backend explicitly prepares the smaller decode calculation.

Immutable host page assignments are retained with the prepared invocation. The
graph-compatible wrapper accepts this host planning metadata without device
readback; ordinary wrappers keep their existing device inputs. Bounded host staging is reused
only after its previous upload has completed. Plans are reused only for the same
wrapper, phase, query length, ordered pages and exact sequence lengths; mutation
or a failed planning attempt invalidates the record. An unchanged batch size or
page count alone does not certify reuse. In particular, ordinary growing decode
histories still replan; this implementation does not assume an undocumented
length-invariant scheduler. Metadata updates and planning are shared across
compatible layers in one invocation. Host staging bytes are reported separately
from execution-device payloads.

`compute_graph_rows` selects flattened token counts for local FlashInfer
FP8/NVFP4 Linear and routed MoE math, including dense FFN/head uses and
prequantized weights. Preparation uses real loaded `WeightStore` values at
setup, not model templates. Prepared weights/scales are explicit borrowed
operands. Activations, activation scales, bias, expert IDs and routing gates
stay dynamic. Source identity, observable tensor version and model version
remain guarded; replacing weights requires rebuilding the adapter. These are
inference math capabilities with prepared bindings, not training or EP dispatch.
Linear children of a dense FFN remain separate captured regions.

Native math stays in `modeling/backends`, without runtime imports. Inference
adapters discover models, admit component combinations and map weight names.
The existing prepared computation implementation lives in
[`inference/backends/computation.py`](../tierweave/inference/backends/computation.py):
it owns native graph variants and their bound resources, without a forwarding
adapter wrapper. Paged FlashInfer adaptation stays in `inference/backends`.
Runtime owns capture/replay and actual
completion. Cache close drains borrowing backends before returning pages to the
pool. Backend close is idempotent because adapter shutdown also retires resources.
Failed replay is never retried eagerly; failed drain cannot authorize storage
reuse. No communication task is captured or reordered.

Native workspace and graph pools remain unknown additional memory. Outputs are
still independent copies. Capturing append adds bounded K/V input copies to the
query copy; it removes the separate Python append dispatch, not the mathematical
write or its bandwidth cost. This phase avoids full-KV and prepared-weight copies;
it does not eliminate output copies, Python planning or task admission.

### Parallel inference scope

Local calculation capture and capturing distributed communication are separate
capabilities. This table describes current adapter admission, not multi-GPU
performance or native capture validation. No collective or P2P operation is
captured by the current inference implementation.

| Composition | Current graph scope |
| --- | --- |
| Local engine / independent DP replicas | Eligible local FlashInfer decode graphs are selected automatically. Linear/MoE and baseline head variants remain explicit. DP routing stays outside computation. |
| Native EP with replicated local FlashInfer Attention | Local Attention decode regions are admitted. EP routing, dispatch, expert math and combine use ordinary execution. This does not enable FlashInfer MoE with EP. |
| Basic PP with local FlashInfer Attention on each stage | Stage-local Attention decode regions are admitted; stage transfers remain ordinary runtime tasks. |
| Standard TP Attention | The bundled TP implementation uses SDPA and has no FlashInfer cache backend, so these decode graph options do not apply to it. |
| TP in other components with replicated local FlashInfer Attention | Local Attention regions can be admitted; this does not implement TP-sharded FlashInfer Attention. |
| FlashInfer Linear/MoE `compute_graph_rows` or baseline `head_graph_shapes` with TP/EP/PP | Currently rejected by the adapter, including otherwise local subcalculations within a distributed model. |
| Cached SP/CP, or PP combined with stage-local TP/EP | Not currently supported by the cached-inference adapter; graph options do not extend this admission. |

The [admission tests](../tests/test_inference_graph_admission.py) use real model
component declarations without native execution. GPU correctness, stream
completion and distributed replay still need validation on the target deployment.

### Decode latency acceptance

Run in an existing compatible NVIDIA GPU/FlashInfer environment:

```sh
python scripts/benchmark_decode_graph.py \
  --batch-sizes 1 4 --histories 128 512 \
  --steps 64 --warmup 8 --repeats 3 > /tmp/decode-graph.json
```

The [script](../scripts/benchmark_decode_graph.py) recreates engines with identical
weights, precision and CPU token traces, alternating eager/graph order. Timing
covers complete `engine.decode` through CPU logits return, including metadata,
planning, host dispatch and transfer. Setup/capture, prefill and warmup are
reported separately and excluded from steady-state decode. Compare median/p95,
tokens/s and numerical outputs at the same batch, history and thread settings;
model sizes use M/B. Optional `--min-speedup` sets a hardware-specific threshold.
`--compute-kernels fp8` or `nvfp4` adds the corresponding dense MLP/head in both
modes and enables their prepared math only in the graph mode. An untimed probe
checks actual replay counts before measurement; silent ordinary fallback fails
the comparison rather than producing misleading graph timings.
Without applicable hardware/dependencies it reports `not_run`. Capability
declarations, CPU doubles and microkernel timing do not establish this result.

## Subsequent execution regions

EP work is recorded here as a future design, not an implemented graph path:

1. Admit the inference EP implementation's token/expert layouts and actual
   completion contract. Keep routing/dispatch/combine outside capture initially;
   prepare bounded local expert-computation regions with live route/count inputs.
2. Integrate a capture-capable dispatch/combine implementation through
   `communication`. Use stable capacity buffers and device-side valid counts;
   do not freeze the sample routing or reuse a dispatch handle for new routes.
   Empty experts, capacity overflow and changed receive sizes require defined
   behavior without silently dropping tokens.
3. Prepare and select compatible variants across the participating ranks.
   Preserve communication order, internal-stream completion, external consumers
   and buffer retirement. Never let one rank fall back independently around a
   captured collective. Capturing communication needs its own explicit recipe
   declaration, not a blanket flag on MoE or a library name.

These constraints follow the native libraries' contracts:
[DeepEP](https://github.com/deepseek-ai/DeepEP#example-use-in-model-training-and-inference)
offers capacity-based dispatch without CPU count synchronization, while
[NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html)
requires uniform capture/replay participation for each communication operation.
Their support does not certify TierWeave's existing adapters automatically.

Cross-task replay, capture-safe communication and distributed EP need further
admission and region lowering. Region construction must preserve external
consumers, communication order, true completion and a valid resource budget.
It must not turn per-block streamed storage into unbounded persistent storage.
Participating ranks must coordinate replay variants and fallback before entering
collectives. These capabilities are not implied by the declarations added here.

See the [development rules](development/README.md),
[runtime backends](../tierweave/runtime/backends/README.md) and
[validation record](validation.md) for ownership and measured coverage.
