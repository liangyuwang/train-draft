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

`matches(args)` and replay use the same checks for tensor geometry, borrowed
and resource storage bindings, and the native execution context. A changed
stride can cause a miss even when the data pointer is unchanged. For ordinary
dense borrowed tensors, PyTorch's `is_set_to` compares storage, offset, sizes
and strides against the captured view. Admission also checks the allocation
size and address. The fixed operand and resource byte ranges are prepared
once so each call can check copied inputs for overlap. The caller
can select ordinary execution on a pre-submission miss. Consecutive replays
on one stream reuse its registration for the validated borrowed storage and
resources. Each call records the source storage of its copied operands on the
consuming stream.
Closed graphs and native execution failures raise.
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

The local dense GPT adapter can replay a complete one-token forward in one
CUDA Graph. Each graph starts with the current token IDs and positions, runs
embedding, all transformer blocks (including KV append and paged Attention),
and returns vocabulary logits. Q/K/V, residuals and FFN activations stay inside
the captured calculation. Prefill and unprepared batch sizes use the ordinary
forward with the same weights.

The adapter admits the bundled sequential GPT composition with learned
embedding, `rms_norm` or `torch_rms_norm`, FlashInfer-backed Attention, dense
GELU or SwiGLU MLP and a linear vocabulary projection. Each call checks the
prepared model's guards during admission, including eval mode, module
structure, hooks and declared computation attributes. This lets the engine
reject a changed model before reserving KV pages or entering model collectives.
After local capture, eligible module trees can use the adapter's
[revision checks](../tierweave/inference/adapters/README.md#model-guards)
for warm admission. Other model families and model-parallel compositions keep
their own execution. The default `auto`
Attention selects the eligible native backend once at setup. Explicit SDPA
keeps its Torch cache execution. See the
[component selection contract](component_backends.md#flashinfer-cached-attention).

`decode_graph_batch_sizes` belongs to the model adapter. Omitting it or using
`None` selects exact powers of two up to `min(max_batch_size, num_pages)` and
includes that bound when needed for eligible compositions. Pass an empty tuple
to select ordinary model execution, or supply the exact decode batch sizes:

```python
adapter = gpt_adapter(
    model.eval(),
    decode_graph_batch_sizes=(1, 2, 4),
    backend_options={"flashinfer": {"workspace_bytes": 32 << 20}},
)
```

Setup resolves the selection before memory admission. A graph uses the actual
loaded weights and stable KV allocation. Warmup and capture use unassigned
pages before the first request. The graph owner keeps the prepared native
resources alive and drains them before the cache returns page storage.
The resource report separates fixed graph inputs and logits from borrowed
weights, paged KV, backend metadata and workspace. Native graph pools and
library-private allocations remain additional unknown costs.

A call follows this order.

1. The engine checks the adapter, reserves pages and acquires the current
   weight reader. Distributed participants agree on admission before execution.
2. On the compute lane the cache constructs the invocation views. Each distinct
   FlashInfer backend prepares the native plan for the phase, query length,
   exact sequence lengths and ordered pages. Compatible layers share that
   plan. The backend updates fixed buffers and orders writes after prior use.
   Pinned upload sources remain live through transfer completion.
3. A matching decode replays the entire device calculation with the current
   tokens and positions. A binding or geometry miss can select ordinary
   forward before native submission, using the same batch plan.
4. The logits task returns an independent CPU result. After confirmed success,
   the engine commits the append and releases its weight reader. Failure paths
   drain submitted work before rollback. A replay can already have written KV
   when an error surfaces. The engine propagates that failure and retains the
   affected resources until native completion is confirmed.

For a local decode whose exact batch size was captured at setup, the engine
caps the executor's idle polling interval at 20 microseconds for that call.
The cap still applies if a later operand check selects ordinary forward.
Prefill, other batch sizes and model-parallel calls use the executor's
configured interval.

The adapter also supports independent, explicitly selected native computation.
`compute_graph_rows` selects flattened token counts for local FlashInfer FP8
and NVFP4 Linear or routed MoE math. `head_graph_shapes` selects the baseline
head. These calculation options keep their component-specific weight bindings.
The whole-model path uses one replay for the complete forward and excludes
nested component graphs. See the
[prepared component implementation](../tierweave/inference/backends/computation.py).

### Parallel inference scope

Whole-model decode applies to a local engine, including an independently
routed DP replica. TP and EP retain their declared collectives during model
execution; PP retains its stage computation and transfers. Batch planning runs
before the model execution that consumes it. Stage-local FlashInfer attention
uses the ordinary prepared kernel. The graph option requires a local dense
composition. The [admission tests](../tests/test_inference_graph_admission.py)
exercise the supported boundaries.

### Decode latency acceptance

Run in an existing compatible NVIDIA GPU/FlashInfer environment:

```sh
python scripts/benchmark.py decode-graph \
  --batch-sizes 1 4 --histories 128 512 \
  --steps 64 --warmup 8 --repeats 3 > /tmp/decode-graph.json
```

The [script](../examples/benchmarking/experiments/decode_graph.py) recreates engines with identical
weights, precision and CPU token traces, alternating eager/graph order. Timing
covers complete `engine.decode` through CPU logits return, including metadata,
planning, host dispatch and transfer. Setup/capture, prefill and warmup are
reported separately and excluded from steady-state decode. The untimed probe
checks that the admitted path replays once from token inputs through vocabulary
logits and that eager executes zero replays. The comparison checks the logits
from each step and reports median and p95 latency, tokens/s and peak allocated
device bytes. Python callers can reuse the [decode workloads and checks](../examples/benchmarking/workloads/inference.py).
The report retains timing samples and failed checks when logits exceed the
configured tolerance. A separate greedy serving run submits the same prompts as one
burst to the warmed engine. It measures time from burst submission to each
request's first token and intervals between consecutive tokens when the serving
worker publishes them to their stream queues. The first `--warmup` intervals
are excluded from inter-token summaries. Each mode must produce identical
token IDs for every request. Both the complete-logits and inter-token median
speedup must meet `--min-speedup` (default 1.0) in every case. TTFT includes
admission, prefill and first-token selection. To compare the previous per-Attention graph,
run that revision's benchmark separately with the same model, hardware,
precision, inputs and thread settings. The benchmark reports `not_run` without
a compatible NVIDIA GPU and FlashInfer installation.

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
