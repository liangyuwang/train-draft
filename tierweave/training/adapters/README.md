# Training adapters

Adapters map model/kernel behavior to explicit training invocations, precision
and completion contracts. Start with [contracts.py](contracts.py).

| File | Responsibility |
| --- | --- |
| [contracts.py](contracts.py) | Blocks, invocations, [ordered sharded uses](../../../docs/training_sharding.md#sharded-model-parallel-modules), saved-state and gradient-sink protocols |
| [functional.py](functional.py) | Functional PyTorch blocks with retain/recompute behavior |
| [schema.py](schema.py) | Prepared training module topology, metadata and effect guards |
| [layouts.py](layouts.py) | Layout admission, namespaced storage bindings and cheap declaration guards |
| [optimizer_sharding.py](optimizer_sharding.py) | Bind model TP regions to complete optimizer units and distinct storage keys |
| [gpt.py](gpt.py) | GPT block partitioning and parameter mapping |
| [component.py](component.py) | Explicit model-component capability/precision bindings |
| [parallel.py](parallel.py) | Native parallel invocation and completion registration |
| [transformer_engine.py](transformer_engine.py) | Transformer Engine stream completion |
| [deep_ep.py](deep_ep.py) | DeepEP buffers, completion and failure cleanup |
| [flash_comm.py](flash_comm.py) | FlashComm context lifetime and completion |

`Invocation` is exported from `tierweave.training`; this package exports
`FunctionalBlock`, `gpt_invocations` and the backend invocation factories.
Functional backward uses `GradientSink` and the shared weight-view protocol;
it does not reach into a concrete store.

Functional records save the original `StepContext` and restore it through
recompute and backward. Custom autograd functions explicitly save their backward
controls; see [step-dependent behavior](../../../docs/step_behavior.md).

`FunctionalBlock.prepare_graph` optionally prepares one explicitly declared
local, uncompiled, RNG-free component shape for forward and atomic
recompute/gradient math. It uses runtime's native replay and keeps gradient sinks,
readers and publication outside capture. The caller owns the extra graph memory
and `close_graph()`; retain, packed storage and communicating regions keep
ordinary execution.
See [native computation graphs](../../../docs/native_graphs.md) for admission,
configuration invalidation and setup/retirement boundaries.

Model math and component factories remain in `modeling`. Backend dependencies
are loaded only when their execution path is selected. Declare all distributed
work and its true completion so the training graph can retain inputs and state
until every consumer has finished.

TE native Attention and DeepGEMM grouped-GEMM autograd live in
[modeling backends](../../modeling/backends/README.md). The adapters here retain
training invocation, recompute and completion responsibilities, including
failure cleanup; they do not own native model math. DeepEP dispatch/combine
remain shared [communication operations](../../communication/collectives/moe_routing.py).

Follow [hot-path development](../../../docs/development/README.md): prepare
module discovery, aliases, precision and resource bindings at construction;
warm execution checks cached owners, live handles and current tensor metadata.
`ModuleSchema` reads each guarded metadata field with Python attribute lookup
and compares it with the value observed at construction.
`check_execution_contracts()` is the warm admission guard, while
`validate_parameter_layouts()` performs full structural admission. Prepared
parameter injection in [runtime](../../runtime/backends/module.py) keeps ordinary module hooks and restores parameters after
exceptions. Unknown/custom schemas retain the full functional-call fallback.
Current injected tensors and autograd leaves belong to one invocation; cached
physical storage views must be detached into fresh leaves on every use.

`FunctionalBlock` and `gpt_invocations` accept optional `compile_options` for the
existing calculation boundary; `None` keeps eager execution. Preparation reuses
runtime parameter injection, while autograd/replay, schema guards and completion
remain here. All built-in invocation factories forward the option without
changing their declared communication protocols. Compiled adapters freeze hook
inventories and forward/call implementations even when RNG replay is required. See the
[compilation contract](../../../docs/gpt.md#optional-block-computation-compilation)
for options, cache ownership, diagnostics and component limitations.

Forward RNG replay may be skipped only with an explicit
`core.module_effects.ForwardRNGContract`. Unknown implementations and existing
hooks retain replay. If an eager module gains a Python `__call__` wrapper or
its existing `forward` function's code changes, recompute saves the default
generator state from the next forward onward. Each guarded forward keeps
its own call evidence. Backward rejects a changed implementation before
recomputing that record. Replacing the guarded `forward` attribute or
installing an opaque call wrapper requires rebuilding the adapter. Compiled
and graph-prepared calls retain their implementation guards. Changing
the type or value of a guarded scalar, declarations or hooks invalidates
a prepared RNG-free adapter.
Use `declare_forward_rng` / `declare_composed_forward_rng` to bind evidence to
the owned implementation and explicit children. Evidence uses weak references;
replaced children, changed forwards or copied declarations before adapter
construction become unknown and keep RNG replay. A bare contract without
implementation evidence cannot authorize skipping replay.
