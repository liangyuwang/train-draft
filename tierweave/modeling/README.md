# Modeling

This package owns model computation, component factories and their mathematical
contracts. The reference GPT is composed from replaceable Component, Block and
Model factories. Training and inference adapt those modules from outside this package.

Start with the source map below, then read the relevant family's opening index
and locate its factory symbol. Detailed configuration, backend requirements and
examples live in the linked guides; this page is the navigation entry point.

The [GPT directory guide](gpt/README.md) covers model construction; the
[component directory guide](gpt/components/README.md) links each functional family.

## Source map

| Source | Responsibility |
| --- | --- |
| [Shared model-state contract](../core/model_state.py) | `KVCacheSpec` geometry and `AttentionState` computation protocol; concrete cache implementations stay outside modeling |
| [backends](backends/README.md) | Native TE Attention, DeepGEMM grouped computation and prepared FlashInfer projection/expert kernels |
| [gpt/config.py](gpt/config.py) | Architecture settings and component selections |
| [gpt/composition.py](gpt/composition.py) | `GPTBuilder`, fresh factory construction, scoped overrides and explicit execution parts |
| [gpt/model.py](gpt/model.py) | Default residual blocks, full/stage-local GPT composition and explicit execution boundaries |
| [components/__init__.py](gpt/components/__init__.py) | Component exports and functional package index |
| [components/registry.py](gpt/components/registry.py) | Registration, selection, capability queries and explicit contract binding |
| [components/_benchmark.py](gpt/components/_benchmark.py) | Local GPT benchmark inputs, module preparation and gradient observations |
| [components/contracts.py](gpt/components/contracts.py) | Correlated mode, precision and communication requirements |
| [components/precision_recipes.py](gpt/components/precision_recipes.py) | Shared declarations selected explicitly by factories |
| [components/utils.py](gpt/components/utils.py) | Shared tensor/group guards, prepared projections and scoped kernel bindings |
| [components/parallel_linear.py](gpt/components/parallel_linear.py) | Official PyTorch TP projection hooks and temporary DTensor views of local weights |
| [attention/softmax.py](gpt/components/attention/softmax.py) | Causal softmax attention, including local, CP and native/PyTorch DTensor TP/SP implementations |
| [attention/benchmark.py](gpt/components/attention/benchmark.py) | Eager and SDPA full-sequence training comparison |
| [attention/gated_delta.py](gpt/components/attention/gated_delta.py) | Gated DeltaNet reference recurrence and optional FLA implementation |
| [ffn/dense.py](gpt/components/ffn/dense.py) | Dense feed-forward computation with configurable activation/gating |
| [ffn/moe.py](gpt/components/ffn/moe.py) | Routed expert computation and its local/distributed implementations |
| [norm/rms.py](gpt/components/norm/rms.py) | RMS normalization implementations |
| [norm/benchmark.py](gpt/components/norm/benchmark.py) | RMSNorm output and gradient comparison |
| [embedding/learned.py](gpt/components/embedding/learned.py) | Token and learned absolute-position embeddings |
| [head/linear.py](gpt/components/head/linear.py) | Untied vocabulary projection |

Directories divide components by function. Each implementation file groups one
configurable mathematical family, with its reference and backend variants.
Head configuration, activation choices and backend names do not require extra
directory levels. Dense MLP and MoE share `ffn/` and retain the public `mlp`
selection slot. Softmax attention and Gated DeltaNet are separate families.

Equivalence requires matching configuration, parameters, routing semantics and
logical input/output layout mappings. Floating-point arithmetic and reduction
order can differ between implementations. The attention and RMSNorm cases
measure those differences alongside completion time for a selected workload.
[GPT component comparisons](gpt/components/README.md)

## Find the relevant guide

| Task | Start here |
| --- | --- |
| Construct GPT or replace Component, Block and Model factories | [GPT composition](../../docs/gpt.md) |
| Select a backend or inspect its dependencies and supported combinations | [Component backends](../../docs/component_backends.md) |
| Declare direct/packed parameters and connect backend weight views | [Parameter layouts](../../docs/parameter_layouts.md) |
| Bind compute/communication recipes to training precision policies | [Precision contracts](../../docs/precision.md) |
| Consume per-step controls and preserve them for backward | [Step-dependent behavior](../../docs/step_behavior.md) |
| Integrate TP/SP, EP or CP modules with explicit input shards and groups | [Module parallelism](../../docs/module_parallelism.md) |
| Construct stage-local GPT for cached PP execution | [Pipeline inference](../../docs/inference_design.md#basic-pipeline-cached-execution) |
| Integrate kernel communication and full completion semantics | [Fused operations](../../docs/fused_operations.md) |
| Select shared communication implementations without splitting fused kernels | [Communication operations](../../docs/communication_operations.md) |
| Understand planned inference/cache ownership | [Inference design](../../docs/inference_design.md) |
| Change package boundaries or implement a new component | [Development standards](../../docs/development/README.md) |

## Optional backends and evidence

Optional libraries remain external dependencies; the repository contains their
integration code and requirements. Selected factories or their execution
adapters load dependencies during preparation. There is no automatic
installation or silent substitution of a fixed implementation. GPT's default
`auto` Attention explicitly permits setup-time selection of a prepared cached
kernel; [its contract](../../docs/component_backends.md#flashinfer-cached-attention)
preserves the SDPA training path and explicit overrides.

Factory registration is the capability source: modes, valid input/output and
compute precision combinations, communication groups, parameter schemas,
default layout recipes and backend constraints. Concrete modules declare their
actual parameter layouts. Use `get_component_info` or `list_components` to
inspect registered capabilities without loading kernels.
Keep the component package maps and each family file's index current when
adding implementations; the full backend catalogue belongs in its guide.

Capabilities describe support under declared conditions. They do not prove that
a dependency is installed, a target GPU works or a performance claim was
measured. Runtime checks and the [validation record](../../docs/validation.md)
provide separate evidence. Contract selection does not cast weights or enable
automatic precision alignment.

## Ownership and integration

Modeling may depend on shared `core` contracts and `communication` operations.
Native collectives use prepared registered bindings; model-specific compute and
communication fusion retains its complete component semantics.
Runtime storage, allocation and
execution mechanisms stay in `runtime`; training schedules, state and completion
adapters stay in [training](../training/README.md). Modeling imports neither
layer. Importing this package also leaves PyTorch and optional kernels unloaded.

Modules may read `core.current_step_context()` for declared per-step scalar
controls. Keep their allowed values within the component's resource, precision,
communication and RNG contracts. Custom autograd functions save backward
controls during forward; arbitrary autograd workers do not inherit Python
context variables automatically.

Backend details stay with that backend; shared declarations and guards belong in their
common owning layer, following the development standards above.

Reusable native computation belongs to [modeling backends](backends/README.md),
including kernel imports, CUDA capability checks, quantization and operand-layout
conversion. They consume explicit computation inputs and bindings, not runtime
services or GPT configuration. The caller owns each prepared resource and its
safe lifetime. Inference adapters
currently create the selected Linear/MoE instances, bind weight leases and model
versions, account derived storage and release it after execution completes.
Kernel mode declarations still determine whether training, prefill or decode
is supported; source placement does not add backward capability.

TE's native core and DeepGEMM's grouped GEMM/autograd adaptation live in those
backends. Components retain parameter identity, mathematical composition and
layout declarations. DeepEP routing remains a shared communication operation;
training completion and failure cleanup stay in the corresponding adapters.

Communicating components receive explicit existing groups and input layouts.
Their [training adapters](../training/adapters/README.md) translate declarations
into invocation protocols and completion requirements. Group creation and model
input sharding remain explicit caller responsibilities.

Stage-local GPT construction consumes the shared `PipelineLayout`; the model
contains only its declared local computation and cache geometry. Inference
admission, pipeline stage order and completion stay outside modeling. Native
replicated-token EP is another component recipe over the shared expert routing
implementation; it preserves inference token boundaries without changing the
training recipe's independent-token semantics.

Component `prefill`/`decode` tags describe supported calculations. Default GPT
now accepts explicit positions and cache views; SDPA/eager and optional
FlashInfer implement cached attention. Other Attention implementations still
need their own state interface; a mode tag alone does not create one.
Modeling declares geometry and consumes the shared `AttentionState` protocol:
explicit positions, append/read semantics, or a prepared attention capability.
It does not depend on a concrete paged view, request lifecycle or workspace.
The [inference adapters](../inference/adapters/README.md) prepare model schemas
and parameter injection; [inference backends](../inference/backends/README.md)
provide concrete paged views and cache-specific kernel resources. Page assignment and committed
lengths stay in inference, while physical storage and completion reuse runtime.
