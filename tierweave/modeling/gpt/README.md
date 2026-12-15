# GPT construction

This package composes a reference GPT from replaceable component, block and
model factories. Start here for architecture or construction changes; numerical
implementations live in the [component packages](components/README.md).
The broader ownership boundary is in [modeling](../README.md).

| File or directory | Responsibility and entry points |
| --- | --- |
| [config.py](config.py) | `GPTConfig` architecture dimensions and `GPTComponents` factory selections |
| [composition.py](composition.py) | `GPTBuilder`, scoped component choices, fresh construction and `ExecutionPart` declarations |
| [model.py](model.py) | `component_builder` for one named selection, `build_gpt`, default pre-norm residual blocks, sequential construction and explicit stage-local `build_pipeline_gpt` |
| [components/](components/README.md) | [Tensor and parameter formats](components/README.md#tensor-and-parameter-formats), [factory registration](components/README.md#register-a-factory) and [built-in comparisons](components/README.md#declare-a-built-in-comparison) |
| [__init__.py](__init__.py) | Public construction and capability-query exports |

`GPTComponents` selects the `embedding`, `attention`, `mlp`, `norm` and `head`
slots by registered name or factory. The default choices use learned token and
position embeddings, `auto` Attention, a GELU FFN, RMSNorm and an untied linear
head. A factory receives `GPTConfig` and returns a fresh module; a partial can
bind explicit process groups or backend options before construction.
Auto preserves SDPA training math and consumes a prepared integrated attention
capability when explicitly supplied in cached state. Inference adapters own
backend selection; modeling does not probe optional libraries or devices.
The sequential reference model declares `paged_decode_graph` for evaluation
with learned embeddings, RMSNorm, auto or integrated attention, dense GELU/SwiGLU
and a linear head using the default residual blocks. Its inference adapter
admits the actual model and prepared per-layer state operations before selecting
whole-model replay.

`GPTBuilder` is a construction context. Block factories own residual connections;
model factories own their forward signature, state flow and component wiring.
`ExecutionPart` records explicit execution views and original parameter paths.
Only declare a sequence of execution parts when calling them in order reproduces
the owning module's forward.

Training integration belongs to [training adapters](../../training/adapters/README.md).
This package does not create training engines or process groups. Parallel
components receive caller-created groups and the input layout required by their
factory. Importing the package leaves PyTorch and optional kernels unloaded;
constructing a selected module loads its implementation dependencies.

`build_pipeline_gpt(builder, layout=..., rank=...)` uses the shared
`PipelineLayout` chunk registry to construct only that rank's embedding, global-ID
blocks and/or head. The initial form has one chunk and at least one block per
stage, default block composition and registered component selections. It keeps
canonical parameter/cache names and explicit hidden/position/cache boundaries;
it does not schedule stages, transfer tensors or manage cache pages.
[`gpt_pipeline_adapter`](../../inference/adapters/pipeline.py) admits this
computation from outside modeling. See the
[PP example](../../../docs/inference_design.md#basic-pipeline-cached-execution).

| Task | Guide |
| --- | --- |
| Replace components, blocks or the whole model | [GPT composition](../../../docs/gpt.md) |
| Choose an implementation or inspect its requirements | [Component backends](../../../docs/component_backends.md) |
| Supply TP/SP, CP or EP groups and inputs | [Module parallelism](../../../docs/module_parallelism.md) |
| Declare packed weights or optimizer-visible logical parameters | [Parameter layouts](../../../docs/parameter_layouts.md) |

The default model accepts `forward(tokens, *, positions=None, cache=None)` and
declares state with `cache_specs()`. Its default blocks use keys such as
`blocks.0.attention`; custom composition owns its keys and sharing relationships.
Cached calls require eval plus no-grad execution and explicit positions matching
the supplied computation state. An Attention without `cache_spec()` is rejected before
cached execution. Ordinary calls retain the original Tensor-only training path,
including custom factories; execution parts remain training declarations.

The default components declare static state geometry. Blocks and models prepare
those specifications once and guard each provider's function and receiver.
Deep copies use their own corresponding modules. Ordinary cached forward
calls do not rediscover declarations. Custom dynamic providers
retain validation unless they explicitly promise `cache_spec_static` (Attention)
or `cache_specs_static` (Block) metadata. Changing a static declaration requires
rebuilding the model and its execution adapter.

See the [shared state protocol](../../core/model_state.py) for model-facing
computation access. A user implementation can supply dense or other compatible
storage without inheriting an inference class. Mode tags alone do not promise
an implemented cache interface or automatic precision alignment.
