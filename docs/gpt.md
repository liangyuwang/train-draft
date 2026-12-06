# Reference GPT

`tierweave.modeling.gpt` contains a small decoder-only GPT. Its default computation
is learned token/position embeddings, repeated pre-norm transformer blocks with
SDPA attention and GELU MLP, final RMSNorm and an untied vocabulary projection.
RMSNorm is the default for all normalization slots. The block itself is just:

```python
hidden = hidden + dropout(attention(attention_norm(hidden)))
hidden = hidden + dropout(mlp(mlp_norm(hidden)))
```

The model maps integer token IDs `[batch, sequence]` to logits
`[batch, sequence, vocab_size]`. Loss and label shifting belong to the caller.
Positions start at zero; default inputs are full, unpadded sequences. Alternative
TP/SP, EP and CP components are selected through the same factories below;
the default GPT has no distributed layout policy. Callers supply local inputs,
global positions and groups; see [module parallelism](module_parallelism.md).
The default SDPA/eager attention also accepts explicit cached state and absolute
positions for [incremental inference](inference_design.md). Packed sequences,
automatic weight tying and RL remain outside this reference model.

## Construct and replace components

```python
from tierweave.modeling.gpt import GPTConfig, GPTComponents, build_gpt

config = GPTConfig(vocab_size=4096, max_seq_len=256, num_layers=4,
                   hidden_size=256, num_heads=8)
model = build_gpt(config, GPTComponents(
    attention="sdpa", mlp="swiglu", norm="rms_norm",
))
```

All five slots accept a registered name or an ordinary callable with the same
factory signature, `factory(config) -> nn.Module`.
Norm, attention and MLP preserve `[batch, sequence, hidden]`; embedding consumes
token IDs; head produces vocabulary logits. Attention owns causal masking.
Residual connections and residual dropout stay in the default block. Norm and
MLP factories must preserve causal token independence themselves.

| Slot | Built-in implementations |
| --- | --- |
| `embedding` | `learned`: token and absolute-position embeddings |
| `attention` | `sdpa`, `eager`: causal multi-head attention with identical parameter names/shapes |
| `attention` | `gated_delta`: causal Gated DeltaNet reference; optional `fla_gated_delta` shares its parameter recipe |
| `mlp` | `gelu`, `swiglu` |
| `norm` | `rms_norm` (default), `torch_rms_norm` |
| `head` | `linear`: untied projection, without bias |

`intermediate_size` defaults to four times the hidden size for both MLPs;
SwiGLU therefore has more parameters at the same intermediate width. Built-ins
use ordinary PyTorch parameter initialization. RMSNorm always has a scale and
no bias; `bias` controls the attention and MLP linear layers. `dropout` controls embedding,
attention probabilities and both residual branches, and is disabled by `eval()`.
LayerNorm and its Liger implementation have been removed; existing LayerNorm
checkpoints require an explicitly supplied custom component with the matching
architecture and parameters.

`@register_component` publishes an implementation; `GPTComponents` or
`@use_components` selects it for construction:

```python
from tierweave.modeling.gpt import register_component

@register_component("mlp", "relu")
def relu_mlp(config):
    from torch import nn
    return nn.Sequential(
        nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias),
        nn.ReLU(),
        nn.Linear(config.intermediate_size, config.hidden_size, bias=config.bias),
    )

model = build_gpt(config, GPTComponents(mlp="relu"))
```

Registration does not execute the factory. Duplicate registrations are rejected;
each call must construct a fresh module. Selection happens during construction,
before adapting or compiling the model. Replacing a component does not imply
checkpoint compatibility: its own parameter schema may differ. SDPA and eager
attention deliberately share a schema; whole models can exchange `state_dict()`
when their other choices agree. Save architecture/component choices alongside
the state dictionary and rebuild the model to load it.

Gated DeltaNet is a separate mathematical family from softmax attention. Its
reference and FLA implementations use the same no-short-convolution recipe,
zero initial state per sequence and dropout zero. See
[Gated DeltaNet and FLA](component_backends.md#gated-deltanet-reference-and-fla)
for exact equations, factory options and external dependencies.

Pass a callable directly when an implementation needs explicit construction
settings or group handles. For example:

```python
from functools import partial
from tierweave.modeling.gpt.components import build_expert_parallel_moe

components = GPTComponents(
    mlp=partial(build_expert_parallel_moe, group=ep_group, process_group=ep_process_group,
                num_experts=8, top_k=2),
)
```

`ep_group` is an existing `core.GroupSpec`, and `ep_process_group` is its native
handle; `process_groups.resolve(name)` returns both directly. No wrapper or
process-group creation is inserted into the component registry. The same choices work
in `layer_components`. Factories must still return fresh modules. Persist the
factory's construction recipe and rebuild its native group bindings when loading;
callables and process-group handles are not a serializable architecture config.
See [module parallelism](module_parallelism.md) for CP inputs and training setup.

Registered implementations also declare immutable kernel capabilities: supported
`training`, `prefill` and `decode` modes, correlated input/weight/output precision
recipes, forward/backward arithmetic guarantees and logical communication groups.
Query `list_components(kind, mode=..., input_dtype=..., output_dtype=...)`
or `get_component_info(kind, name).to_dict()` without importing any backend. See
[component backends and capabilities](component_backends.md) for the full
property list, optional attention and MoE implementations and
selection examples. To validate a chosen recipe during training, call
`bind_component_contract(component, "bfloat16", mode="training")` before
constructing invocations. Learned embeddings instead use names such as
`"int64-bfloat16"`. The final parameter storage must match the selection;
the binding does not cast weights or infer precision from initial tensors.
Composite execution units retain component-level declarations without inferring
their outer activation dataflow. See [precision contracts](precision.md#component-recipe-bindings).

## Compose blocks and models

Block and model composition use ordinary factory callables. They do not require
another registration system or a particular external kernel library:

```python
model = build_gpt(
    config,
    components,
    block_factory=my_block_factory,       # (builder, layer_index) -> nn.Module
    model_factory=my_model_factory,       # (builder) -> nn.Module
    layer_components=per_layer_choices,  # optional, one GPTComponents per layer
)
```

The construction-only `GPTBuilder` has a small interface:

| Member | Meaning |
| --- | --- |
| `config`, `components`, `layer_components` | Architecture dimensions and global/per-layer component choices |
| `component(kind, layer_index=None)` | Construct a selected component; omit the index for global choices |
| `block(layer_index)` | Call the supplied block factory for that layer |

`build_transformer_block(builder, layer_index)` and
`build_sequential_gpt(builder)` are the public default factories. A custom block
can use selected components, wrap an existing library block, or compose a
different residual/multi-branch structure. A factory may select different block
implementations by layer index. Global component choices control the default
embedding and head; per-layer choices control the default transformer blocks.

Use `@use_components` to bind implementation choices to a Block or Model
factory without changing its composition:

```python
from tierweave.modeling.gpt import (
    build_sequential_gpt, build_transformer_block, use_components,
)

@use_components(attention="eager", mlp="swiglu")
def my_block(builder, layer_index):
    return build_transformer_block(builder, layer_index)

@use_components(norm="rms_norm")
def my_model(builder):
    return build_sequential_gpt(builder)

model = build_gpt(config, block_factory=my_block, model_factory=my_model)
```

The same decorator is exported by `tierweave.modeling.gpt.components`. Each
keyword accepts the same registered name, callable or bound `partial` as
`GPTComponents`. For example, `@use_components(mlp=partial(
build_expert_parallel_moe, group=ep_group, process_group=ep_process_group, num_experts=8))` binds an existing
group without creating one or changing the training adapter requirements.

The decorated factory receives a local builder view. Explicit fields override
both global and per-layer selections within that call; omitted fields retain
their inherited values, including differences between layers. A Model decorator
therefore reaches its child blocks and global embedding/head construction. A
Block decorator changes only its own construction scope, leaving sibling blocks
and the model's final norm/head unaffected. For nested or stacked decorators,
the inner decorator wins on overlapping fields. Factory arguments and return
values are otherwise unchanged.

Selection uses `GPTComponents` validation and the existing resolver. Slot names
and value types are checked at decoration; registered names resolve when the
factory is called, so their implementations may be registered later. Decoration
does not import kernels or construct modules. Parent builders and registry
defaults are never modified, including when construction raises. Fresh-module
checks remain shared across nested scopes.

The default model's `components` and `layer_components` describe its Model
construction scope. They do not record further local overrides inside custom
Block factories; constructed registered components retain their actual
`ComponentInfo`. Persist the decorated factories' construction recipe along
with any explicit choices when saving a model.

A custom model owns its entire `forward`: it may carry multiple streams, pass
token/position context explicitly, or reuse differentiable intermediate tensors
across layers. These are invocation-local values, not mutable module attributes.
Its block input/output convention is chosen by that model; only the default
sequential model requires the ordinary hidden-state Tensor chain. The builder
does not impose a generic state dictionary or interpret architecture names.

## Existing training engine

`tierweave.training.adapters.gpt_invocations(model)` reads the model's explicit
`execution_blocks()` declaration: ordered `(submodule_path, module)` pairs or
`ExecutionPart(id, module, parameter_paths)` records whose sequential execution
must reproduce its forward. The default GPT declares
embedding, each transformer block and head, preserving the original invocation
IDs and complete parameter paths, such as `blocks.0.attention.qkv.weight`.
Replacing attention does not create another scheduling boundary.

To split the default residual block into attention and FFN invocations, use
`model_factory=partial(build_sequential_gpt, split_blocks=True)` with the same
`build_gpt` entry point. Each block's `execution_parts()` explicitly declares
its two residual computations; custom blocks supply their own declarations.
An `ExecutionPart` registers the actual component submodules in an execution
view and maps its local parameter names to original model paths. The adapter
checks identities, aliases and coverage; the usual functional/RNG/schema guards
apply to the view. Parameter names and `state_dict()` remain unchanged, including
`attention_norm`, `attention`, `mlp_norm` and `mlp`. Parameter-free, buffer-free
modules such as residual dropout may be shared between parts; trainable ties
across invocations remain unsupported. Declaring a part is an explicit claim
that it reproduces that section of forward; it does not trace arbitrary Python
or infer boundaries from communication markers. This lets attention and FFN
bind different TP/EP groups without a parallel-specific model class.

Without this declaration, the adapter wraps the **whole model** as one
`FunctionalBlock` named `model`, retaining its original parameter keys. This
keeps cross-layer dependencies and gradients intact. It makes no assumption
about the meaning of attributes named `embedding`, `blocks` or `head`. A model
author must not declare a simple chain if its forward needs additional shared
values. Whole-model adaptation retains the existing single-Tensor external
input/output contract and has coarser offload/recompute granularity. Fine-grained
training across structured-state boundaries requires a separate adapter.

The adapter does not allocate a store, choose an optimizer, or move parameters.
The caller builds the parameter layout/store, then moves the model blueprint to
`meta`; the store owns numerical weights. With the default invocation factory,
training components must obey the buffer-free, pure functional/recompute contract, including no
in-place parameter/input changes or mutable hidden state. This first adapter
requires trainable parameters and rejects ties across execution blocks.

## Existing libraries and parallel components

Component/block/model factories may import and wrap existing high-performance
libraries lazily, and close over their settings or explicitly supplied parallel
group handles. No library is imported, installed or selected automatically.
Model computation belongs to these implementations: MoE can own EP routing and
dispatch/combine; Attention can own TP/SP/CP operations. The shared framework
continues to own declared communication ordering, completion, weight lifetimes
and optimizer ownership.

For a distributed or stateful library, pass
`invocation_factory(id, module, parameter_names, *, activation_policy)` to
`gpt_invocations`. It returns an `Invocation` with the library's training adapter
and, when applicable, its `BlockCommunication`. The helper preserves the declared
IDs, parameter mapping and activation policy. A custom adapter owns explicit
buffer/replay semantics, gradient contributions and asynchronous completion.
`FunctionalBlock` itself is still the pure buffer-free reference adapter. The
default `gpt_invocations` path rejects explicit parallel declarations unless a
suitable invocation factory is supplied. Registering a component name alone
does not declare its collectives.

The bundled EP MoE, CP Attention and TP/SP Attention factories are exposed by
`gpt/components/__init__.py`, with their math in
[`components/ffn/moe.py`](../tierweave/modeling/gpt/components/ffn/moe.py) and
[`components/attention/softmax.py`](../tierweave/modeling/gpt/components/attention/softmax.py).
The functional directories `attention`, `ffn`, `norm`, `embedding` and `head`
contain one file per mathematical family, including its implementation factories.
TE Attention and DeepGEMM grouped computation delegate native adaptation to
[modeling backends](../tierweave/modeling/backends/README.md), keeping parameters,
mathematical composition and registration in the component family.
Dense MLP and MoE share the `ffn` directory while preserving `GPTComponents.mlp`
and catalogue `kind="mlp"`. Configuration and block/model composition stay at
the `gpt/` level. Existing `from tierweave.modeling.gpt.components import ...`
imports use the same entry point for retained implementations. See the
[component source map](component_backends.md) for navigation and maintenance rules.
Attention TP offers `build_tensor_parallel_attention` for the native reference
and `build_torch_tensor_parallel_attention` for official PyTorch DTensor/TP
execution. The latter is registered as `torch_tensor_parallel`; both take
explicit existing groups and share local parameter names, canonical global
shard coordinates and optimizer units. The official implementation's DTensor
views are temporary execution representations of the injected local weights.
See [TP/SP setup](module_parallelism.md#attention-tp-with-default-sp).
They carry explicit group/signature declarations. The native training factory
`make_parallel_invocation_factory()` reads these declarations per execution unit
and builds the existing communication contracts; the runtime continues to own
group creation, scheduling and completion. There is no separate modeling
parallel-strategy registry.

See [parallel contracts](parallel_contracts.md). Module participant groups differ
from parameter replica groups. Parameters still represent complete optimizer
units: TP-sharded optimization, including Muon's full-matrix semantics, is not
established by injecting an Attention implementation. This refactor adds no
custom parallel kernels, HC, Engram, YOCO or automatic sparse loading.
Executable EP/CP modules and their training adapter are now available through
[module parallelism](module_parallelism.md), alongside attention-only TP with default SP. CP Attention
expects caller-supplied sequence shards, including a consistent global position
policy in the surrounding model.

Run the model regression tests in a PyTorch environment:

```sh
python -m unittest tests.test_gpt -v
```

`modeling` imports neither training nor runtime; importing
the model configuration and registering factories also does not load PyTorch.

## Cached inference reuse

Training, prefill and decode share the same modeling layer. Default GPT accepts
`positions` and a state-keyed `cache` mapping of shared `AttentionState` protocols;
`cache_specs()` declares its KV requirements. `gpt_adapter` resolves these before
execution and binds concrete state views and prepared computation instances.
Reusable Linear/MoE kernels live in modeling backends; the adapter owns their
instances and weight-version lifetime. Paged cache adaptation stays in inference. SDPA/eager
preserve their original no-cache training path and add
cached execution. FlashInfer supplies optional paged prefill/decode kernels.
Custom Block/Model factories can define their own producer/consumer composition;
shared state is not required to identify a layer number. Request policy and
physical storage stay in inference/runtime. See the
[inference guide](inference_design.md) for the current API and limitations.
