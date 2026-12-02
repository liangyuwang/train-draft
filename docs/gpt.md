# Reference GPT

`tierweave.modeling.gpt` contains a small decoder-only GPT. Its default computation
is learned token/position embeddings, repeated pre-norm transformer blocks,
final norm and an untied vocabulary projection. The block itself is just:

```python
hidden = hidden + dropout(attention(attention_norm(hidden)))
hidden = hidden + dropout(mlp(mlp_norm(hidden)))
```

The model maps integer token IDs `[batch, sequence]` to logits
`[batch, sequence, vocab_size]`. Loss and label shifting belong to the caller.
Positions start at zero; inputs are full, unpadded sequences. No cache, packed
sequence mask, weight tying, TP/SP/CP implementation, inference engine or RL
system is introduced here.

## Construct and replace components

```python
from tierweave.modeling.gpt import GPTConfig, GPTComponents, build_gpt

config = GPTConfig(vocab_size=4096, max_seq_len=256, num_layers=4,
                   hidden_size=256, num_heads=8)
model = build_gpt(config, GPTComponents(
    attention="sdpa", mlp="swiglu", norm="rms_norm",
))
```

All five slots use the same factory signature, `factory(config) -> nn.Module`.
Norm, attention and MLP preserve `[batch, sequence, hidden]`; embedding consumes
token IDs; head produces vocabulary logits. Attention owns causal masking.
Residual connections and residual dropout stay in the default block. Norm and
MLP factories must preserve causal token independence themselves.

| Slot | Built-in implementations |
| --- | --- |
| `embedding` | `learned`: token and absolute-position embeddings |
| `attention` | `sdpa`, `eager`: causal multi-head attention with identical parameter names/shapes |
| `mlp` | `gelu`, `swiglu` |
| `norm` | `layer_norm`, `rms_norm` |
| `head` | `linear`: untied projection, without bias |

`intermediate_size` defaults to four times the hidden size for both MLPs;
SwiGLU therefore has more parameters at the same intermediate width. Built-ins
use ordinary PyTorch parameter initialization. RMSNorm always has a scale and
no bias; `bias` controls linear layers and LayerNorm. `dropout` controls embedding,
attention probabilities and both residual branches, and is disabled by `eval()`.

A decorator registers an implementation; the component selection chooses it:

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

A custom model owns its entire `forward`: it may carry multiple streams, pass
token/position context explicitly, or reuse differentiable intermediate tensors
across layers. These are invocation-local values, not mutable module attributes.
Its block input/output convention is chosen by that model; only the default
sequential model requires the ordinary hidden-state Tensor chain. The builder
does not impose a generic state dictionary or interpret architecture names.

See [the executable composition example](../examples/compose_gpt.py), which
uses a custom block and a shared differentiable input across layers:

```sh
python -m examples.compose_gpt
```

## Existing training engine

`tierweave.training.adapters.gpt_invocations(model)` reads the model's explicit
`execution_blocks()` declaration: ordered `(submodule_path, module)` pairs whose
sequential execution must reproduce its forward. The default GPT declares
embedding, each transformer block and head, preserving the original invocation
IDs and complete parameter paths, such as `blocks.0.attention.qkv.weight`.
Replacing attention does not create another scheduling boundary.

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
`FunctionalBlock` itself is still the pure buffer-free reference adapter; merely
registering a distributed component does not declare its collectives.

See [parallel contracts](parallel_contracts.md). Module participant groups differ
from parameter replica groups. Parameters still represent complete optimizer
units: TP-sharded optimization, including Muon's full-matrix semantics, is not
established by injecting an Attention implementation. This refactor adds no
parallel kernels, HC, Engram, YOCO, inference engine or automatic sparse loading.

Run the complete synthetic next-token example in a PyTorch environment:

```sh
python -m examples.train_gpt --device cpu
python -m examples.train_gpt --device cpu --residency streamed \
  --activation-policy retain --norm rms_norm --mlp swiglu
python -m unittest tests.test_gpt -v
```

The example shifts targets once and normalizes summed cross-entropy over all
microbatch tokens. `modeling` imports neither training nor runtime; importing
the model configuration and registering factories also does not load PyTorch.

## Future inference reuse

The same modeling layer is intended for training, prefill and decode. Future
cache-aware components will receive explicit per-call state; Model composition
may pass shared cache views to multiple layers. The current reference Attention
has no KV cache or incremental decode interface. Request policy and physical
cache storage remain engine/runtime responsibilities, following the
[future inference and KV cache design agreements](inference_design.md).
