# Inference adapters

Adapters translate model computations to the inference engine's explicit
execution contract. Models do not implement an engine or depend on its cache
allocator. Start with [gpt.py](gpt.py) for the reference GPT or
[functional.py](functional.py) for another Torch model.

| File | Responsibility |
| --- | --- |
| [functional.py](functional.py) | `TorchModelAdapter`: prepared parameter/buffer injection, layout/schema guards and explicit cached calls |
| [gpt.py](gpt.py) | `gpt_adapter`: GPT limits, component precision admission and cache-kernel backend selection |
| [__init__.py](__init__.py) | Public adapter factories without eager tensor or optional-kernel imports |

The [shared injection mechanism](../../runtime/backends/module.py) preserves
ordinary module hooks and restores tensor slots after failures. Training uses
the same mechanism with its own gradient, replay and mode policies. Inference
adapters accept fixed eval models and frozen computation buffers. Kernel
workspaces are owned by [inference backends](../backends/README.md), prepared once,
counted in adapter `nbytes`, and closed only after engine completion.

Configure backend resources through the existing adapter entry point:
`gpt_adapter(model, backend_options={"flashinfer": {"workspace_bytes": 64 << 20}})`.
This supplies constructor options directly to the selected backend. The adapter
copies both mappings at construction, rejects options for unselected backends,
and shares compatible layers' backend instances. Option validation and defaults
remain in the backend; FlashInfer defaults to 32 MiB per prefill/decode workspace.
Model components declare implementation and computation requirements only.

One prepared adapter belongs to one engine. Rebuild it after topology, parameter
schema, binding, layout, hook or guarded configuration changes. Ordinary module
calls use prepared slots; custom attribute implementations retain Torch's full
functional-call fallback.

Configuration guards cover explicit computation and preparation requirements:
known Torch implementations' mathematical fields (for example RMSNorm epsilon,
Embedding renormalization and GELU approximation), declared forward-effect
attributes, cache identities/static declarations, and attributes selected by the
adapter. `gpt_adapter` additionally guards GPT configuration and admitted Liger
RMSNorm settings. Layout, binding, topology, mode, hooks, buffer mutation and
backend metadata retain their separate guards.

There is no blanket scan of scalar fields or public frozen dataclasses.
Diagnostic counters, log levels and unrelated immutable records may change.
Custom computations, including subclasses of known Torch modules, must name
their additional configuration through `guard_attributes`, for example
`guard_attributes=(("", "scale"), ("network", "config"))`. Empty paths address the
root module; other paths address registered submodules. The option is accepted
by both `TorchModelAdapter` and `gpt_adapter`. Values must be immutable scalars,
tuples or frozen dataclasses containing such values. Explicit frozen records use
identity guards; scalar/tuple guards compare types and values.

Attribute owners and current values are resolved at adapter construction. An
existing forward-effect declaration contributes its explicit attribute names,
even if its original RNG proof is no longer valid; inference does not reuse that
proof. Warm checks read only prepared locations. Authors remain responsible for
declaring custom computation settings and not mutating unguarded math or weights;
the adapter cannot infer arbitrary Python forward semantics.

See the [parent guide](../README.md),
[inference contract](../../../docs/inference_design.md) and
[development rules](../../../docs/development/README.md).
