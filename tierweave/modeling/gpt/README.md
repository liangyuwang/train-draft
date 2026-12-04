# GPT construction

This package composes a reference GPT from replaceable component, block and
model factories. Start here for architecture or construction changes; numerical
implementations live in the [component packages](components/README.md).
The broader ownership boundary is in [modeling](../README.md).

| File or directory | Responsibility and entry points |
| --- | --- |
| [config.py](config.py) | `GPTConfig` architecture dimensions and `GPTComponents` factory selections |
| [composition.py](composition.py) | `GPTBuilder`, scoped component choices, fresh construction and `ExecutionPart` declarations |
| [model.py](model.py) | `build_gpt`, default pre-norm residual blocks and sequential model construction |
| [components/](components/README.md) | Functional families, implementation registration and capability contracts |
| [__init__.py](__init__.py) | Public construction and capability-query exports |

`GPTComponents` selects the `embedding`, `attention`, `mlp`, `norm` and `head`
slots by registered name or factory. The default choices use learned token and
position embeddings, SDPA attention, a GELU FFN, RMSNorm and an untied linear
head. A factory receives `GPTConfig` and returns a fresh module; a partial can
bind explicit process groups or backend options before construction.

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

| Task | Guide |
| --- | --- |
| Replace components, blocks or the whole model | [GPT composition](../../../docs/gpt.md) |
| Choose an implementation or inspect its requirements | [Component backends](../../../docs/component_backends.md) |
| Supply TP/SP, CP or EP groups and inputs | [Module parallelism](../../../docs/module_parallelism.md) |
| Declare packed weights or optimizer-visible logical parameters | [Parameter layouts](../../../docs/parameter_layouts.md) |

Component mode declarations describe supported computations. They do not add
an inference engine, persistent attention cache or automatic precision alignment.
