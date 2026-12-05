# Inference

Inference owns sequence state, cache capacity and request scheduling. Model math
and cache formats belong to [modeling](../modeling/README.md); physical storage,
compute weights and completion belong to [runtime](../runtime/README.md).
There is no dependency on training.

| Source | Responsibility |
| --- | --- |
| [contracts.py](contracts.py) | Model-independent `InferenceAdapter` and `ModelLimits` |
| [adapters](adapters/README.md) | Prepared model admission, parameter injection and GPT adaptation |
| [backends](backends/README.md) | Paged tensor access and optional kernel/workspace adaptation |
| [engine.py](engine.py) | `InferenceEngine`: adapter calls, `WeightStore` readers and `Executor` completion |
| [cache.py](cache.py) | `PagedKVCache`: bounded pages, sequence lengths and transactional append reservations |
| [serving.py](serving.py) | `InferenceServing`: in-process concurrent submissions, batching, streaming and cancellation |
| [__init__.py](__init__.py) | Public exports; importing them does not load Torch or kernels |

Start with the [inference guide](../../docs/inference_design.md) for usage,
ownership and first-stage limitations. The engine accepts an explicit adapter
and pins a complete weight version. `gpt_adapter(model)` adapts an evaluation GPT;
other models can supply the same inference contract. Prefill and decode are two entry points of
the same executor. A serving instance exclusively borrows that engine until
closed; HTTP, prefix sharing and distributed inference are future work.

See the [parent source map](../README.md) and
[development rules](../../docs/development/README.md) before extending this layer.
