# Cached execution

The engine consumes an explicit inference adapter. It owns each cached call's
weight readers, append transaction, runtime execution and completion decision.
It does not discover model components or schedule generation requests.

| Source | Responsibility |
| --- | --- |
| [execution.py](execution.py) | `InferenceEngine`: preparation, collective admission, execution, commit/rollback and completion-safe close |
| [graph.py](graph.py) | Compute/download graph construction and declared communication certification |
| [__init__.py](__init__.py) | Public engine export |

Graph construction acquires no invocation resources. The same prepared graph is
bound to current tokens, cache reservation and weight lease for each call.
Admission and outcome agreement remain with the engine; the native transport
lives in [backends/distributed.py](../backends/distributed.py). Model discovery
belongs to [adapters](../adapters/README.md).

Prefill and decode use the same execution path. Successful completion commits
the entire append batch. Rollback and weight-reader release require confirmed
runtime completion; otherwise the engine retains the affected resources.
The [inference guide](../../../docs/inference_design.md) describes caller-owned
groups, fixed model versions and supported layouts.
