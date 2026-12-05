# Inference backends

These adapters prepare tensor cache views and external kernel resources for
[inference](../README.md). Request admission, page assignments and valid lengths
remain in the cache owner; model computation consumes the small
[shared state protocol](../../core/model_state.py). Device selection, memory
pools and completion reuse [runtime backends](../../runtime/backends/README.md).

| Source | Responsibility |
| --- | --- |
| [torch.py](torch.py) | Runtime-backed KV storage, per-call tensor geometry, mutation guards and paged computation views |
| [flashinfer.py](flashinfer.py) | Prepared optional FlashInfer workspace, wrappers and paged attention execution |
| [__init__.py](__init__.py) | Inert package entry |

Backend constructors own resource options, defaults and validation. The
[GPT adapter](../adapters/gpt.py) forwards its copied `backend_options` mapping
directly to the selected constructor; attention components carry no workspace
budget. FlashInfer's `workspace_bytes` defaults to 32 MiB for each of its prefill
and decode workspaces, shared by compatible layers in one prepared adapter.

Prepare metadata once per invocation on its execution lane. Persistent backend
resources have explicit ownership and byte accounting; retired views do not
retain page tensors. Follow the [development guide](../../../docs/development/README.md)
and [inference contract](../../../docs/inference_design.md) when adding a backend.
