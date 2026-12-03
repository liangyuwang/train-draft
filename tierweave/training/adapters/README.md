# Training adapters

Adapters map model/kernel behavior to explicit training invocations, precision
and completion contracts. Start with [contracts.py](contracts.py).

| File | Responsibility |
| --- | --- |
| [contracts.py](contracts.py) | Blocks, invocations, saved-state and gradient-sink protocols |
| [functional.py](functional.py) | Functional PyTorch blocks with retain/recompute behavior |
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

Model math and component factories remain in `modeling`. Backend dependencies
are loaded only when their execution path is selected. Declare all distributed
work and its true completion so the training graph can retain inputs and state
until every consumer has finished.
