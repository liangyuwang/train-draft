# Optimizer algorithms

This package owns optimizer state/phase contracts and numerical update rules.
Start at [base.py](base.py) when implementing an optimizer.

| File | Responsibility |
| --- | --- |
| [contracts.py](contracts.py) | State tensors, numerical phases and versioned optimizer plans |
| [base.py](base.py) | Common optimizer lifecycle and execution interface |
| [config.py](config.py) | Validated algorithm configuration |
| [registry.py](registry.py) | Algorithm registration and lookup |
| [catalog.py](catalog.py) | Built-in algorithm declarations |
| [adamw.py](adamw.py), [muon.py](muon.py) | Algorithm-specific phase math |
| [norms.py](norms.py) | Gradient norm/finite statistics shared by update lowering |

Public entries include `Optimizer`, `OptimizerConfig`, `get_optimizer` and
`register_optimizer`. Optimizers consume complete registered optimization units;
placement and bucket packing do not change those units.

The store owns optimizer tensors and commit versions. Update task scheduling
lives in [compilation/updates.py](../compilation/updates.py). Keep mathematical
state transformations here without importing the engine, inspection or store.
