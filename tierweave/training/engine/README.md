# Engine lifecycle

This package owns one `TrainingEngine` instance's phases, cache, version and
distributed selection protocol. Start at `train_step()` in [engine.py](engine.py).

| File | Responsibility |
| --- | --- |
| [engine.py](engine.py) | Construction, public properties and the step lifecycle |
| [phases.py](phases.py) | Phase registration, setup/storage mutation guards and admission checks |
| [plans.py](plans.py) | Compile requests, unbound template cache and cache records |
| [communication.py](communication.py) | Capability negotiation, collective setup errors and graph certification |
| [coalescing.py](coalescing.py) | Typed DP batch bindings and participant agreement |

The private phase/plan/communication method groups share the engine's existing
state; they are not independent engines and do not import `TrainingEngine`.
Cached templates must not retain per-step inputs. Those inputs are attached by
[compilation/bindings.py](../compilation/bindings.py) after plan selection.

The engine consumes state, policy, pipeline and compilation interfaces. It does
not import inspection tools. Generic execution belongs to `runtime.Executor`.
Public entry points remain `tierweave.training.TrainingEngine` and
`tierweave.training.engine.TrainingEngine`; the package also retains legacy
configuration/step-record exports.
