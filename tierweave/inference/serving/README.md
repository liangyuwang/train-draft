# Serving policy

Serving owns generation jobs, retained sessions, batching, cancellation and
replica routing. It consumes the inference engine and does not own model math,
physical KV storage or native communication implementations.

| Source | Responsibility |
| --- | --- |
| [generation.py](generation.py) | `SamplingParams`, `TokenEvent`, `GenerationResult`, `GenerationHandle` and `SessionNotFoundError` |
| [scheduler.py](scheduler.py) | `InferenceServing`: bounded admission, batching, sampling, retained sessions and safe retirement |
| [worker.py](worker.py) | `run_serving_worker`: ordered distributed follower execution and stop/engine ownership |
| [routing.py](routing.py) | `InferenceRouter`: DP replica selection, session affinity and retirement accounting |
| [__init__.py](__init__.py) | Public serving exports without eager tensor imports |

The scheduler's request/session records and queues form one state machine. One
worker serializes every engine call and changes KV reservations, page budgets,
session ownership and request retirement together. Splitting source files does
not create extra state owners or alter execution order. Followers execute the
leader's commands; only the leader admits requests and samples tokens. Native
command transport remains in the [distributed backend](../backends/distributed.py).
The scheduler requests greedy token IDs or last-position scores for each row
that needs a new token. Intermediate prefill rows only advance KV. Stochastic
sampling uses the request's CPU generator. The same protocol serves TP, EP,
same-group TP+EP and basic PP. The PP last stage selects outputs on its device
and sends them to stage zero for publication or CPU sampling.

Generation types are independent of the scheduler. The router and the
[connection backend](../backends/connection.py) consume them directly. A handle's
public result may be cancelled before underlying work finishes; its
non-cancellable `retired` future records the actual cleanup decision. Successful
retirement is published after temporary KV release or safe session retention,
before the public result. Failed cleanup is reported through retirement and
shutdown without making physical resources reusable.

DP routes retained sessions to their original replica. Potentially blocking
endpoint calls and future callbacks do not run under the router's state lock.
Blocking serving/router operations belong on application threads, outside
completion callbacks. The connection backend adapts caller-established trusted
connections and follows the service's existing engine-ownership option; it does
not launch processes or choose replicas.

See the [inference guide](../../../docs/inference_design.md#distributed-serving-and-dp-replica-routing)
for distributed setup, DP routing and retained-session examples.
