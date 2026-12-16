# Weight handoff

`weight_handoff.bind` connects disjoint training and inference processes in a
caller-owned PyTorch process group. The binding exchanges local weight layouts
once, plans source-to-target rectangles and prepares a matched P2P schedule.
Each publication delivers an independent compute-weight store on every target.

For [FSDP](../../docs/training_sharding.md#single-stage-fsdp), the training
endpoint maps committed master intervals to rectangular views. It holds
readers during the transfer, including for empty participants. Keep the
source drained and specify canonical identities for renamed shards.
`link.host_staging_bytes` counts the CPU wire buffer only. Destination
storage, backend allocations and control metadata have separate costs.

```python
from tierweave import inference, training
from tierweave.orchestration import weight_handoff

def local_endpoint():
    if is_training_rank:
        return training.weight_source(trainer, parameter_shards=training_shards)
    return inference.weight_target(inference_adapter, device=device)

link = weight_handoff.bind(group=bridge_group, endpoint=local_endpoint,
                           max_staging_bytes=32 << 20)
if is_training_rank:
    step = trainer.train_step(batches, loss)
    link.publish(version=step.version)
else:
    published = link.receive()
    with inference.InferenceEngine(inference_adapter, weights=published.store,
                                   model_version=published.version, device=device) as engine:
        run_rollout(engine)
```

The application chooses which completed training steps to publish. Every
source calls `publish` for the same version and each target calls `receive`
once per publication. A receiver learns the version from the sources. Bindings
can be reused when versions skip steps. Rebind after changing layouts, devices
or group membership. Ranks must issue collective operations in matching order.
An endpoint factory lets all ranks see local model-declaration failures at bind.

## Layout and transport

The training helper accepts a `TrainingEngine` or `ParameterStore`. A complete
weight can use its store key as its logical name. A `parameter_shards` entry
maps a physical key to a named global `ParameterShard` for renamed or sliced
weights. The inference helper uses the adapter's declarations, canonical names
and storage dtypes. Each endpoint describes only its local slots. The binding
translates their participant identifiers to actual group ranks. Sources declaring
the same logical coordinates and local ordering promise equal values at the
announced version. Binding chooses one sender per source shard and destination
participant, distributing work across equivalent replicas.

Use Gloo for CPU transport or NCCL for CUDA. For NCCL, set the rank's current
CUDA device before initializing its process group. An optional `control_group`
with the same participants can use Gloo for admission and completion. The
application owns group creation, timeouts and teardown. A common distributed
world and a working bridge group are prerequisites.

Rectangles are packed and, when necessary, tiled into bounded wire buffers.
`link.staging_bytes` is the allocated wire-buffer size on this rank for each
publication. The minimum of the participants' requested budgets bounds it.
Destination weights, runtime CPU mirrors, control metadata and transport-library
allocations have separate costs. Resident sources read the current device
tensor and streamed sources read the current CPU backing. Floating destinations
accept the same conversions as inference loading. Encoded weights and scales
retain their explicit storage types.

## Completion and ownership

Publish between completed training steps. The source store holds read leases
through the blocking handoff. Training can begin its next step after publish
returns. Target ranks receive into fresh, private storage and agree on success
before exposing it. The caller owns the returned store and supplies the
matching version to a fresh inference engine. An existing engine and its KV
cache can continue using their previous store while it is retained.

An admission or target-finalization failure discards the candidate. Once the
cause is resolved, participants can retry that generation. A payload transport
failure invalidates the link. Each batch attempts every posted wait. If a
nonempty batch has no completion handle, or a wait raises or returns
`False`, the link retains its wire buffer and skips
the copy into destination weights. Recovery requires healthy process groups.
Application code controls request routing, rollout retirement and retries.

The [GRPO recipe](../../examples/grpo/README.md)
publishes a dense policy to separate rollout workers. Each rollout replica
has its own handoff group with the trainer and can receive a version independently.
With two TP ranks per replica, the plan partitions attention and MLP weights. Each new
rollout supplies the training worker with sampled actions and their behavior
log-probabilities. The [distributed regression](../../tests/test_weight_handoff_distributed.py)
also checks prefill and decode after transferring between different shard axes.
