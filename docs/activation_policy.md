# Per-block recompute and retain

`FunctionalBlock` accepts `activation_policy="recompute"` (the default) or
`"retain"`. The policy applies to the block, independently of parameter residency,
optimizer ownership and communication buckets. No attention/MLP/MoE semantics
are inferred. Both policies work with resident, streamed and mixed weights.

```python
from tierweave.training import EngineConfig, Invocation
from tierweave.training.adapters import FunctionalBlock

calls = (
    Invocation("first", FunctionalBlock(first_module, first_parameter_names,
        activation_policy="retain"), activation_bytes=first_saved_bytes),
    Invocation("second", FunctionalBlock(second_module, second_parameter_names,
        activation_policy="recompute"), activation_bytes=second_saved_bytes),
)
config = EngineConfig(prefetch_depth=1, max_retained_bytes=retained_budget)
```

The byte values above are supplied upper bounds for the intended input shape;
the framework does not invent them from parameter shapes. They can be omitted
when no retained-state budget is requested. `Invocation` snapshots its block's
policy. In-place policy mutation is rejected before compiling another step.
To select another policy at a drained step boundary, register a named phase
with separate block adapters sharing the same parameter keys. The phase must
preserve the existing set of retained streamed keys and fit the reserved
transfer slots; otherwise rebuild the engine and store. Resident policies can
change without adding retained weight storage, subject to the phase's declared
activation budget. See [phase selection](scheduling.md#phase-compatibility).
For repeated uses with different policies, construct separate block adapters.

## Numerical behavior

Recompute forward runs without an autograd graph, saving block inputs/outputs
and default CPU/CUDA RNG state. Backward reloads the same parameter version,
replays the forward and differentiates that graph. RNG isolation covers only
the replayed forward. Its exit restores the caller's current RNG state before
the actual backward, so a custom backward that samples the default generators
advances them normally. Default CPU and the input CUDA device's generators are
covered; Python/NumPy, explicit generators, other devices and kernel-owned RNG
need an explicit adapter contract.

Retain forward builds an autograd graph with unique injected parameter leaves
and a detached input leaf. Its public output is detached so the training engine
still connects blocks with explicit backward tasks. Backward uses the original
graph and the original, still-valid forward weight lease; it does not rerun the
module. After backward completion the record releases graph references, then
the weight lease retires. These two ordered operations share one CPU task;
if record cleanup fails, the weight reader is not released. Publication and
microbatch/cache retirement depend on that task's completion. Recompute keeps
record and weight cleanup independently scheduled. A record can be
differentiated only once.

Both paths preserve parameter versions, accumulate each shared parameter's
contributions and protect escaping weight aliases. Modules must remain pure and
buffer-free. Retain uses the original forward's stochastic results and does not
capture or replay RNG. This interface does not implement activation offload,
selective operator recomputation or arbitrary stateful module semantics.

Saved inputs share storage instead of making a defensive copy. Version-counter
checks reject ordinary in-place input changes during forward, between forward
and backward, and during replay/backward. Inference tensors without version
counters and training under inference mode are rejected. These checks do not
inspect data or detect native writes that bypass PyTorch version tracking;
input/parameter mutation, persistent Python state changes and replay-dependent
mathematical behavior remain adapter contract violations. Tensor dtypes and
casts remain explicit; this feature does not enable autocast.

Communicating adapters declare `Invocation.communication` for their whole
forward and backward phases. For recompute, the backward contract covers replay
as well as differentiation; its signature includes the activation policy.
The joint planner checks matching participants and phase sequences before
execution. A fused replay-plus-backward kernel can remain one task. See
[block communication contracts](fused_operations.md#block-communication-in-training-plans).

## Weight lifetime and prefetch safety

For resident weights, a separate task acquires the reader before forward.
With retain, backward uses that same lease. Streamed parameters used
by any retain block receive a separate typed device cache, deduplicated by key.
Each step stages and loads this cache once; all relevant consumers wait for the
load completion. Other recompute blocks using the same keys reuse this cache.
Cached bytes do not grow with microbatch count. The remaining streamed weights
continue using bounded transient prefetch slots.

This explicitly trades memory for avoiding recomputation: cached streamed keys
remain on the device through their last use in the step. Their CPU backing and
publication policy remain unchanged. Cache storage is preallocated and reused,
while the current-version cache lease is retired each step. It does not return
that allocation to the device allocator after every step.

Retain forward retires its host staging/prefetch window after forward completes,
while its weight reader survives until backward. It never keeps a transient
weight slot waiting for backward. Thus prefetch depth one does not create the
cycle "next forward waits for release, release waits for backward, backward
waits for next forward". Cache retirement waits for every retained or recomputed
reader of its keys and is included in final cleanup.

Publication also respects autograd's mutation tracking. Disjoint resident views
can share an arena's version counter. All local retained graphs therefore retire
before CPU master application or weight publication; gradient reduction and
optimizer computation can still start earlier. CPU fallback additionally waits
for all old readers before publishing resident storage, because its worker
threads can execute publication concurrently with recomputed autograd work.
PyTorch documents the saved-tensor checks in its
[autograd notes](https://docs.pytorch.org/docs/stable/notes/autograd.html#in-place-correctness-checks).

## Memory admission

Three quantities are reported separately:

- Host and device transfer-slot capacities include the dedicated cache slot and
  continue to use the shared runtime/preview sizing helper.
- `retained_weight_bytes` counts unique streamed keys cached for retain blocks.
- `saved_activation_bytes` is the sum of per-invocation `activation_bytes`,
  multiplied by the stage's maximum live microbatch count.

`activation_bytes` covers inputs, outputs and saved intermediates under the
selected policy, excluding weight storage. Shared activation storage may be
counted conservatively. `None` means unknown. Both recompute and retain keep
forward state, so both require declarations when a limit is configured.

`EngineConfig.max_retained_bytes` admits the following declared bound:

```text
retained_weight_bytes
+ max_live_microbatches × sum(invocation.activation_bytes)
```

For replicated compute, count unique cached streamed weights. For
[sharded compute](training_sharding.md#single-stage-fsdp), count each
retained invocation's padded views, including repeated uses of a tied key.
The independent `max_sharded_weight_bytes` limit covers those same retained
views plus the largest transient weight slot. Count shared bytes only once
when combining these estimates.

An unknown bound or a bound above the limit rejects compilation before actions
run. A cache alone larger than the limit is rejected before cache-slot allocation.
`TrainingEngine.retained_memory(microbatches, phase="default")` and plan previews expose this same
calculation. The local sequential schedule permits one active forward record set;
PP uses the 1F1B live window. New forward records are gated on actual CPU retirement
of the previous window, rather than only submission of backward work.

These declarations are admission inputs, not measurements or a hard allocator
cap. They must cover the actual module and input shape. Persistent resident
weights, gradients, optimizer/collective workspace, input/target prefetch,
statistics and allocator overhead still need separate capacity. The device
transfer-slot total already includes `retained_weight_bytes`; do not add the
cache a second time when calculating total memory.

Placement profiles also accept `InvocationProfile.activation_policy`. They count
the unique cache separately from transient streaming windows and saved activations.
`h2d_bytes_per_microbatch` reports recurring uncached transfers; cache bytes load
once per step, with their estimated time amortized across microbatches. Supplied
forward/backward durations must describe the selected policy, including replay
cost when applicable. This cost model is not a measured overlap claim.

## Validation

Source checks and review are the only validation performed for this change.
Added definitions cover graph liveness at prefetch depth one, PP live windows,
shared caches, arena publication fences, budget admission, RNG/lease behavior,
input mutation, stochastic backward and serial numerical comparisons. No
project code, test or example was executed.
