# Expert and context parallel modules

EP belongs to the MoE component; CP belongs to the Attention component. Both are
available through `tierweave.modeling.gpt.components`, using the same factory
interface as the dense components. There is no separate `modeling.parallel`
strategy layer. The repository supplies reference implementations composed from
PyTorch Linear, activation, SDPA and autograd collectives; applications may supply
their own factories or wrappers for existing libraries. There are no custom CUDA
kernels or mandatory third-party kernel dependencies. TP/SP and tensor-sharded
optimization are deferred.

The [component backend catalogue](component_backends.md) lists registered
training/prefill/decode capabilities and optional local kernels. Its ScatterMoE
wrapper optimizes local expert computation; it does not add DeepEP or another EP
communication implementation. The CP and EP reference algorithms here remain
unchanged.

## Inputs and parameter ownership

| Module | Local input/output | Parameter replicas |
| --- | --- | --- |
| EP MoE | Independent local tokens, `[N,H]` or `[B,S,H]`; output has the same shape. Token counts may differ or be zero. | Router copies share one replica group. Each expert is a complete parameter set present only on its owner lane and any actual expert-DP replicas. |
| CP Attention | Already-sharded `[B,S_local,H]`; equal-length, contiguous sequence intervals in group-rank order. Output contains the same local query positions. | Complete QKV and output-projection parameters are replicated over the sequence partitions and any actual DP replicas. |

**The caller supplies the sequence shards. Attention does not scatter its input.**
The input pipeline or an explicit layout transition performs slicing. CP
Attention exchanges K/V and derives the global query offset as
`group.rank * S_local` under this declared layout. It constructs the global
causal mask; a local `is_causal=True` triangle would be incorrect on later ranks.
Inputs must have equal batch/sequence lengths across CP ranks and correspond to
the same batch in the same order. Unequal or packed sequence layouts, padding
masks and arbitrary position offsets are not part of this initial interface.

The reference GPT's learned embedding starts positions at zero. When composing
a full GPT over CP shards, supply a position-aware embedding/model input path;
changing only the Attention factory does not fix global positional embeddings.
The runnable example below therefore starts from explicitly sharded hidden
states and demonstrates the parallel module/training boundary directly.

## Bind existing groups and construct modules

Applications initialize distributed execution and create their registered groups
before constructing modules:

```python
from functools import partial
from tierweave.modeling import ParallelGroup
from tierweave.modeling.gpt import GPTComponents
from tierweave.modeling.gpt.components import (
    build_context_parallel_attention, build_expert_parallel_moe,
)

group = ParallelGroup(*process_groups.resolve("module/group0"))
attention = build_context_parallel_attention(config, group)
moe = build_expert_parallel_moe(config, group, num_experts=8, top_k=2)

# The same constructors fit component slots without global registration.
components = GPTComponents(
    attention=partial(build_context_parallel_attention, group=group),
    mlp=partial(build_expert_parallel_moe, group=group, num_experts=8, top_k=2),
)
# Pass components to build_gpt with the model's explicit input/composition policy.
```

`ParallelGroup`, defined in `modeling.communication`, binds a declared `GroupSpec`
to an existing native handle and checks its exact members and rank order. It
creates no groups and selects no devices. Modeling imports neither runtime nor
training. Bound factories capture construction settings and group handles;
request state still belongs to explicit calls. Model composition owns the data
flow, including sequence layout and position handling.

`modeling/communication.py` and `training/adapters/parallel.py` have separate
roles. The former provides the group binding and validates native membership.
The latter discovers component declarations and binds them to training's
forward/recompute/backward protocols, atomic-invocation constraints and completion
rules. It reuses `ParallelGroup` validation rather than managing a second set of
groups. Keeping this translation in training lets modeling remain usable by
other engines without importing training contracts.

All component implementations live in `gpt/components/`, including
`attention.py` and `moe.py`. The package's `__init__.py` provides their common
construction entry point and optional name registration. Built-in
string selections and application-supplied callables can be mixed globally or
per layer. A high-performance library wrapper uses the same slots; it does not
need to register a new framework parallel strategy.

## Module communication declarations

Bundled communicating components expose two construction-time attributes:

| Attribute | Meaning |
| --- | --- |
| `parallel_group` | The explicit `ParallelGroup` binding used by the component's collectives. |
| `parallel_signature` | A stable, rank-independent description of the complete communication recipe, including compatible shapes/layouts and implementation choices. |

These declarations let the training adapter report nested component communication
to the existing framework contracts. They do not create or modify group
membership. Callable identity or `repr(partial(...))` is not a protocol signature;
native handles and process-local addresses are not shared protocol metadata.
The path remains: caller-owned `GroupSpec`/native handle → component declaration
→ `Invocation.communication`/`BlockCommunication` → `FusedOpContract` → framework
ordering and completion checks. Parameter replica declarations remain separate.

CP uses local Q and exchanged global K/V with native
[scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).
The NCCL path uses differentiable `all_gather`. The Gloo path expresses that
exchange with native differentiable `all_to_all_single` to support arbitrary
subgroups on the tested PyTorch 2.5 implementation; its `all_gather` backward
fallback uses global source ranks in scatter. See the
[PyTorch 2.5.1 autograd collective implementation](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/nn/functional.py).
The backward exchange sums each K/V shard's contributions from all query ranks.
CP currently requires `dropout=0`; distributed dropout/RNG semantics are not
inferred from independent per-rank generators.

EP partitions experts evenly by global expert ID, so `num_experts` must be
divisible by the group size. Native differentiable variable-split all-to-all
dispatches tokens to their selected owners and returns expert outputs. Selected
top-k logits are softmax-normalized and their outputs combined without capacity
drops. Uneven and empty routes still participate in backward communication.
At `top_k=1`, this gate equals one and produces zero router gradient. There is
no implicit auxiliary loss or load-balancing state.

Experts default to the existing GELU MLP. `expert_factory(config)` can provide
another buffer-free module, including a suitable library wrapper; a custom
factory requires an explicit common `expert_signature` describing its recipe.
The bundled training adapter requires its operations to follow the same
synchronous/current-stream completion semantics. External libraries with their
own asynchronous streams require a dedicated completion adapter.

Replica initialization remains explicit: copies of a router or Attention must
start from the same weights. Expert keys contain global IDs, such as
`moe.experts.3.up.weight`; separate expert IDs represent separate parameters.
The example initializes by full parameter name to synchronize replicas while
giving distinct experts independent values.

## Existing training interfaces

```python
from tierweave.training.adapters import (
    gpt_invocations, make_parallel_invocation_factory, parallel_fused_implementations,
)

calls = gpt_invocations(
    model, activation_policy="recompute",
    invocation_factory=make_parallel_invocation_factory(),
)
# Pass parallel_fused_implementations() to TorchBackend.
```

The factory reads the group from nested module declarations independently for
each execution unit and supplies a
context-aware functional adapter with complete forward and backward
`BlockCommunication` contracts. Backward includes replay when recompute is
selected. Pure units keep the existing FunctionalBlock path. The initial adapter
supports one native participant group per invocation; CP and EP may be composed
under that same group. Separate execution units may use different groups.
Passing `make_parallel_invocation_factory(group)` optionally constrains every
communicating unit to that explicit binding. Different groups within one atomic
unit are rejected; split the execution boundary or supply a separate explicit
self-contained protocol covering all participants.

The default pure `gpt_invocations(model)` path rejects components with communication
declarations and directs the caller to a suitable adapter. It cannot silently
wrap their collectives in a communication-free execution unit. This native
adapter covers only the documented synchronous/current-stream operations;
external asynchronous libraries still need their own adapter and completion
implementation. Module authors remain responsible for declaring all collectives.

The caller also supplies the existing global parameter layout, rank block plans,
`SchedulingPolicy`, backend protocol registrations and Gloo control group for
TrainingEngine preflight. Module groups are distinct from parameter replica
groups. The [parallel contracts](parallel_contracts.md) and
[fused completion contracts](fused_operations.md) still apply. No collective is
made safe merely by attaching a group label to an ordinary FunctionalBlock.

Loss covers local tokens and is normalized once by the global token/element
count. CP and router gradients are local parameter contributions; framework
replica-group SUM produces their global gradients. An expert already receives
all tokens routed to its owner, so its gradient must not also be summed over
other experts' owners. Only copies of that same expert belong to its replica
group. An unused expert contributes zero; the framework retains its existing
optimizer step/weight-decay behavior rather than treating `None` as a skipped
parameter update. Complete matrices preserve the existing optimizer contract.

## Run and limits

In an environment with PyTorch and NumPy (used by PyTorch's object collectives):

```sh
torchrun --standalone --nproc-per-node=2 -m examples.train_parallel_modules \
  --device cpu --strategy both --activation-policy recompute --residency streamed
python -m unittest tests.test_parallel_attention tests.test_parallel_experts \
  tests.test_parallel_adapter tests.test_parallel_training -v
```

This is a correctness-oriented integration: CP materializes full K/V; EP uses
per-expert PyTorch calls rather than a grouped-GEMM kernel. Metadata/count
exchanges include host synchronization. Neither implementation promises ring
attention memory savings, communication overlap or production throughput.
The synchronous/current-stream protocols use completion ordering; they do not
register launch-overlap support. CPU Gloo numerical validation is distinct from
CUDA/NCCL validation. No inference or KV cache implementation is introduced.
