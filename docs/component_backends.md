# Component backends and kernel capabilities

Each component implementation registers its factory and immutable capabilities
with `@register_component`. The implementation stays in the corresponding file
under `modeling/gpt/components/`. Registration, selection resolution and catalogue
queries import neither PyTorch nor optional kernel libraries. Only constructing
a selected factory loads its dependencies. There is no automatic installation,
performance-based selection or silent fallback to another implementation.

`tierweave.modeling.gpt.components` is the common public entry point: its
`__init__.py` exports component factories, registration, `use_components` and
capability queries.
`registry.py` owns name resolution; each component file owns its implementations.
`GPTComponents` selects names or bound factories, and `GPTBuilder.component`
constructs them. `@use_components(...)` applies local overrides to a Block or
Model factory through that same configuration and resolution path; see
[construction scopes and precedence](gpt.md#compose-blocks-and-models).
No additional component dispatcher or base class is required.
Functional directories group the components; each mathematical family keeps its
reference and optional backend implementations in one file:

| Functional directory | Mathematical family and source | Implementations |
| --- | --- | --- |
| `attention/` | [softmax attention](../tierweave/modeling/gpt/components/attention/softmax.py) | SDPA, eager, FlashAttention-2/4, native CP and TE CP |
| `ffn/` | [dense feed-forward](../tierweave/modeling/gpt/components/ffn/dense.py) | GELU, SwiGLU and Liger SwiGLU |
| `ffn/` | [mixture of experts](../tierweave/modeling/gpt/components/ffn/moe.py) | Native EP and ScatterMoE |
| `norm/` | [RMS normalization](../tierweave/modeling/gpt/components/norm/rms.py) | Reference, PyTorch and Liger RMSNorm |
| `embedding/` | [learned embeddings](../tierweave/modeling/gpt/components/embedding/learned.py) | Token and absolute-position embeddings |
| `head/` | [linear projection](../tierweave/modeling/gpt/components/head/linear.py) | Untied vocabulary projection |

`GPTComponents.mlp` and catalogue `kind="mlp"` remain the selection interface for
both dense FFN and MoE. Backend loading and validation helpers stay in
`components/utils.py`; training completion adapters remain in `training/adapters`.
Future mathematical families can add files within the appropriate functional
directory. Head counts, activation choices and backend names do not create
further directory levels. This organization adds no new high-performance backend.

For source navigation, start with the file map at the top of
[`components/__init__.py`](../tierweave/modeling/gpt/components/__init__.py).
Each functional package maps its family files, and each implementation file opens
with a compact implementation index: registered name, factory symbol, backend,
modes and integration-critical limits such as communication or input layout.
Search for the named factory instead of reading the whole file;
indices use symbols rather than line numbers. `registry.py` and `utils.py` list
their helper entry points in the same place. Update the package maps and file
index alongside each implementation. Only implemented entries belong in these
indices; planned backends are not capability declarations. Exact dependency versions, dtype lists
and full constraints remain in `register_component` records, available through
the existing catalogue queries below.

Alternative backends for the same operation are mathematically equivalent when
their configuration, parameters and input/output layout mappings agree. Different
floating-point arithmetic, reduction orders and casting recipes can still produce
different results; mathematical equivalence does not promise bitwise equality.
GELU and SwiGLU remain distinct configured operations within the dense FFN family.
Automatic precision alignment across backends is future work and is not implemented.

The defaults are learned embeddings, SDPA, GELU MLP, RMSNorm and a linear head.
LayerNorm and `liger_layer_norm` are no longer provided. The optional backends
below use existing community kernels.

## Declared properties

`ComponentInfo` exposes the following fields:

| Property | Meaning |
| --- | --- |
| `kind` | `embedding`, `attention`, `mlp`, `norm` or `head`. MoE occupies the MLP slot. |
| `name` | Registered implementation name, usable in `GPTComponents`. |
| `modes` | One or more of `training`, `prefill`, `decode`. |
| `backend` | Implementation provider, such as `torch`, `flash_attn`, `liger` or `scattermoe`. |
| `dependencies` | Distribution requirements, such as `flash-attn>=2.5.5,<3`; these are not import-module names. |
| `devices` | Declared device types. Empty means unspecified, not universally supported. |
| `dtypes` | Declared kernel/input dtypes; constraints clarify projection or parameter requirements. Empty means unspecified. |
| `constraints` | Shape, layout, precision, autograd and required construction-argument restrictions. |
| `parameter_schema` | A parameter recipe identifier. Matching dimensions, flags and subfactories are still required for compatible weights. |

Modes describe the component's calculation, not availability of an engine:

- `training`: supports forward and backward under the implementation's stated
  restrictions. This does not promise higher-order derivatives or repeated
  backward over a graph whose private temporaries are reused.
- `prefill`: can perform the corresponding full-prompt computation. This does
  not imply cache allocation/population, chunked prefill or request scheduling.
- `decode`: can perform the corresponding token-step computation with the
  required input/state contract. Token-local Norm, MLP and Head components may
  support this without implementing any cache themselves.

The current full-sequence Attention factories have no cache/history argument,
so they declare only training and prefill. Calling them with one token does not
make them an incremental decoder. Learned embeddings also omit decode because
their positions always start at zero. No inference engine or KV cache execution
is introduced. Mode tags do not change `nn.Module.training`, enable/disable
autograd or select a different forward function.

Capabilities are declarations, not evidence that a package is installed or a
GPU kernel has been validated on this machine. Querying them does not probe the
environment. See [validation](validation.md) for separate execution evidence.

## List or inspect implementations

```python
from dataclasses import asdict
from tierweave.modeling.gpt import get_component_info, list_components

for info in list_components("attention", mode="training"):
    print(info.name, info.backend, info.modes)

properties = asdict(get_component_info("norm", "liger_rms_norm"))
```

The command-line catalogue also works without PyTorch or any optional backend:

```sh
python -m examples.list_components
python -m examples.list_components --mode decode --json
python -m examples.list_components --kind mlp --mode training
```

The catalogue contains:

| Slot | Names | Modes |
| --- | --- | --- |
| Embedding | `learned` | training, prefill |
| Attention | `sdpa`, `eager`, `flash_attn`, `flash_attn4`, `context_parallel` | training, prefill |
| TE CP Attention | `te_context_parallel` | training |
| Dense FFN (`mlp` slot) | `gelu`, `swiglu`, `liger_swiglu` | training, prefill, decode |
| MoE (`mlp` slot) | `expert_parallel`, `scattermoe` | training, prefill, decode |
| Norm | `rms_norm`, `torch_rms_norm`, `liger_rms_norm` | training, prefill, decode |
| Head | `linear` | training, prefill, decode |

`context_parallel` needs explicit `group` (`GroupSpec`) and `process_group`
(native handle); `expert_parallel` additionally needs `num_experts`.
Bind them with `partial` as in [module parallelism](module_parallelism.md).
`te_context_parallel` uses the same pair and requires the TE training adapter.
Catalogue membership does not imply every factory can be invoked with config
alone or with arbitrary combinations of arguments.

## Initial optional integrations

| Registered name | Actual implementation | Preserved parameter recipe and limits |
| --- | --- | --- |
| `attention/flash_attn` | FlashAttention-2 public packed-QKV autograd API | Same `qkv` and `projection` names and initialization as SDPA. NVIDIA Ampere/Ada/Hopper, FP16/BF16 projections, head dimension at most 256; dimensions above 192 require dropout zero. This wrapper has no CP or cache. |
| `attention/flash_attn4` | FlashAttention-4 public CuTe autograd API | Same QKV/projection recipe. Hopper/Blackwell SM9x/SM10x, FP16/BF16, head dimension 8..128 divisible by 8, dropout zero, input on current CUDA device. No CP or cache in this local wrapper. |
| `attention/te_context_parallel` | Transformer Engine 2.21 public `DotProductAttention` | Complete QKV/projection parameters. Explicit NCCL group, DualChunkSwap shards, FP16/BF16, dropout zero; `p2p`, `all_gather` or `a2a`. Dedicated completion adapter; no FP8 or inference. |
| `norm/torch_rms_norm` | Installed PyTorch `nn.RMSNorm` | Same scale parameter as reference RMSNorm. Native reduction/casting can differ; whether PyTorch uses a fused kernel is version/device dependent. |
| `norm/liger_rms_norm` | Liger RMSNorm with Llama casting, unit scale initialization and zero offset | Same scale parameter. Requires matching input/weight dtype. `in_place=False` prevents overwriting the incoming gradient. |
| `mlp/liger_swiglu` | Liger SiLU-and-multiply autograd Function between ordinary Linear layers | Same `gate`, `up`, `down` parameters and initialization. Fuses activation/multiply; it does not fuse all three GEMMs. Backward may reuse private gate/up intermediates. |
| `mlp/scattermoe` | ScatterMoE 0.3 route layout and grouped expert linear functions | Same selected-top-k softmax, GELU experts and global expert IDs as the single-rank EP reference. No auxiliary loss, token dropping or EP communication. Matching explicit input/parameter dtypes; no CUDA autocast. |

The `flash_attn` and `flash_attn4` registrations select local FA2 and FA4 wrappers;
neither automatically enables CP. The standard upstream
[FA2](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_interface.py)
and [FA4](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/interface.py)
entry points do not take a process group or orchestrate cross-rank communication.
Existing integrations can supply that orchestration: Transformer Engine's
[FlashAttention backend](https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/pytorch/attention/dot_product_attention/backends.py)
routes supported configurations through CP with an explicit group and
communication policy. `te_context_parallel` uses this public TE dispatcher:
TE chooses an installed compatible FlashAttention or cuDNN implementation.
It does not promise FA4 specifically, mutate backend environment switches, or
fall back to the repository's reference CP. See [TE CP setup](module_parallelism.md#transformer-engine-cp).

FA4's reviewed [public training API](https://github.com/Dao-AILab/flash-attention/blob/fa4-v4.0.0.beta28/flash_attn/cute/interface.py)
has no dropout argument and returns `(output, logsumexp)`. The wrapper validates
that return contract and forwards PyTorch's deterministic setting. The supported
subset is intentionally narrower than all upstream hardware/head-size variants.
TE is restricted to the reviewed 2.21 release family for its communication and
completion contracts. Quantized initialization, FP8 execution and calibration
contexts are rejected instead of adding hidden precision state.

TE's core has no trainable parameters or registered buffers in this mode, but
retains upstream dispatch metadata and an empty `core_attention._extra_state`
checkpoint entry. QKV/projection parameter compatibility does not imply identical
full `state_dict` keys. ParameterStore still owns only the complete parameters;
the wrapper neither caches weights nor introduces KV state.

All external backends reject unsupported local/distributed tensor inputs instead
of invoking implicit DTensor communication. They use the ordinary functional
parameter-injection path with complete parameters and no persistent weight caches;
TE CP additionally uses its explicit communication/completion adapter. Optional
libraries with asynchronous communication, mutable precision state or different
buffer semantics require dedicated adapters.

Liger wrappers require nonempty strided tensors and validate the configured
normalization width before launching a kernel. They currently declare first-order
autograd with one backward per forward, matching retain/recompute execution.

ScatterMoE keeps every expert matrix as a separate complete two-dimensional
optimizer unit. Each forward differentiably packs these matrices for the
grouped kernels; recompute packs the currently injected weights again. This
preserves Muon's complete-matrix boundary and prevents stale packed weights
after updates/offload. Packing adds memory traffic and allocation, so the wrapper
does not promise an end-to-end speedup. Its default expert count is four with
top-k two; use `partial(build_scattermoe, num_experts=..., top_k=...)` to change it.
At top-k one the selected softmax equals one, retaining the reference's zero
router-gradient behavior.

The implementation interfaces are based on the upstream
[FlashAttention packed-QKV API](https://github.com/Dao-AILab/flash-attention),
[Liger RMSNorm](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/transformers/rms_norm.py),
[Liger SwiGLU](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/swiglu.py)
and [ScatterMoE functional expert API](https://github.com/shawntan/scattermoe/blob/2d15f319232892ce9389c437fc7c045dd9bc68d4/scattermoe/parallel_experts.py).
Selected dependencies must provide those APIs; an import/ABI failure preserves
its original cause and never silently selects a baseline.

## Select and train

Optional extras are separate from the base installation:

```sh
pip install -e '.[flash-attn,liger]'
# Or, separately:
pip install -e '.[scattermoe]'
```

Additional optional installations (use a CUDA/PyTorch combination supported by
the upstream packages):

```sh
pip install -e '.[flash-attn4]'
pip install -e '.[transformer-engine]'
```

The FA4 distribution is `flash-attn-4`, distinct from FA2's `flash-attn`;
upstream also provides a `[cu13]` extra for CUDA 13 installations.

Install/build them in an appropriate CUDA environment following upstream
requirements. These factories do not select a device, move weights or create
process groups; optional library imports may perform their own initialization.
ParameterStore still owns compute-weight dtype,
residency, master weights and optimizer state.

```python
from tierweave.modeling.gpt import GPTComponents, build_gpt

model = build_gpt(config, GPTComponents(
    attention="flash_attn", norm="liger_rms_norm", mlp="liger_swiglu",
))
```

This selection uses the RMSNorm/SwiGLU architecture. To compare implementations,
use the same architecture with `attention="sdpa"`, `norm="rms_norm"`,
`mlp="swiglu"`, and load the same matching weights. Changing GELU to SwiGLU
changes the model; selecting a different kernel for the same operation does not
establish bitwise identity across precision/reduction recipes.

The existing training example accepts explicit implementation and weight-dtype
choices, with RMSNorm as its default normalization:

```sh
python -m examples.train_gpt --device cuda --dtype bfloat16 \
  --attention flash_attn --norm liger_rms_norm --mlp liger_swiglu \
  --residency streamed --activation-policy recompute
python -m examples.train_gpt --device cuda --dtype bfloat16 --mlp scattermoe
python -m examples.train_gpt --device cpu --norm torch_rms_norm
python -m examples.train_gpt --device cuda --dtype bfloat16 --attention flash_attn4
```

## Register another implementation

```python
from tierweave.modeling.gpt import register_component

@register_component(
    "norm", "my_norm", modes=("training", "prefill", "decode"),
    backend="my_kernels", dependencies=("my-kernels",),
    devices=("cuda",), dtypes=("bfloat16",),
    parameter_schema="rms_norm.weight.v1",
    constraints=("Local tensors; first-order backward only.",),
)
def my_norm(config):
    from my_kernels import make_norm
    return make_norm(config.hidden_size, eps=config.norm_eps)
```

The decorator preserves the callable and never constructs a module. The old
two-argument form still works and conservatively declares training only.
`get_component_info(kind, partial(registered_factory, ...))` exposes the original
declaration; explicit bound arguments still have to satisfy its constraints.
Aliases with identical declarations remain usable as callables. Conflicting
capabilities on aliases require selection by name. Unregistered callables remain
usable and have unknown metadata rather than inferred capabilities.

`GPTBuilder.component()` attaches the selected declaration to the module.
`gpt_invocations` checks it, including nested/per-layer components and custom
invocation factories, and rejects declarations that omit training. Direct calls
to factories preserve their original behavior and do not automatically attach
this construction metadata; hand-built or unregistered modules retain their
author's adapter obligations. Neither `.eval()` nor a prefill tag can substitute
for an explicit inference interface.

Larger fusions such as residual+norm and norm+MLP belong in the existing Block
factory. Linear+cross-entropy needs an explicit head/loss training boundary.
DeepEP, Ring/USP and fused distributed MoE still need their own completion and
group adapters; these are not implied by registering a library name. TE CP now
has a dedicated adapter for the documented subset. No inference is implemented.
