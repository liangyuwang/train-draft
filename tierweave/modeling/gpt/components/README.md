# GPT components

Choose a slot in [`GPTComponents`](../config.py), then a registered implementation.
[GPT construction](../README.md) owns composition. For a new implementation,
start with the [family file format](#family-file-format), then
[register the factory](#register-a-factory). For a new comparison,
[declare it once in the family](#declare-a-built-in-comparison).

## Tensor and parameter formats

These are the logical shapes of an unsharded GPT call. `B` is batch size,
`T` the tokens in this call, `H` hidden width and `V` vocabulary size.
Parameter keys in each linked guide are relative to the component's
`state_dict()`. A linear weight is stored as `[out_features, in_features]`.
The guides also cover optional biases, cache state, sharding and encoded storage.

| Slot | Family and implementation file | Input → output | Parameter and call details |
| --- | --- | --- | --- |
| `embedding` | [Learned embeddings](embedding/learned.py) | IDs `[B, T]` → `[B, T, H]` | [Token and position tables](embedding/README.md#tensor-and-parameter-formats) |
| `attention` | [Causal softmax](attention/softmax.py) | `[B, T, H]` → `[B, T, H]` | [QKV, projection and KV history](attention/README.md#tensor-and-parameter-formats) |
| `attention` | [Gated DeltaNet](attention/gated_delta.py) | `[B, T, H]` → `[B, T, H]` | [Gates, recurrence and normalization](attention/README.md#tensor-and-parameter-formats) |
| `mlp` | [Dense FFN](ffn/dense.py) | `[B, T, H]` → `[B, T, H]` | [GELU and SwiGLU projections](ffn/README.md#tensor-and-parameter-formats) |
| `mlp` | [MoE](ffn/moe.py) | `[B, T, H]` → `[B, T, H]` | [Router, expert IDs and packs](ffn/README.md#tensor-and-parameter-formats) |
| `norm` | [RMSNorm](norm/rms.py) | `[B, T, H]` → `[B, T, H]` | [Scale and epsilon](norm/README.md#tensor-and-parameter-formats) |
| `head` | [Vocabulary projection](head/linear.py) | `[B, T, H]` → logits `[B, T, V]` | [Floating and prequantized weights](head/README.md#tensor-and-parameter-formats) |

## Family file format

Keep implementations of one mathematical family together. The directory
identifies the function, the file identifies the family and the decorator
identifies the implementation. Both files in `ffn/` use the `mlp` slot.

1. Open with the equation, the conditions required for equivalent results
   and an implementation index. Map each registered name to its factory,
   backend, modes and important restrictions such as required group handles.
2. Define operation IDs and shared helpers. Give different equations distinct
   IDs even when they share a file, as GELU and SwiGLU do. For a built-in
   comparison, keep its independent equation, input factory, declaration
   and logical work counts here. Composed workloads reuse these counts.
   Declare rank-local parameter slices, routing fixtures and encoded weight
   mappings with the family. Shared preparation applies the mapping and
   manages groups and resources. Native encoding belongs to the backend.
3. Register each factory alongside its implementation. Document the forward
   arguments, outputs, state ownership and parameter keys in the directory guide.
4. Update the file index, family exports and [package map](__init__.py).
   Load optional libraries only when preparing the selected implementation.

| Shared file | Responsibility |
| --- | --- |
| [registry.py](registry.py) | `register_component`, `get_component_info`, `list_components`, selection and explicit contract binding |
| [contracts.py](contracts.py) | Valid mode/input/compute/output precision combinations and logical communication-group requirements |
| [precision_recipes.py](precision_recipes.py) | Shared precision declarations explicitly selected by factory registrations |
| [declarations.py](declarations.py) | Lazy comparison inputs and shared conversion of logical multiply-add counts to rates |
| [low_precision.py](low_precision.py) | Local low-precision comparison setup, projection binding and resource lifetime |
| [parallel_inputs.py](parallel_inputs.py) | Complete distributed module comparisons with shared communication bindings and rank-local projections |
| [parallel_linear.py](parallel_linear.py) | Native replicated-token TP reduction adjoints and official PyTorch TP projection hooks over local parameter storage |
| [utils.py](utils.py) | Shared tensor/group guards, floating/prequantized linear construction and scoped component-kernel bindings |
| [__init__.py](__init__.py) | Component factory and registration exports |

## Register a factory

Use `@register_component(kind, name, ...)` on a factory taking `GPTConfig`
and returning a fresh `nn.Module`. Bind extra keyword arguments such as
process groups with `functools.partial` before construction. The factory
symbol can differ from the registered name. For example, selecting
`GPTComponents(attention="sdpa")` calls `sdpa_attention`.

Here is the declaration pattern from [rms.py](norm/rms.py), with the
precision records and factory body abbreviated.

```text
_RMS_BENCHMARK = ComponentBenchmark(
    name="rms_norm_training", workload="norm.rms", reference="rms_norm",
    modes=("training", "prefill", "decode"), inputs=_rms_inputs,
    defaults={"batch_size": 2, "sequence_length": 8, "hidden_size": 64,
              "mode": "training", "dtype": "float32"},
)

@register_component(
    "norm", "rms_norm", backend="torch", dependencies=("torch",),
    operation=RMS_NORM_OPERATION, benchmark=_RMS_BENCHMARK,
    modes=("training", "prefill", "decode"), contracts=...,
    devices=("cpu", "cuda"), parameter_schema="rms_norm.weight.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="norm.rms.direct.v1",
)
def rms_norm(config: GPTConfig) -> Any:
    ...
```

The candidate `torch_rms_norm` uses the same `operation` and omits
`benchmark`. Each backend declares its own precision contracts,
dependencies and constraints.

| Decorator fields | Meaning and checks |
| --- | --- |
| `kind`, `name` | Unique selection within a slot. The same name can occur in different slots. |
| `operation`, `benchmark` | Optional comparison group and its declaration. Group by `(kind, operation)`. Leave `operation` unset when a common comparison would misrepresent the call. |
| `backend`, `dependencies`, `devices`, `constraints` | Provider, distribution requirements, supported device types and restrictions on construction or use. Empty devices mean unspecified support. |
| `modes`, `contracts`, `dtypes` | Modes are drawn from `training`, `prefill` and `decode`. Each contract describes a complete valid combination. `dtypes` is a display summary. |
| `parameter_schema` | Identifies the logical parameter set. Match dimensions, bias flags and any custom subfactories before sharing weights. |
| `parameter_layout_kind`, `parameter_layout_recipe` | `direct` and `packed` require a recipe. `unknown` omits it. The constructed instance declares the actual [layout](../../../../docs/parameter_layouts.md). |

### Precision, communication and state

Each [`ComponentContract`](contracts.py) has a unique name within its
implementation. Together the contracts must cover exactly the registered
modes. Training requires a backward record. Specify activation and weight
ports, gradients, autocast policy and internal arithmetic guarantees.
Integer token IDs have no input gradient. Use [precision recipes](precision_recipes.py)
for matching floating ports or integer lookup inputs.

`contracts=None` means capabilities are unknown. Within a known contract,
`communication=()` means local computation. A communicating contract names
each logical group once, its adapter, phase protocols and payloads. Training
needs a backward protocol for every group. Bind actual groups separately
with `bind_component_contract`. A mode alone cannot establish cache support.
Check the concrete module's `cache_spec()` and [state interface](../../../core/model_state.py).

`native_graph_backends` describes candidates for [native graph preparation](../../../../docs/native_graphs.md).
Use `list_components` and `ComponentInfo.find_contracts` to filter declarations
without loading native libraries. The adapter checks the actual execution.

### Declare a built-in comparison

Declare `benchmark=ComponentBenchmark(...)` once on a factory in the family.
Additional backends sharing its kind and operation inherit that declaration
in either registration order. Conflicting declarations are rejected.
[Discovery](../../../benchmarking/README.md#compare-registered-modules)
needs a reference and at least one candidate for a standalone comparison.
A prepared comparison can still use a family's sole registered reference.
An operation ID by itself does not create a built-in comparison.

Choose a numerical reference that covers the operation's logical modes and
layouts. It has no performance target. It may participate in timing at the
same precision as other implementations. Choose the
[performance baseline](../../../../docs/benchmarking.md#numerical-references-and-performance-baselines)
independently.

- With `reference_kind="registered"` (the default), declare the comparison
  on the reference factory. The reference must support all declared modes.
- With `reference_kind="functional"`, supply a function in the input
  factory's result. The function has its own name in the report and works
  even with a single registered implementation. See
  [learned embeddings](embedding/README.md#compare-learned-embeddings),
  [vocabulary projections](head/README.md#compare-vocabulary-projections),
  [dense and routed FFNs](ffn/README.md#compare-dense-and-routed-ffns) and
  [Gated DeltaNet](attention/README.md#compare-gated-deltanet-implementations).

For either kind, `local_candidates` defaults to an empty tuple. Use it for
additional same-operation modules such as the routed MoE. Local names and
functional references must be distinct from the registered names in that
group. All comparisons include a separate CPU equation for verification.

| Field | Format | [RMSNorm](norm/README.md#compare-rmsnorm-implementations) | [Causal attention](attention/README.md#compare-attention-training-implementations) |
| --- | --- | --- | --- |
| `operation` on the decorator | Versioned mathematical operation | `rms_norm.v1` | `causal_softmax_attention.v1` |
| `name` | Unique default experiment name | `rms_norm_training` | `causal_attention_training` |
| `workload` | Unique ID used to bind a manifest | `norm.rms` | `attention.causal.training` |
| `reference` | Name of the numerical reference implementation | `rms_norm` | `eager` |
| `modes` | Modes available in the local timed workload | Training, prefill, decode | Training |
| `reference_modes` | Logical modes including every timed mode, defaults to `modes` | Training, prefill, decode | Training, prefill, decode |
| `defaults` | Fixed set of manifest parameter names and scalar defaults | `[2, 8, 64]`, FP32, `mode="training"` | `[2, 8, 64]`, FP32, `num_heads=4` |
| `inputs` | Trusted Python input factory | [`_rms_inputs`](norm/rms.py) | [`_causal_inputs`](attention/softmax.py) |

Manifest identifiers use lowercase letters, digits and underscores, with
each dot-separated segment starting with a letter. This applies to the
experiment, workload, implementation names and parameter keys. Use
`batch_size`, `sequence_length`, `hidden_size` and `dtype` in `defaults`.
Include `mode` to vary it. Otherwise the first declared mode applies. Decode
requires one query token. A manifest must supply the declared keys
and preserve their types (`str`, `int`, `bool`). Two optional runner settings
are `reference_dtype` and `performance_baseline`. Keep them and `shape`,
`device`, `seed`, `rtol`, `atol`, `logical_operands` and `reference` out of `defaults`. The manifest's
`baseline` must match `reference`. Use `"candidates": "registered"` for
all declared alternatives. The JSON declaration contains no callable.
Store manifests and JSON reports across versions and rediscover the input
factory from the installed registry. Python comparison objects reference
live functions and can be exchanged between workers running the same code.

### Input factory return format

The runner calls `inputs((B, T, H), **operation_options)`. It consumes
`dtype` and `mode` itself. For instance, attention receives `num_heads`.
Return a mapping with the following entries. Case construction must work
without tensor allocation, device probes or optional kernels.

| Keys | Value |
| --- | --- |
| `config` | A validated `GPTConfig` shared by the implementations. |
| `state_shapes` | Mapping from exact module-relative state keys to integer shape tuples, or a zero-argument factory returning that mapping. A vector uses `(H,)`. |
| `formula` | Independent differentiable `formula(inputs, weights)` using the same keys. It computes the expected output without calling a measured implementation. |
| `parameter_schema` | Required schema for admission. Optionally restrict `parameter_layout_recipe` and `parameter_layout_kind`. |
| `conditions`, `timing_scope` | Fixed settings recorded in the report and a description of the measured operation. The runner appends the execution phase and optional `timing_suffix`. |
| `functional` | Only for functional references. The call is `functional(torch, inputs, weights)` on the target device. |
| Optional `prepare_kwargs` | Return additional forward arguments from `prepare_kwargs(torch, target)` outside timing. The module, functional reference and independent equation receive the same logical keyword arguments. |
| Optional `local_modules` | Map each declared local candidate to a factory taking `(config, build_component)`. Call `build_component(kind, name)` for a fresh submodule with its matching local contract bound. |
| Optional `build_module` | Construct a registered implementation with additional arguments. Return the measured module and the component whose contract and layout must match. |
| Optional `check_candidate` | Called as `check_candidate(name, torch)` for registered modules on the selected device. Return `None` to proceed or a pair of `"not_applicable"` or `"unavailable"` and a reason. |
| Optional `weight_scale` | Scalar or per-key scale for generated weights. |
| Optional `input_shape`, `output_shape` | Explicit operand and result shapes. Both default to `(B, T, H)` for floating activations. |
| Optional `index_dtype`, `index_limit` | Generate integer indices in `[0, index_limit)` with `int32` or `int64`. Lookup inputs default to `(B, T)`. |
| Optional `metrics` | Return [metric declarations](../../../../docs/benchmark_metrics.md) for the logical operation given `mode` and `dtype`. Share the counts across implementations and layouts. |
| Optional `describe_operands` | Derive metadata from logical inputs and weights during benchmark preparation, before timing. |

With timed verification, the independent equation checks the reference.
Each candidate is compared against the reference on identical inputs,
weights and, in training, upstream gradients. The [local runner](../../../benchmarking/modules.py)
checks device, schema, requested layout and a matching local precision contract.
For a distributed comparison, supply complete logical tensors to
[`reference_outputs`](../../../benchmarking/README.md#use-complete-logical-operands)
and project the results to the local module's declared shards.
`ComponentBenchmark.module_inputs` checks GPT query lengths and supplies the token layout.
`ComponentBenchmark.logical_reference` interprets token IDs, chooses the
default mode and maps a complete decode prefix to its last causal output.
Keep those conventions with GPT so other module families can use their
own dimensions and reference modes.
Declare stateful or parallel module calls through `comparisons` on each
participating implementation. See the [distributed attention](attention/README.md#distributed-comparison)
and [distributed FFN](ffn/README.md#distributed-comparisons) examples.
Define token and parameter shards, adapter requirements and replica gradient
sums in the family. The shared runner reconstructs logical operands, checks
the candidate's actual shards and executes the declared reductions in order.
The caller supplies external resources. Cross-module schedules and training
recipes belong in example workloads.

### Prepared FP8 and NVFP4 inference

The owners share [low_precision.py](low_precision.py) across five local
comparisons. Each includes the complete component, its timed logical
baseline and four FlashInfer variants with floating or prequantized weights.
Keep input restrictions and logical weight ordering in the family. The backend
encodes the ordered weights and the shared runner manages resource lifetime.

| Workload | Timed baseline | Boundary |
|---|---|---|
| `attention.causal.low_precision` | `eager` | QKV projection, uncached causal SDPA and output projection during prefill |
| `ffn.dense.gelu.low_precision` | `functional` | GELU FFN |
| `ffn.dense.swiglu.low_precision` | `functional` | SwiGLU FFN |
| `ffn.moe.swiglu.low_precision` | `all_experts` | BF16 bias-free routing, local experts and combination |
| `head.linear.low_precision` | `functional` | Full vocabulary logits |

All use the same seeded FP16 or BF16 activations and logical weights. The
CPU reference promotes those values before quantization and checks the
owner's independent formula. Elementwise deviations include quantization
error. A mismatch remains visible under the standard 16-bit tolerances.
Native execution requires NVIDIA SM100 and FlashInfer 0.7.6.x. Prequantized
input widths and both MoE widths must be multiples of 128. The timed call
includes activation quantization. An untimed call completes weight preparation
even with zero warmup. FFN, MoE and head also accept single-token decode.

### Inspect a declaration

This read-only query works without PyTorch. It shows how the selected
backend inherits its reference and how its parameter keys depend on bias.

```python
from tierweave.modeling import gpt

info = gpt.get_component_info("attention", "sdpa")
spec = info.benchmark
print(info.operation, spec.workload, spec.reference)
print(spec.to_dict())
setup = spec.inputs((2, 8, 64), num_heads=4, bias=False)
print(setup["state_shapes"])
```

The query returns `causal_softmax_attention.v1`, `attention.causal.training`
and `eager`. The two weights have shapes `(192, 64)` and `(64, 64)`.
`bias` is a Python factory option here. Only keys in `defaults` can be
changed through a manifest.

See the [comparison guides](../../../../docs/benchmarking.md#workload-guides)
for all built-in operations and the separate block workload.

## Inference projection contracts

Attention QKV/output, dense FFN and vocabulary-head implementations also declare
FP8/NVFP4 projection requirements for inference. Their input, weight and output
contracts remain FP16/BF16; internal conversions and
arithmetic belong to the selected [modeling backend](../../backends/README.md).
The inference adapter owns prepared instances and supplies scoped
kernel bindings to the shared prepared-linear helper, without a modeling dependency
on inference. See the [backend guide](../../../../docs/component_backends.md#flashinfer-low-precision-projections)
for selections and scope; projection selection does not set attention-core or KV precision.

The separate `flashinfer_fp8_quantized` / `flashinfer_nvfp4_quantized` attention
and head registrations, and `flashinfer_{fp8,nvfp4}_quantized_{gelu,swiglu}` FFNs,
declare physical tensor parameters instead: `weight`, `weight_scale`, and NVFP4's
`weight_global_scale`. FP8 payload is E4M3 with a scalar FP32 dequantization scale;
NVFP4 payload is packed `uint8` with linear E4M3 group-16 scales and a scalar FP32
global dequantization scale. `parameter_storage_dtypes` declares each slot's dtype;
the adapter preserves and validates it when loading weights. The native backend's
`prepare_weight()` can produce those tensors outside model construction and forward.

These factories independently select `input_dtype` and `output_dtype`; output
defaults to BF16. Attention keeps floating inputs. FFN and head also accept their
encoded payload dtype, with explicit `input_scale` and, for NVFP4,
`input_global_scale` call arguments. The default GPT does not insert encoders:
custom composition supplies those inputs. No module owns a quantizer, native
backend, cache, or active request. Consult each registration for its distinct
physical parameter schema and precision ports.

`flashinfer_fp8_moe` and `flashinfer_nvfp4_moe` select a complete fused local
expert implementation with BF16 boundaries. Modeling keeps ordinary router and
expert parameters and selected-top-k softmax; the same scoped binding mechanism
supplies fused expert computation and combine. See the
[MoE capability subset](../../../../docs/component_backends.md#flashinfer-low-precision-moe)
for alignment and dependency requirements. This does not add inference EP.

Factories declare concrete parameter layouts, including ordinary direct
parameters. TE Attention and DeepGEMM grouped computation use native helpers in
[modeling backends](../../backends/README.md), while their component parameters,
mathematical composition and capability registrations stay in the family file.
Fused compute/communication protocols remain complete; shared native communication uses
[communication operations](../../../communication/README.md). Training lifecycle
and completion binding belong to [adapters](../../../training/adapters/README.md).

Read [component backends](../../../../docs/component_backends.md) for the detailed
catalogue, [precision contracts](../../../../docs/precision.md) for recipe binding,
and [parameter layouts](../../../../docs/parameter_layouts.md) for logical versus
physical storage. Keep the family index and registration current when adding
an implementation.

### Additional execution boundaries

A factory may join one or more `ComponentComparison` declarations through
`register_component(..., comparisons=(... ,))`. Each names a distinct workload
and a local `logical` reference. Share a declaration across implementations
with the same inputs, timing boundary and checks. An empty `backends` tuple
selects local execution. Other comparisons borrow a process group. The
trusted input factory receives the logical comparison and optional resources
from the caller. Neither is a manifest setting.

Use `benchmark_exemption=BenchmarkExemption(reason, covered_by)` for selectors
such as `auto`. The named paths still need selection and correctness tests.
`ComponentInfo.benchmark_status` distinguishes declared, covered, exempt and
missing declarations. It describes registration, not measured coverage.
