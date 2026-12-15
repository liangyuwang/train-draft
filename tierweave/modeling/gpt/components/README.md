# GPT components

Choose the functional directory first, then the mathematical family file and
its opening implementation index. Components are selected through the slots in
[`GPTComponents`](../config.py); [GPT construction](../README.md) owns composition.

`ComponentContract.native_graph_backends` declares optional native execution capability
for a complete recipe, including backward for training. `list_components` and
`ComponentInfo.find_contracts` accept `native_graph_backend` filters without importing
native libraries. A declaration is a candidate for adapter preparation, not
whole-model capture. See [native computation graphs](../../../../docs/native_graphs.md).

| Directory | Family files | Selection slot |
| --- | --- | --- |
| [attention/](attention/README.md) | Causal softmax attention and Gated DeltaNet | `attention` |
| [embedding/](embedding/README.md) | Learned token and absolute-position tables | `embedding` |
| [ffn/](ffn/README.md) | Dense FFN and routed MoE | `mlp` |
| [head/](head/README.md) | Vocabulary projection | `head` |
| [norm/](norm/README.md) | RMS normalization | `norm` |

| Shared file | Responsibility |
| --- | --- |
| [registry.py](registry.py) | `register_component`, `get_component_info`, `list_components`, selection and explicit contract binding |
| [contracts.py](contracts.py) | Valid mode/input/compute/output precision combinations and logical communication-group requirements |
| [precision_recipes.py](precision_recipes.py) | Shared precision declarations explicitly selected by factory registrations |
| [parallel_linear.py](parallel_linear.py) | Native replicated-token TP reduction adjoints and official PyTorch TP projection hooks over local parameter storage |
| [utils.py](utils.py) | Shared tensor/group guards, floating/prequantized linear construction and scoped component-kernel bindings |
| [__init__.py](__init__.py) | Component factory and registration exports |

Each family file groups one configurable mathematical definition. Compare
implementations with matching configuration, parameters and logical input/output
layouts. Activation, head arrangement and parallel layout can be options within
a family. Use the registered `operation` to discover comparable implementations.
Bind each candidate's contract and check matching mode, precision and parameter
layout before comparing outputs and gradients.
[RMSNorm](norm/README.md#compare-rmsnorm-implementations) ·
[Attention training](attention/README.md#compare-attention-training-implementations) ·
[Embedding, dense FFN and LM head](../../../../docs/benchmarking.md#compare-embedding-dense-ffn-and-lm-head) ·
[Local MoE and Gated DeltaNet](../../../../docs/benchmarking.md#compare-local-moe-and-gated-deltanet) ·
[Transformer block](../../../../docs/benchmarking.md#compare-a-transformer-block)

A factory's `register_component` record is the capability source. Query
`get_component_info` or `list_components` for modes, dependencies, devices,
precision contracts and communication requirements. These declarations do not
probe installed libraries or prove measured performance. Registration leaves
optional kernels unloaded; construction loads only the selected implementation.
The `flashinfer` Attention factory is prefill/decode-only and declares a prepared
backend requirement; its inference adapter loads FlashInfer. SDPA/eager offer
explicit computation-state paths in addition to their unchanged
full-sequence training computation. State availability is checked through concrete
`cache_spec()` declarations, separately from mode/precision metadata.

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
