# GPT components

Choose the functional directory first, then the mathematical family file and
its opening implementation index. Components are selected through the slots in
[`GPTComponents`](../config.py); [GPT construction](../README.md) owns composition.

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
| [parallel_linear.py](parallel_linear.py) | Official PyTorch TP projection hooks over local parameter storage |
| [utils.py](utils.py) | Shared optional-library loading, tensor/group guards, prepared linear construction and scoped component-kernel bindings |
| [__init__.py](__init__.py) | Component factory and registration exports |

Each family file groups one configurable mathematical definition. Compare
implementations with matching configuration, parameters and logical input/output
layouts. Activation, head arrangement and parallel layout can be options within
a family; matching a filename does not establish bitwise equality. Automated
precision alignment remains future work.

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
arithmetic belong to the selected backend. The inference adapter supplies scoped
kernel bindings to the shared prepared-linear helper, without a modeling dependency
on inference. See the [backend guide](../../../../docs/component_backends.md#flashinfer-low-precision-projections)
for selections and scope; attention-core arithmetic and KV precision are unchanged.

`flashinfer_fp8_moe` and `flashinfer_nvfp4_moe` select a complete fused local
expert implementation with BF16 boundaries. Modeling keeps ordinary router and
expert parameters and selected-top-k softmax; the same scoped binding mechanism
supplies fused expert computation and combine. See the
[MoE capability subset](../../../../docs/component_backends.md#flashinfer-low-precision-moe)
for alignment and dependency requirements. This does not add inference EP.

Factories declare concrete parameter layouts, including ordinary direct
parameters. Model-specific fused compute/communication remains together in its
family implementation; shared native communication uses
[communication operations](../../../communication/README.md). Training lifecycle
and completion binding belong to [adapters](../../../training/adapters/README.md).

Read [component backends](../../../../docs/component_backends.md) for the detailed
catalogue, [precision contracts](../../../../docs/precision.md) for recipe binding,
and [parameter layouts](../../../../docs/parameter_layouts.md) for logical versus
physical storage. Keep the family index and registration current when adding
an implementation.
