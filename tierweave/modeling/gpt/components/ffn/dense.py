"""Dense feed-forward components, usable directly or as MoE experts.

Math family: down(activation(up(x))), optionally using a separate gate as
down(activation(gate(x)) * up(x)). Activation, gating, widths and bias are
configuration choices; compare backends only with matching choices and weights.
Existing factories select ungated GELU or gated SiLU (SwiGLU).

Implementation index (slot: mlp):
    gelu -> gelu_mlp
        PyTorch up -> GELU -> down; CPU/CUDA.
    swiglu -> swiglu_mlp
        PyTorch gate/up/down projections with SiLU gating; CPU/CUDA.
    tensor_parallel_gelu / tensor_parallel_swiglu
        Up/gate rows and down columns sharded; replicated token inputs/outputs;
        CPU/Gloo or CUDA/NCCL; caller-owned TP group; training/prefill/decode.
    liger_swiglu -> liger_swiglu_mlp
        Liger/Triton SiLU-and-multiply kernel; local CUDA tensors;
        surrounding GEMMs remain separate; first-order, one backward per forward.
    flashinfer_fp8_gelu / flashinfer_fp8_swiglu
    flashinfer_nvfp4_gelu / flashinfer_nvfp4_swiglu
        Prepared low-precision projections; prefill/decode only. External
        activation/weight/output remain FP16 or BF16; adapters bind the kernels.
    flashinfer_fp8_quantized_gelu / flashinfer_fp8_quantized_swiglu
    flashinfer_nvfp4_quantized_gelu / flashinfer_nvfp4_quantized_swiglu
        Physical payload/scale parameters; floating or encoded input with explicit
        input_scale/input_global_scale; activation, gating and output are floating.

Only the tensor_parallel variants communicate. Whole MoE implementations use
the same mlp slot but live in moe.py. Liger input validation is in ../utils.py;
exact dependencies and dtype constraints are in each register_component record.
Factories declare all projection weights, biases and quantized scale slots as
direct contiguous parameters; a containing MoE may replace that arrangement.
"""
from __future__ import annotations

from collections import OrderedDict
from functools import partial
from typing import Any, Mapping

from ...config import GPTConfig
from .....core.parameter_layout import declare_parameter_layout
from .....core.module_effects import declare_forward_rng
from .....core.communication import GroupSpec
from .....communication.binding import bind_communication
from ..contracts import ComponentCommunication
from ..declarations import low_precision_comparison, matmul_metrics
from ..precision_recipes import _channel, _matching_contracts
from ..registry import ComponentBenchmark, ComponentComparison, register_component
from ..utils import (
    _parameter_check_values, _prepared_linear, _quantized_contracts, _quantized_linear,
    _validate_liger_tensors, _validate_process_group,
)


GELU_FFN_OPERATION = "gelu_ffn.v1"
SWIGLU_FFN_OPERATION = "swiglu_ffn.v1"


def _gated(activation: str) -> bool:
    if activation not in ("gelu", "swiglu"):
        raise ValueError("activation must be gelu or swiglu")
    return activation == "swiglu"


def dense_state_shapes(config: GPTConfig, activation: str) -> dict[str, tuple[int, ...]]:
    """Return canonical projection shapes relative to the MLP module."""
    gated = _gated(activation)
    width, intermediate = config.hidden_size, config.intermediate_size
    projections = {"up": (intermediate, width)}
    if gated:
        projections["gate"] = (intermediate, width)
    projections["down"] = (width, intermediate)
    shapes = {}
    for name, shape in projections.items():
        shapes[f"{name}.weight"] = shape
        if config.bias:
            shapes[f"{name}.bias"] = (shape[0],)
    return shapes


def dense_formula(hidden, weights, activation: str):
    """Differentiate explicit affine maps and activation equations on CPU."""
    import torch

    def project(value, name):
        matrix = weights[f"{name}.weight"].T
        bias = weights.get(f"{name}.bias")
        if bias is None:
            return value @ matrix
        # Keep one rounding boundary for the biased projection.
        return torch.addmm(bias, value.flatten(0, -2), matrix).unflatten(0, value.shape[:-1])

    up = project(hidden, "up")
    gated = _gated(activation)
    value = project(hidden, "gate") if gated else up
    # Evaluate each activation in at least FP32 before rounding its output.
    x = value if value.dtype == torch.float64 else value.float()
    if gated:
        activated = (x * x.sigmoid()).to(up.dtype) * up
    else:
        activated = (0.5 * x * (1 + (x * (2 ** -0.5)).erf())).to(up.dtype)
    return project(activated, "down")


def dense_functional(torch, hidden, weights, activation: str):
    """Evaluate one dense FFN or MoE expert with functional PyTorch projections."""
    F = torch.nn.functional
    up = F.linear(hidden, weights["up.weight"], weights.get("up.bias"))
    if _gated(activation):
        gate = F.linear(hidden, weights["gate.weight"], weights.get("gate.bias"))
        activated = F.silu(gate) * up
    else:
        activated = F.gelu(up)
    return F.linear(activated, weights["down.weight"], weights.get("down.bias"))


def dense_macs(shape, intermediate_size, activation):
    """Count up and down projections plus the gate for gated activations."""
    batch, length, width = shape
    return batch * length * width * intermediate_size * (3 if _gated(activation) else 2)


def _dense_inputs(shape, activation, intermediate_size, bias):
    _, length, width = shape
    config = GPTConfig(vocab_size=1, max_seq_len=length, num_layers=1, num_heads=1, hidden_size=width,
                       intermediate_size=intermediate_size, bias=bias)

    def weight_scale(key):
        return (config.intermediate_size if key.startswith("down.") else width) ** -0.5

    def functional(torch, hidden, weights):
        return dense_functional(torch, hidden, weights, activation)

    return dict(
        config=config, functional=functional, formula=lambda hidden, weights: dense_formula(hidden, weights, activation),
        parameter_schema="swiglu.gate_up_down.v1" if _gated(activation) else "gelu.up_down.v1",
        parameter_layout_recipe=f"ffn.{activation}.direct.v1",
        state_shapes=dense_state_shapes(config, activation), weight_scale=weight_scale,
        conditions={"activation": activation, "intermediate_size": config.intermediate_size, "bias": bias},
        metrics=partial(matmul_metrics, shape, dense_macs(shape, config.intermediate_size, activation), "dense FFN"),
        timing_scope="completed local dense FFN",
    )


def _gelu_inputs(shape, *, intermediate_size, bias):
    return _dense_inputs(shape, "gelu", intermediate_size, bias)


def _swiglu_inputs(shape, *, intermediate_size, bias):
    return _dense_inputs(shape, "swiglu", intermediate_size, bias)


def _dense_benchmark(activation, inputs):
    return ComponentBenchmark(
        name=f"dense_ffn_{activation}", workload=f"ffn.dense.{activation}",
        reference="functional", reference_kind="functional",
        modes=("training", "prefill", "decode"), inputs=inputs,
        defaults={"batch_size": 2, "sequence_length": 8, "hidden_size": 64, "intermediate_size": 256,
                  "bias": True, "mode": "training", "dtype": "float32"},
    )


_GELU_BENCHMARK = _dense_benchmark("gelu", _gelu_inputs)
_SWIGLU_BENCHMARK = _dense_benchmark("swiglu", _swiglu_inputs)


@register_component("mlp", "gelu", backend="torch", dependencies=("torch",),
                    operation=GELU_FFN_OPERATION, benchmark=_GELU_BENCHMARK,
                    modes=("training", "prefill", "decode"),
                    contracts=_matching_contracts(
                        "tierweave.ffn.gelu", forward_guarantees={"arithmetic": "backend_defined"},
                        backward_guarantees={"arithmetic": "backend_defined"}, native_graph_backends=("cuda_graph",)),
                    devices=("cpu", "cuda"), parameter_schema="gelu.up_down.v1",
                    parameter_layout_kind="direct", parameter_layout_recipe="ffn.gelu.direct.v1")
def gelu_mlp(config: GPTConfig) -> Any:
    from torch import nn

    module = nn.Sequential(OrderedDict((
        ("up", nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)),
        ("activation", nn.GELU()),
        ("down", nn.Linear(config.intermediate_size, config.hidden_size, bias=config.bias)),
    )))
    return declare_forward_rng(declare_parameter_layout(module, "ffn.gelu.direct.v1"), False,
                               guard_attributes=(("activation", "approximate"),))


@register_component("mlp", "swiglu", backend="torch", dependencies=("torch",),
                    operation=SWIGLU_FFN_OPERATION, benchmark=_SWIGLU_BENCHMARK,
                    modes=("training", "prefill", "decode"),
                    contracts=_matching_contracts(
                        "tierweave.ffn.swiglu", forward_guarantees={"arithmetic": "backend_defined"},
                        backward_guarantees={"arithmetic": "backend_defined"}, native_graph_backends=("cuda_graph",)),
                    devices=("cpu", "cuda"), parameter_schema="swiglu.gate_up_down.v1",
                    parameter_layout_kind="direct", parameter_layout_recipe="ffn.swiglu.direct.v1")
def swiglu_mlp(config: GPTConfig) -> Any:
    from torch import nn
    from torch.nn import functional as F

    class SwiGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)
            self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)
            self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.bias)

        def forward(self, hidden):
            return self.down(F.silu(self.gate(hidden)) * self.up(hidden))

    return declare_forward_rng(declare_parameter_layout(SwiGLU(), "ffn.swiglu.direct.v1"), False)


def _parallel_dense_inputs(**settings):
    from ..parallel_inputs import _Partition, parallel_inputs

    def partition(config, hidden, weights, rank, size):
        if size == 1:
            return _Partition(..., dict.fromkeys(weights, ...))
        step, remainder = divmod(config.intermediate_size, size)
        if remainder:
            raise ValueError("FFN intermediate width must be divisible by TP size")
        shard = slice(rank * step, (rank + 1) * step)
        indices = {key: shard if key.startswith(("gate.", "up.")) else ... for key in weights}
        indices["down.weight"] = (slice(None), shard)
        return _Partition(..., indices)

    return parallel_inputs(axis="tp", partition=partition, **settings)


def _parallel_dense(activation):
    return ComponentComparison(
        name=f"parallel_dense_{activation}", workload=f"ffn.dense.parallel.{activation}",
        logical=f"ffn.dense.{activation}", reference="functional", inputs=_parallel_dense_inputs,
        backends=("gloo", "nccl"),
        defaults={"batch_size": 2, "sequence_length": 8, "hidden_size": 64, "intermediate_size": 192,
                  "bias": True, "mode": "training", "dtype": "float32"},
    )


def _tensor_parallel_mlp_contracts(recipe):
    return _matching_contracts(
        recipe,
        forward_guarantees={"arithmetic": "backend_defined"},
        backward_guarantees={"arithmetic": "backend_defined"},
        communication=lambda dtype: (ComponentCommunication(
            implementation="tierweave.communication", operations=("all_gather", "all_reduce"),
            group="tp", adapter="native", forward_protocol="tierweave.parallel.forward.v1",
            backward_protocol="tierweave.parallel.backward.v1", backends=("gloo", "nccl"),
            forward=(_channel("shape_metadata", "int64"),
                     _channel("projection_partials", dtype, reduction="sum")),
            backward=(_channel("input_gradients", dtype, reduction="sum"),),
            constraints=("Replicated tokens: output SUM and input-gradient SUM; no SP or CP.",
                         "Up/gate rows and down columns are disjoint parameter shards.",
                         "Down bias is replicated and added after output SUM; no replica gradient reduction."),
        ),),
    )


@register_component(
    "mlp", "tensor_parallel_gelu", backend="torch", dependencies=("torch",),
    comparisons=(_parallel_dense("gelu"),),
    modes=("training", "prefill", "decode"), devices=("cpu", "cuda"),
    contracts=_tensor_parallel_mlp_contracts("tierweave.ffn.tensor_parallel_gelu"),
    parameter_schema="gelu.up_down.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="ffn.gelu.direct.v1",
    constraints=("Explicit TP GroupSpec/process_group; intermediate_size divisible by TP size.",
                 "Replicated [batch, sequence, hidden] tokens; SP disabled; CP=1.",
                 "First-order autograd; same output cotangent on each TP rank."),
)
def tensor_parallel_gelu_mlp(
    config: GPTConfig, group: GroupSpec, process_group: Any, *,
    sequence_parallel: bool = False,
    communication_implementations: Mapping[str, str] | None = None,
    communication_topology: str = "unknown",
) -> Any:
    """GELU with local up rows/down columns and replicated token boundaries."""
    return _tensor_parallel_mlp(
        config, group, process_group, gated=False, sequence_parallel=sequence_parallel,
        communication_implementations=communication_implementations,
        communication_topology=communication_topology,
    )


@register_component(
    "mlp", "tensor_parallel_swiglu", backend="torch", dependencies=("torch",),
    comparisons=(_parallel_dense("swiglu"),),
    modes=("training", "prefill", "decode"), devices=("cpu", "cuda"),
    contracts=_tensor_parallel_mlp_contracts("tierweave.ffn.tensor_parallel_swiglu"),
    parameter_schema="swiglu.gate_up_down.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="ffn.swiglu.direct.v1",
    constraints=("Explicit TP GroupSpec/process_group; intermediate_size divisible by TP size.",
                 "Replicated [batch, sequence, hidden] tokens; SP disabled; CP=1.",
                 "First-order autograd; same output cotangent on each TP rank."),
)
def tensor_parallel_swiglu_mlp(
    config: GPTConfig, group: GroupSpec, process_group: Any, *,
    sequence_parallel: bool = False,
    communication_implementations: Mapping[str, str] | None = None,
    communication_topology: str = "unknown",
) -> Any:
    """SwiGLU with matching gate/up shards and replicated token boundaries."""
    return _tensor_parallel_mlp(
        config, group, process_group, gated=True, sequence_parallel=sequence_parallel,
        communication_implementations=communication_implementations,
        communication_topology=communication_topology,
    )


def _tensor_parallel_mlp(
    config: GPTConfig, group: GroupSpec, process_group: Any, *, gated: bool,
    sequence_parallel: bool, communication_implementations: Mapping[str, str] | None,
    communication_topology: str,
) -> Any:
    if not isinstance(config, GPTConfig):
        raise TypeError("config must be a GPTConfig")
    if not isinstance(group, GroupSpec):
        raise TypeError("group must be a GroupSpec")
    if type(sequence_parallel) is not bool:
        raise TypeError("sequence_parallel must be a bool")
    if sequence_parallel:
        raise ValueError("Tensor-parallel dense MLP currently requires sequence_parallel=False")
    if config.intermediate_size % group.size:
        raise ValueError("Tensor-parallel dense MLP requires intermediate_size divisible by TP group size")
    process_group = _validate_process_group(group, process_group)

    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.nn import functional as F
    from .....core.parameter_sharding import (
        ParameterShard, ParameterShardingContract, declare_parameter_sharding,
    )
    from ..parallel_linear import make_tensor_parallel_reductions

    rank = dist.get_rank(process_group)
    native_group = isinstance(process_group, dist.ProcessGroup)
    prepared_world = dist.group.WORLD if native_group else None
    local_width = config.intermediate_size // group.size
    communication = bind_communication(
        process_group, group_spec=group, operations=("all_gather", "all_reduce"),
        implementations=communication_implementations, topology=communication_topology,
    )
    copy_to_parallel, reduce_from_parallel = make_tensor_parallel_reductions(communication, group.size)
    dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    layout = f"ffn.{'swiglu' if gated else 'gelu'}.direct.v1"

    class TensorParallelMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.up = nn.Linear(config.hidden_size, local_width, bias=config.bias)
            if gated:
                self.gate = nn.Linear(config.hidden_size, local_width, bias=config.bias)
            self.activation = nn.SiLU() if gated else nn.GELU()
            self.down = nn.Linear(local_width, config.hidden_size, bias=config.bias)
            self.parallel_group = group
            self.parallel_process_group = process_group
            self.parallel_communication = communication
            self.parallel_token_layout = "replicated"
            self.parallel_signature = (
                f"tp_mlp.v1;hidden={config.hidden_size};intermediate={config.intermediate_size};"
                f"bias={config.bias};gated={gated};tokens=replicated;"
                "up-gate=row-sharded;down=column-sharded;down-bias=replicated;"
                f"communication={communication.signature!r}"
            )

        def forward(self, hidden):
            if torch.is_inference_mode_enabled():
                # Native process-group workers may update collective outputs
                # outside InferenceMode; use ordinary no-grad allocations.
                with torch.inference_mode(False), torch.no_grad():
                    return self._forward(hidden)
            return self._forward(hidden)

        def _forward(self, hidden):
            if self.parallel_communication is not communication:
                raise RuntimeError("TP communication binding changed; rebuild the component")
            if not isinstance(hidden, torch.Tensor):
                raise TypeError("TP dense MLP expects a Tensor")
            if native_group:
                if not dist.is_initialized() or dist.group.WORLD is not prepared_world:
                    raise RuntimeError("Prepared TP process-group lifecycle changed; rebuild the component")
                if dist.get_rank(process_group) != rank:
                    raise ValueError("This rank is no longer a member of the prepared TP process group")
            else:
                _validate_process_group(group, process_group)
            shape = tuple(hidden.shape) if hidden.ndim == 3 else (-1, -1, -1)
            dtype = dtypes.index(hidden.dtype) if hidden.dtype in dtypes else -1
            packet = torch.tensor(
                (*shape, dtype, int(hidden.layout == torch.strided), config.hidden_size,
                 config.intermediate_size, int(config.bias), int(gated)),
                dtype=torch.int64, device=hidden.device,
            )
            packets = [torch.empty_like(packet) for _ in range(group.size)]
            communication.all_gather(packets, packet)
            metadata = [tuple(value.tolist()) for value in packets]
            if any(item != metadata[0] for item in metadata[1:]):
                raise ValueError("TP dense MLP requires equal input shapes, dtypes and configuration across ranks")
            batch, length, width, dtype, strided = metadata[0][:5]
            if batch < 1 or length < 1 or width != config.hidden_size or dtype < 0 or not strided:
                raise ValueError("TP dense MLP requires nonempty floating-point [batch, sequence, hidden_size] inputs")
            projected_input = copy_to_parallel(hidden)
            up = self.up(projected_input)
            value = self.activation(self.gate(projected_input)) * up if gated else self.activation(up)
            output = reduce_from_parallel(F.linear(value, self.down.weight))
            return output if self.down.bias is None else output + self.down.bias

    start, stop = rank * local_width, (rank + 1) * local_width
    shards = [ParameterShard("down.weight", (config.hidden_size, config.intermediate_size),
                             1, ((start, stop),))]
    if config.bias:
        shards.append(ParameterShard("down.bias", (config.hidden_size,)))
    for name in ("up", "gate") if gated else ("up",):
        shards.append(ParameterShard(f"{name}.weight", (config.intermediate_size, config.hidden_size),
                                     0, ((start, stop),)))
        if config.bias:
            shards.append(ParameterShard(f"{name}.bias", (config.intermediate_size,), 0, ((start, stop),)))
    module = declare_parameter_layout(TensorParallelMLP(), layout)
    module = declare_parameter_sharding(module, ParameterShardingContract(group, rank, tuple(shards)))
    return declare_forward_rng(module, False)


@register_component(
    "mlp", "liger_swiglu", backend="liger", dependencies=("torch", "liger-kernel", "triton"),
    operation=SWIGLU_FFN_OPERATION,
    modes=("training", "prefill", "decode"),
    contracts=_matching_contracts(
        "tierweave.ffn.liger_swiglu", dtypes=("float16", "bfloat16", "float32"),
        forward_guarantees={"gemm_arithmetic": "backend_defined", "silu_multiply_arithmetic": "backend_defined"},
        backward_guarantees={"arithmetic": "backend_defined"},
        constraints=("First-order autograd; one backward per forward.",)),
    devices=("cuda",), dtypes=("float16", "bfloat16", "float32"),
    parameter_schema="swiglu.gate_up_down.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="ffn.swiglu.direct.v1",
    constraints=("Nonempty plain local strided tensors on one CUDA device.",
                 "Fuses SiLU and multiplication, not the surrounding GEMMs.",
                 "First-order autograd; backward may overwrite private gate/up intermediates once."),
)
def liger_swiglu_mlp(config: GPTConfig) -> Any:
    """Fuse gate activation and multiplication, preserving gate/up/down parameters."""
    from torch import nn

    try:
        from liger_kernel.ops.swiglu import LigerSiLUMulFunction
    except ImportError as error:
        raise ImportError(
            "mlp/liger_swiglu could not import LigerSiLUMulFunction; install a compatible "
            "liger-kernel with its GPU dependencies."
        ) from error

    class LigerSwiGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)
            self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)
            self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.bias)

        def forward(self, hidden):
            _validate_liger_tensors("mlp/liger_swiglu", hidden, *_parameter_check_values(self))
            return self.down(LigerSiLUMulFunction.apply(self.gate(hidden), self.up(hidden)))

    return declare_parameter_layout(LigerSwiGLU(), "ffn.swiglu.direct.v1")


def _flashinfer_mlp(config: GPTConfig, backend: str, *, gated: bool) -> Any:
    """Keep ordinary parameter slots and module hooks around prepared projections."""
    from torch import nn
    from torch.nn import functional as F

    linear = partial(_prepared_linear, bias=config.bias, backend=backend)

    if gated:
        class SwiGLU(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = linear(config.hidden_size, config.intermediate_size)
                self.up = linear(config.hidden_size, config.intermediate_size)
                self.down = linear(config.intermediate_size, config.hidden_size)

            def forward(self, hidden):
                return self.down(F.silu(self.gate(hidden)) * self.up(hidden))

        module, layout = SwiGLU(), "ffn.swiglu.direct.v1"
    else:
        module = nn.Sequential(OrderedDict((
            ("up", linear(config.hidden_size, config.intermediate_size)),
            ("activation", nn.GELU()),
            ("down", linear(config.intermediate_size, config.hidden_size)),
        )))
        layout = "ffn.gelu.direct.v1"
    return declare_parameter_layout(module, layout)


def _quantized_mlp(config: GPTConfig, backend: str, *, gated: bool,
                   output_dtype: str, input_dtype: str | None) -> Any:
    from torch import nn

    input_dtype = output_dtype if input_dtype is None else input_dtype
    linear = partial(_quantized_linear, bias=config.bias, backend=backend, output_dtype=output_dtype)

    class QuantizedMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.up = linear(config.hidden_size, config.intermediate_size, input_dtype=input_dtype)
            if gated:
                self.gate = linear(config.hidden_size, config.intermediate_size, input_dtype=input_dtype)
            self.activation = nn.SiLU() if gated else nn.GELU()
            self.down = linear(config.intermediate_size, config.hidden_size)

        def forward(self, hidden, *, input_scale=None, input_global_scale=None):
            arguments = {"input_scale": input_scale, "input_global_scale": input_global_scale}
            up = self.up(hidden, **arguments)
            value = self.activation(self.gate(hidden, **arguments)) * up if gated else self.activation(up)
            return self.down(value)

    module = QuantizedMLP()
    module.component_input_dtype, module.component_output_dtype = input_dtype, output_dtype
    module.component_weight_dtype = "float8_e4m3fn" if backend == "flashinfer_fp8" else "uint8"
    layout = f"ffn.{'swiglu' if gated else 'gelu'}.{backend}.quantized.direct.v1"
    return declare_parameter_layout(module, layout)


_LOW_PRECISION_GELU = low_precision_comparison(_GELU_BENCHMARK, "dense_ffn_gelu")
_LOW_PRECISION_SWIGLU = low_precision_comparison(_SWIGLU_BENCHMARK, "dense_ffn_swiglu")


@register_component(
    "mlp", "flashinfer_fp8_quantized_gelu", backend="flashinfer", modes=("prefill", "decode"),
    comparisons=(_LOW_PRECISION_GELU,),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",),
    dtypes=("float16", "bfloat16", "float8_e4m3fn"),
    contracts=_quantized_contracts("tierweave.ffn.flashinfer_fp8_quantized_gelu", "flashinfer_fp8",
                                   native_graph_backends=("cuda_graph",)),
    parameter_schema="gelu.fp8_weight_scale.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="ffn.gelu.flashinfer_fp8.quantized.direct.v1",
    constraints=("NVIDIA GPU; prequantized FP8 weights and scalar FP32 dequant scales; hidden/intermediate widths aligned to 128.",),
)
def flashinfer_fp8_quantized_gelu_mlp(config: GPTConfig, *, output_dtype: str = "bfloat16",
                                     input_dtype: str | None = None) -> Any:
    return _quantized_mlp(config, "flashinfer_fp8", gated=False, output_dtype=output_dtype, input_dtype=input_dtype)


@register_component(
    "mlp", "flashinfer_fp8_quantized_swiglu", backend="flashinfer", modes=("prefill", "decode"),
    comparisons=(_LOW_PRECISION_SWIGLU,),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",),
    dtypes=("float16", "bfloat16", "float8_e4m3fn"),
    contracts=_quantized_contracts("tierweave.ffn.flashinfer_fp8_quantized_swiglu", "flashinfer_fp8",
                                   native_graph_backends=("cuda_graph",)),
    parameter_schema="swiglu.fp8_weight_scale.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="ffn.swiglu.flashinfer_fp8.quantized.direct.v1",
    constraints=("NVIDIA GPU; prequantized FP8 weights and scalar FP32 dequant scales; hidden/intermediate widths aligned to 128.",),
)
def flashinfer_fp8_quantized_swiglu_mlp(config: GPTConfig, *, output_dtype: str = "bfloat16",
                                       input_dtype: str | None = None) -> Any:
    return _quantized_mlp(config, "flashinfer_fp8", gated=True, output_dtype=output_dtype, input_dtype=input_dtype)


@register_component(
    "mlp", "flashinfer_nvfp4_quantized_gelu", backend="flashinfer", modes=("prefill", "decode"),
    comparisons=(_LOW_PRECISION_GELU,),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",),
    dtypes=("float16", "bfloat16", "uint8"),
    contracts=_quantized_contracts("tierweave.ffn.flashinfer_nvfp4_quantized_gelu", "flashinfer_nvfp4",
                                   native_graph_backends=("cuda_graph",)),
    parameter_schema="gelu.nvfp4_weight_scales.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="ffn.gelu.flashinfer_nvfp4.quantized.direct.v1",
    constraints=("NVIDIA GPU; packed NVFP4 weights, linear group-16 E4M3 scales and FP32 global dequant scales; widths aligned to 128.",),
)
def flashinfer_nvfp4_quantized_gelu_mlp(config: GPTConfig, *, output_dtype: str = "bfloat16",
                                       input_dtype: str | None = None) -> Any:
    return _quantized_mlp(config, "flashinfer_nvfp4", gated=False, output_dtype=output_dtype, input_dtype=input_dtype)


@register_component(
    "mlp", "flashinfer_nvfp4_quantized_swiglu", backend="flashinfer", modes=("prefill", "decode"),
    comparisons=(_LOW_PRECISION_SWIGLU,),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",),
    dtypes=("float16", "bfloat16", "uint8"),
    contracts=_quantized_contracts("tierweave.ffn.flashinfer_nvfp4_quantized_swiglu", "flashinfer_nvfp4",
                                   native_graph_backends=("cuda_graph",)),
    parameter_schema="swiglu.nvfp4_weight_scales.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="ffn.swiglu.flashinfer_nvfp4.quantized.direct.v1",
    constraints=("NVIDIA GPU; packed NVFP4 weights, linear group-16 E4M3 scales and FP32 global dequant scales; widths aligned to 128.",),
)
def flashinfer_nvfp4_quantized_swiglu_mlp(config: GPTConfig, *, output_dtype: str = "bfloat16",
                                         input_dtype: str | None = None) -> Any:
    return _quantized_mlp(config, "flashinfer_nvfp4", gated=True, output_dtype=output_dtype, input_dtype=input_dtype)


@register_component(
    "mlp", "flashinfer_fp8_gelu", backend="flashinfer", dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"),
    comparisons=(_LOW_PRECISION_GELU,),
    modes=("prefill", "decode"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_matching_contracts("tierweave.ffn.flashinfer_fp8_gelu", modes=("prefill", "decode"),
                                  dtypes=("float16", "bfloat16"), forward_guarantees={}, backward_guarantees={},
                                  native_graph_backends=("cuda_graph",)),
    parameter_schema="gelu.up_down.v1", parameter_layout_kind="direct", parameter_layout_recipe="ffn.gelu.direct.v1",
    constraints=("Requires prepared projection kernels; external weights remain FP16/BF16.",
                 "NVIDIA GPU; projection alignment padding belongs to the backend."),
)
def flashinfer_fp8_gelu_mlp(config: GPTConfig) -> Any:
    return _flashinfer_mlp(config, "flashinfer_fp8", gated=False)


@register_component(
    "mlp", "flashinfer_fp8_swiglu", backend="flashinfer", dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"),
    comparisons=(_LOW_PRECISION_SWIGLU,),
    modes=("prefill", "decode"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_matching_contracts("tierweave.ffn.flashinfer_fp8_swiglu", modes=("prefill", "decode"),
                                  dtypes=("float16", "bfloat16"), forward_guarantees={}, backward_guarantees={},
                                  native_graph_backends=("cuda_graph",)),
    parameter_schema="swiglu.gate_up_down.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="ffn.swiglu.direct.v1",
    constraints=("Requires prepared projection kernels; external weights remain FP16/BF16.",
                 "NVIDIA GPU; projection alignment padding belongs to the backend."),
)
def flashinfer_fp8_swiglu_mlp(config: GPTConfig) -> Any:
    return _flashinfer_mlp(config, "flashinfer_fp8", gated=True)


@register_component(
    "mlp", "flashinfer_nvfp4_gelu", backend="flashinfer", dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"),
    comparisons=(_LOW_PRECISION_GELU,),
    modes=("prefill", "decode"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_matching_contracts("tierweave.ffn.flashinfer_nvfp4_gelu", modes=("prefill", "decode"),
                                  dtypes=("float16", "bfloat16"), forward_guarantees={}, backward_guarantees={},
                                  native_graph_backends=("cuda_graph",)),
    parameter_schema="gelu.up_down.v1", parameter_layout_kind="direct", parameter_layout_recipe="ffn.gelu.direct.v1",
    constraints=("Requires prepared projection kernels; external weights remain FP16/BF16.",
                 "NVIDIA GPU; projection alignment padding belongs to the backend."),
)
def flashinfer_nvfp4_gelu_mlp(config: GPTConfig) -> Any:
    return _flashinfer_mlp(config, "flashinfer_nvfp4", gated=False)


@register_component(
    "mlp", "flashinfer_nvfp4_swiglu", backend="flashinfer", dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"),
    comparisons=(_LOW_PRECISION_SWIGLU,),
    modes=("prefill", "decode"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_matching_contracts("tierweave.ffn.flashinfer_nvfp4_swiglu", modes=("prefill", "decode"),
                                  dtypes=("float16", "bfloat16"), forward_guarantees={}, backward_guarantees={},
                                  native_graph_backends=("cuda_graph",)),
    parameter_schema="swiglu.gate_up_down.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="ffn.swiglu.direct.v1",
    constraints=("Requires prepared projection kernels; external weights remain FP16/BF16.",
                 "NVIDIA GPU; projection alignment padding belongs to the backend."),
)
def flashinfer_nvfp4_swiglu_mlp(config: GPTConfig) -> Any:
    return _flashinfer_mlp(config, "flashinfer_nvfp4", gated=True)


__all__ = ("gelu_mlp", "swiglu_mlp", "liger_swiglu_mlp", "flashinfer_fp8_gelu_mlp", "flashinfer_fp8_swiglu_mlp",
           "flashinfer_nvfp4_gelu_mlp", "flashinfer_nvfp4_swiglu_mlp",
           "flashinfer_fp8_quantized_gelu_mlp", "flashinfer_fp8_quantized_swiglu_mlp",
           "flashinfer_nvfp4_quantized_gelu_mlp", "flashinfer_nvfp4_quantized_swiglu_mlp",
           "dense_formula", "dense_functional", "dense_macs", "dense_state_shapes")
