"""MoE components with explicit routing and complete expert parameters.

Math family: select top-k router logits, softmax over those selected logits,
then sum their weighted expert outputs. Compare backends with matching routing,
top-k, expert definitions and parameters, mapping EP shards by global expert ID.
Dispatch and grouped computation change execution, not that global function.

Implementation index (slot: mlp; training/prefill/decode unless noted):
    build_local_moe (unregistered)
        Local PyTorch routing with complete dense experts for composition
        and the routed candidate in both built-in comparisons.
    expert_parallel -> build_expert_parallel_moe
        PyTorch reference; all-to-all dispatch/combine and per-expert compute;
        CPU/Gloo or CUDA/NCCL; explicit EP group/handle and num_experts;
        equal expert partitions.
    replicated_expert_parallel -> build_replicated_expert_parallel_moe
        Prefill/decode only; replicated boundary tokens are partitioned once
        before native EP routing and gathered back after expert computation.
    scattermoe -> build_scattermoe
        ScatterMoE grouped GELU experts; local CUDA compute, no EP communication;
        planned expert views or standalone packing; no CUDA autocast.
    sonicmoe -> build_sonicmoe
        SonicMoE softmax-top-k router and grouped SwiGLU experts;
        local FP16/BF16 CUDA-capable NVIDIA GPU compute; no EP communication.
    deep_ep_deepgemm -> build_deep_ep_deepgemm_moe
        DeepEP V2.6 expanded dispatch/combine; DeepGEMM BF16 grouped SwiGLU;
        CUDA/NCCL; explicit EP group, EPBuffer and capacity; PyTorch FP32 weight gradients.
    flash_comm -> build_flash_comm_moe
        FlashComm fused dispatch/FC1 and FC2/combine forward; native all-to-all
        and PyTorch replay backward; CUDA/NCCL; explicit EP group and
        caller-owned EPOverlapKernels.
    flashinfer_fp8_moe / flashinfer_nvfp4_moe
        Inference-only local SwiGLU experts; explicit selected-top-k routing,
        with prepared external fused/grouped low-precision computation.
    flashinfer_fp8_quantized_moe / flashinfer_nvfp4_quantized_moe
        Prequantized complete expert groups with explicit physical weight/scale
        parameters, canonical [up, gate] rows and BF16 routing/input/output.

All use selected-top-k softmax, with no auxiliary loss or token dropping.
Training implementations preserve complete optimizer units; top_k=1 gives zero
router gradient. Prequantized inference groups declare separate physical schemas.
Callers own group setup and parameter replicas. Training communication binding
uses training/adapters/parallel.py (native), deep_ep.py or flash_comm.py;
no training engine is imported here. External buffers remain caller-owned.
Default expert construction is in dense.py; group validation is in ../utils.py.
Physical parameter layouts declare complete logical matrices in expert order;
planned functional calls bind views directly, while standalone calls pack them.
All factories declare full layout contracts including the direct router. Native
EP declares direct expert parameters; a custom expert factory leaves layout unknown.
Exact dependencies, dtypes and constraints are in each register_component record.
"""
from __future__ import annotations

from functools import partial
from typing import Any, Callable, Mapping

from ...config import ComponentFactory, GPTConfig
from .dense import dense_formula, dense_functional, dense_macs, dense_state_shapes, gelu_mlp, swiglu_mlp
from ..contracts import ComponentCommunication, ComponentContract
from ..declarations import low_precision_comparison, matmul_metrics
from ..precision_recipes import _channel, _matching_contracts
from ..registry import ComponentBenchmark, ComponentComparison, register_component, resolve_components, use_components
from .....communication.binding import bind_communication
from ..utils import _get_component_kernel, _named_parameter_checks, _parameter_check_values, _validate_process_group
from .....core.communication import GroupSpec
from .....core.module_effects import declare_composed_forward_rng
from .....core.parameter_layout import ParameterPack, declare_parameter_layout, get_parameter_view
from .....core.precision import AdapterComputePrecision


GELU_MOE_OPERATION = "gelu_moe.v1"
SWIGLU_MOE_OPERATION = "swiglu_moe.v1"


def _validate_local_routing(num_experts: int, top_k: int) -> None:
    if type(num_experts) is not int or num_experts < 1:
        raise ValueError("num_experts must be a positive integer")
    if type(top_k) is not int or not 1 <= top_k <= num_experts:
        raise ValueError("top_k must be between one and num_experts")


def build_local_moe(config: GPTConfig, *, num_experts: int, top_k: int,
                    expert_factory: ComponentFactory = gelu_mlp) -> Any:
    """Build local selected-softmax routing with a fresh dense module per expert."""
    if not isinstance(config, GPTConfig) or not callable(expert_factory):
        raise TypeError("Expected a GPTConfig and an expert factory")
    _validate_local_routing(num_experts, top_k)

    import torch
    from torch import nn

    class LocalExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = nn.Linear(config.hidden_size, num_experts, bias=False)
            self.experts = nn.ModuleDict({str(i): expert_factory(config) for i in range(num_experts)})
            if len({id(expert) for expert in self.experts.values()}) != num_experts:
                raise ValueError("Each expert factory call must return a fresh module")

        def forward(self, hidden):
            rows = hidden.reshape(-1, config.hidden_size)
            scores, indices = self.router(rows).float().topk(top_k, dim=-1)
            gates = scores.softmax(dim=-1).to(hidden.dtype)
            result = torch.zeros_like(rows)
            for index, expert in self.experts.items():
                tokens, slots = torch.where(indices == int(index))
                values = expert(rows.index_select(0, tokens))
                result = result.index_add(0, tokens, values * gates[tokens, slots, None])
            return result.reshape_as(hidden)

    module = LocalExperts()
    return declare_composed_forward_rng(module, module.experts.values())


def moe_macs(shape, intermediate_size, activation, *, num_experts, top_k):
    """Count the router and selected expert projections, excluding padded routes."""
    batch, length, width = shape
    router = batch * length * width * num_experts
    return router + top_k * dense_macs(shape, intermediate_size, activation)


def _moe_inputs(shape, activation, intermediate_size, num_experts, top_k, bias):
    """Compare sparse dispatch with all-expert evaluation and an independent dense gate formula."""
    batch, length, width = shape
    _validate_local_routing(num_experts, top_k)
    config = GPTConfig(vocab_size=1, max_seq_len=length, num_layers=1, num_heads=1, hidden_size=width,
                       intermediate_size=intermediate_size, bias=bias)
    expert = dense_state_shapes(config, activation)

    def state_shapes():
        shapes = {"router.weight": (num_experts, width)}
        for i in range(num_experts):
            shapes.update({f"experts.{i}.{key}": size for key, size in expert.items()})
        return shapes

    def describe_operands(hidden, weights):
        import torch

        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            logits = hidden.reshape(-1, width).float() @ weights["router.weight"].float().T
            ids = logits.topk(top_k, dim=-1).indices
            counts = ids.flatten().bincount(minlength=num_experts)
            peak = int(counts.max())
            return {"logical_expert_load": {"assignments": ids.numel(), "peak": peak,
                                            "empty": int((counts == 0).sum()),
                                            "peak_to_mean": peak * num_experts / ids.numel()}}

    def expert_weights(weights, i):
        return {key: weights[f"experts.{i}.{key}"] for key in expert}

    def functional(torch, hidden, weights):
        flat = hidden.reshape(-1, width)
        logits = torch.nn.functional.linear(flat, weights["router.weight"])
        selected, ids = logits.float().topk(top_k, dim=-1)
        gates = selected.softmax(-1).to(flat.dtype)
        outputs = torch.stack([dense_functional(torch, flat, expert_weights(weights, i), activation)
                               for i in range(num_experts)], dim=1)
        routed = outputs.gather(1, ids.unsqueeze(-1).expand(-1, -1, width))
        return (routed * gates.unsqueeze(-1)).sum(1).reshape(shape)

    def formula(hidden, weights):
        # Independently differentiate the dense gate matrix. The softmax is
        # over selected logits only, so a single selected expert has gate one.
        logits = (hidden @ weights["router.weight"].T).float()
        selected, ids = logits.topk(top_k, dim=-1)
        gates = logits.new_zeros(logits.shape).scatter(-1, ids, selected.softmax(-1)).to(hidden.dtype)
        return sum(gates[..., i:i + 1] * dense_formula(hidden, expert_weights(weights, i), activation)
                   for i in range(num_experts))

    def routed(config, build_component):
        return build_local_moe(config, num_experts=num_experts, top_k=top_k,
                               expert_factory=lambda _: build_component("mlp", activation))

    def check_candidate(name, torch):
        if name == "sonicmoe" and (
                torch.version.hip is not None or torch.cuda.get_device_capability() not in ((9, 0), (10, 0))
                or width % 16 or config.intermediate_size % 16 or num_experts > 32768
                or batch * length * top_k >= 2**31):
            return "not_applicable", "SonicMoE requires a compatible NVIDIA device and expert dimensions"
        return None

    def build_module(builder):
        factory = resolve_components(builder.components)["mlp"]

        @use_components(mlp=partial(factory, num_experts=num_experts, top_k=top_k))
        def construct(scoped):
            module = scoped.component("mlp")
            return module, module

        return construct(builder)

    work = moe_macs(shape, config.intermediate_size, activation, num_experts=num_experts, top_k=top_k)
    return dict(
        config=config, functional=functional, formula=formula, local_modules={"routed": routed},
        describe_operands=describe_operands, build_module=build_module, check_candidate=check_candidate,
        parameter_schema=("moe.router_global_swiglu_experts.v1" if activation == "swiglu"
                          else "moe.router_global_experts.v1"),
        parameter_layout_kind="packed", parameter_layout_recipe=f"moe.{activation}_expert_major.v1",
        state_shapes=state_shapes,
        weight_scale=lambda key: (config.intermediate_size if ".down." in key else width) ** -0.5,
        conditions={"activation": activation, "num_experts": num_experts, "top_k": top_k,
                    "intermediate_size": config.intermediate_size, "bias": bias, "routing": "selected_softmax",
                    "expert_parallel": False, "token_dropping": False, "auxiliary_loss": False},
        metrics=partial(matmul_metrics, shape, work, "router and selected experts"),
        timing_scope="completed local MoE",
        timing_suffix=" including routing, expert computation, combination and any standalone packing",
    )


def _gelu_moe_inputs(shape, *, intermediate_size, num_experts, top_k, bias):
    return _moe_inputs(shape, "gelu", intermediate_size, num_experts, top_k, bias)


def _swiglu_moe_inputs(shape, *, intermediate_size, num_experts, top_k, bias):
    return _moe_inputs(shape, "swiglu", intermediate_size, num_experts, top_k, bias)


def _moe_benchmark(activation, inputs):
    return ComponentBenchmark(
        name=f"moe_{activation}", workload=f"ffn.moe.{activation}", reference="all_experts",
        reference_kind="functional", local_candidates=("routed",),
        modes=("training", "prefill", "decode"), inputs=inputs,
        defaults={"batch_size": 2, "sequence_length": 8, "hidden_size": 64, "intermediate_size": 128,
                  "num_experts": 4, "top_k": 2, "bias": True, "mode": "training", "dtype": "float32"},
    )


def _parallel_moe_inputs(*, replicated=False, routing="random", **settings):
    from ..parallel_inputs import _Partition, parallel_inputs

    if routing not in ("random", "hot", "spread"):
        raise ValueError("Expected random, hot or spread expert routing")
    if replicated and settings["mode"] == "training":
        raise ValueError("Replicated EP requires prefill or decode")
    experts, top_k = settings["num_experts"], settings["top_k"]
    rows = settings["batch_size"] * settings["sequence_length"]

    def partition(config, hidden, weights, rank, size):
        if routing != "random":
            import torch

            # Exercise the real top-k operator with one active feature per destination.
            router = weights["router.weight"].zero_()
            groups = size if routing == "spread" else 1
            per_group, remainder = divmod(experts, groups)
            if remainder or top_k > per_group or groups > config.hidden_size:
                raise ValueError("Spread routing needs equal EP shards, top_k local experts and one feature per rank")
            hidden[..., :groups].zero_()
            for index in range(groups):
                hidden.view(-1, config.hidden_size)[index::groups, index] = 1
                start = index * per_group
                router[start:start + top_k, index] = torch.linspace(1.5, 0.5, top_k, device="cpu", dtype=router.dtype)

        count, remainder = divmod(experts, size)
        if remainder:
            raise ValueError("num_experts must be divisible by EP size")
        owned = range(rank * count, (rank + 1) * count)
        indices = {key: (slice(None) if int(key.split(".")[1]) in owned else None)
                   for key in weights if key.startswith("experts.")}
        local, extra = divmod(rows, size)
        start = local * rank + min(rank, extra)
        tokens = ... if replicated else slice(start, start + local + (rank < extra))
        # A dropless route can leave a complete expert idle.
        return _Partition(tokens, {"router.weight": ..., **indices}, flatten=not replicated,
                          optional_gradients=frozenset(indices))

    def configure(name, adapter, communication, resources, config):
        if (name == "replicated_expert_parallel") != replicated:
            return f"{name} does not use the requested EP token distribution"
        kwargs = dict(num_experts=experts, top_k=top_k)
        if adapter in ("deep_ep", "flash_comm"):
            if config.bias or config.hidden_size % 128 or config.intermediate_size % 128:
                return f"{name} requires bias-free experts with widths divisible by 128"
            size = communication.group_spec.size
            if adapter == "flash_comm" and (rows < size or (
                    routing == "hot" and top_k <= experts - experts // size)):
                return "FlashComm requires nonempty source and destination ranks"
            resource = "buffer" if adapter == "deep_ep" else "kernels"
            if resources.get(resource) is None:
                return f"{name} requires caller-owned {resource}"
            kwargs[resource] = resources[resource]
            if adapter == "deep_ep":
                kwargs["max_tokens_per_rank"] = (rows + size - 1) // size
        return kwargs, ((communication, ("router.weight",)),)

    return parallel_inputs(axis="ep", partition=partition, configure=configure, **settings)


def _parallel_moe(activation):
    fused = activation == "swiglu"
    return ComponentComparison(
        name=f"parallel_moe_{activation}", workload=f"ffn.moe.parallel.{activation}",
        logical=f"ffn.moe.{activation}", reference="functional", inputs=_parallel_moe_inputs,
        backends=("nccl",) if fused else ("gloo", "nccl"), requires_buffer=fused,
        devices=("cuda",) if fused else ("cpu", "cuda"),
        defaults={"batch_size": 2, "sequence_length": 12, "hidden_size": 128 if fused else 64,
                  "intermediate_size": 256 if fused else 128, "num_experts": 12, "top_k": 2,
                  "bias": not fused, "mode": "training", "dtype": "bfloat16" if fused else "float32",
                  "replicated": False, "routing": "random"},
    )


_PARALLEL_GELU_MOE = _parallel_moe("gelu")
_PARALLEL_SWIGLU_MOE = _parallel_moe("swiglu")


def _flashinfer_moe(config: GPTConfig, implementation: str, num_experts: int, top_k: int,
                   *, quantized: bool = False) -> Any:
    """Declare ordinary expert parameters; a bound implementation owns fusion."""
    if type(num_experts) is not int or num_experts < 1:
        raise ValueError("num_experts must be a positive integer")
    if type(top_k) is not int or not 1 <= top_k <= num_experts:
        raise ValueError("top_k must be between one and num_experts")
    if config.bias:
        raise ValueError("FlashInfer low-precision MoE requires bias=False")
    if quantized and (config.hidden_size % 128 or config.intermediate_size % 128):
        raise ValueError("Prequantized MoE hidden and intermediate widths must be multiples of 128")
    import torch
    from torch import nn

    class FlashInferMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden_size, self.intermediate_size = config.hidden_size, config.intermediate_size
            self.num_experts, self.top_k = num_experts, top_k
            self.moe_backend = implementation
            self.router = nn.Linear(config.hidden_size, num_experts, bias=False,
                                    **({"dtype": torch.bfloat16} if quantized else {}))
            if not quantized:
                self.experts = nn.ModuleDict({str(index): swiglu_mlp(config) for index in range(num_experts)})
                return
            hidden, intermediate = config.hidden_size, config.intermediate_size
            fp8 = implementation == "flashinfer_fp8_moe"
            data_dtype = torch.float8_e4m3fn if fp8 else torch.uint8
            scale_dtype = torch.float32 if fp8 else torch.float8_e4m3fn
            shapes = ((num_experts, 2 * intermediate, hidden if fp8 else hidden // 2),
                      (num_experts, hidden, intermediate if fp8 else intermediate // 2),
                      (num_experts, 2 * intermediate // 128, hidden // 128) if fp8 else
                      (num_experts, 2 * intermediate, hidden // 16),
                      (num_experts, hidden // 128, intermediate // 128) if fp8 else
                      (num_experts, hidden, intermediate // 16))
            names = ("w13_weight", "w2_weight", "w13_scale", "w2_scale")
            for index, (name, shape) in enumerate(zip(names, shapes)):
                value = (torch.zeros(shape, dtype=data_dtype) if index < 2 else
                         torch.ones(shape, dtype=scale_dtype))
                self.register_parameter(name, nn.Parameter(value, requires_grad=False))
            if not fp8:
                self.w13_global_scale = nn.Parameter(torch.ones(num_experts, 2, dtype=torch.float32),
                                                      requires_grad=False)
                self.w2_global_scale = nn.Parameter(torch.ones(num_experts, dtype=torch.float32), requires_grad=False)
                names += ("w13_global_scale", "w2_global_scale")
            self.moe_quantized, self.moe_weight_names = True, names
            self.parameter_storage_dtypes = tuple((name, str(getattr(self, name).dtype).removeprefix("torch."))
                                                 for name in names)
            self.component_input_dtype = self.component_output_dtype = "bfloat16"
            self.component_weight_dtype = "float8_e4m3fn" if fp8 else "uint8"
            self.requires_grad_(False)

        def forward(self, hidden):
            if self.training or torch.is_grad_enabled() or torch.is_autocast_enabled(hidden.device.type):
                raise RuntimeError("Prepared MoE requires eval, disabled gradients and explicit precision")
            if hidden.ndim not in (2, 3) or hidden.shape[-1] != self.hidden_size:
                raise ValueError("MoE expects [tokens, hidden] or [batch, sequence, hidden]")
            flat = hidden.reshape(-1, self.hidden_size)
            selected, expert_ids = self.router(flat).float().topk(self.top_k, dim=-1)
            gates = selected.softmax(dim=-1)
            weights = (tuple(getattr(self, name) for name in self.moe_weight_names) if quantized else
                       tuple(getattr(expert, name).weight for expert in self.experts.values()
                             for name in ("gate", "up", "down")))
            return _get_component_kernel(self)(flat, expert_ids, gates, weights).reshape(hidden.shape)

    layout = (f"moe.{implementation}.quantized.direct.v1" if quantized else "moe.swiglu_experts.direct.v1")
    return declare_parameter_layout(FlashInferMoE(), layout)


def _bind_expert_weights(module, weights, stack, dtype, target, quantized):
    from ....backends.flashinfer_moe import FlashInferMoEBackend

    backend = FlashInferMoEBackend(module.moe_backend, module.hidden_size, module.intermediate_size,
                                  module.num_experts, module.top_k, dtype, target, quantized=quantized)
    stack.callback(backend.close)
    if quantized:
        slots = {"router.weight": weights["router.weight"]}
        # Preserve the [up, gate] order within each expert, including separate NVFP4 scales.
        for prefix, names in (("w13", ("up", "gate")), ("w2", ("down",))):
            matrices = [weights[f"experts.{i}.{name}.weight"] for i in range(module.num_experts) for name in names]
            for field, tensor in backend.prepare_weight_group(matrices).items():
                name = f"{prefix}_{field}"
                slots[name] = tensor.reshape_as(getattr(module, name))
        weights = slots
    return {id(module): backend}, weights


def _low_precision_moe_inputs(*, dtype, bias, **settings):
    from ..low_precision import _inputs

    if dtype != "bfloat16" or bias:
        raise ValueError("Prepared local MoE requires BF16 and bias=False")
    return _inputs(dtype=dtype, bias=bias, bind=_bind_expert_weights, require_alignment=True, **settings)


_SWIGLU_BENCHMARK = _moe_benchmark("swiglu", _swiglu_moe_inputs)
_LOW_PRECISION = low_precision_comparison(_SWIGLU_BENCHMARK, "moe_swiglu", inputs=_low_precision_moe_inputs, bias=False)


@register_component(
    "mlp", "flashinfer_fp8_moe", modes=("prefill", "decode"), backend="flashinfer",
    comparisons=(_LOW_PRECISION,),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",), dtypes=("bfloat16",),
    contracts=_matching_contracts("tierweave.ffn.flashinfer_fp8_moe", modes=("prefill", "decode"),
                                  dtypes=("bfloat16",), forward_guarantees={}, backward_guarantees={},
                                  native_graph_backends=("cuda_graph",)),
    parameter_schema="moe.router_global_swiglu_experts.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="moe.swiglu_experts.direct.v1",
    constraints=("Local inference only: no EP, backward, token dropping or auxiliary loss.",
                 "Selected-top-k softmax; bias-free SwiGLU experts with BF16 boundary tensors.",
                 "NVIDIA GPU; hidden and intermediate widths must be multiples of 128; prepared kernels required."),
)
def flashinfer_fp8_moe(config: GPTConfig, *, num_experts: int = 8, top_k: int = 2) -> Any:
    return _flashinfer_moe(config, "flashinfer_fp8_moe", num_experts, top_k)


@register_component(
    "mlp", "flashinfer_nvfp4_moe", modes=("prefill", "decode"), backend="flashinfer",
    comparisons=(_LOW_PRECISION,),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",), dtypes=("bfloat16",),
    contracts=_matching_contracts("tierweave.ffn.flashinfer_nvfp4_moe", modes=("prefill", "decode"),
                                  dtypes=("bfloat16",), forward_guarantees={}, backward_guarantees={},
                                  native_graph_backends=("cuda_graph",)),
    parameter_schema="moe.router_global_swiglu_experts.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="moe.swiglu_experts.direct.v1",
    constraints=("Local inference only: no EP, backward, token dropping or auxiliary loss.",
                 "Selected-top-k softmax; bias-free SwiGLU experts with BF16 boundary tensors.",
                 "NVIDIA GPU; hidden and intermediate widths must be multiples of 128; prepared kernels required."),
)
def flashinfer_nvfp4_moe(config: GPTConfig, *, num_experts: int = 8, top_k: int = 2) -> Any:
    return _flashinfer_moe(config, "flashinfer_nvfp4_moe", num_experts, top_k)


def _quantized_moe_contract(fp8: bool) -> tuple[ComponentContract, ...]:
    family = "fp8" if fp8 else "nvfp4"
    inputs = {"activation": "bfloat16", "weight": "float8_e4m3fn" if fp8 else "uint8",
              "weight_scale": "float32" if fp8 else "float8_e4m3fn", "router_weight": "bfloat16"}
    if not fp8:
        inputs["weight_global_scale"] = "float32"
    return (ComponentContract(f"{family}-bf16", ("prefill", "decode"),
                              AdapterComputePrecision(f"tierweave.ffn.{family}_quantized_moe.forward.v1",
                                                      inputs=inputs, outputs={"activation": "bfloat16"}),
                              native_graph_backends=("cuda_graph",)),)


@register_component(
    "mlp", "flashinfer_fp8_quantized_moe", modes=("prefill", "decode"), backend="flashinfer",
    comparisons=(_LOW_PRECISION,),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",), dtypes=("bfloat16",),
    contracts=_quantized_moe_contract(True), parameter_schema="moe.fp8_grouped_swiglu.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="moe.flashinfer_fp8_moe.quantized.direct.v1",
    constraints=("Local inference only; BF16 input/output/router, no EP, backward or bias.",
                 "Canonical row-major [up, gate] weights; E4M3 with FP32 128x128 block dequant scales.",
                 "NVIDIA GPU; hidden and intermediate widths must be multiples of 128; prepared kernels required."),
)
def flashinfer_fp8_quantized_moe(config: GPTConfig, *, num_experts: int = 8, top_k: int = 2) -> Any:
    return _flashinfer_moe(config, "flashinfer_fp8_moe", num_experts, top_k, quantized=True)


@register_component(
    "mlp", "flashinfer_nvfp4_quantized_moe", modes=("prefill", "decode"), backend="flashinfer",
    comparisons=(_LOW_PRECISION,),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",), dtypes=("bfloat16",),
    contracts=_quantized_moe_contract(False), parameter_schema="moe.nvfp4_grouped_swiglu.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="moe.flashinfer_nvfp4_moe.quantized.direct.v1",
    constraints=("Local inference only; BF16 input/output/router, no EP, backward or bias.",
                 "Canonical [up, gate] E2M1 codes packed low nibble first, linear E4M3 group-16 scales.",
                 "FP32 global dequant scales are [experts, 2] in [up, gate] order and [experts] for down.",
                 "NVIDIA GPU; hidden and intermediate widths must be multiples of 128; prepared kernels required."),
)
def flashinfer_nvfp4_quantized_moe(config: GPTConfig, *, num_experts: int = 8, top_k: int = 2) -> Any:
    return _flashinfer_moe(config, "flashinfer_nvfp4_moe", num_experts, top_k, quantized=True)


def _swiglu_parameter_layouts(
    config: GPTConfig, expert_ids: Any, *, permutation: tuple[int, ...] = (),
) -> tuple[ParameterPack, ...]:
    """Describe expert storage without allocating tensors or merging matrices."""
    expert_ids = tuple(expert_ids)
    count, hidden, intermediate = len(expert_ids), config.hidden_size, config.intermediate_size
    gate_up = tuple((f"experts.{index}.{name}.weight", (intermediate, hidden))
                    for index in expert_ids for name in ("gate", "up"))
    down = tuple((f"experts.{index}.down.weight", (hidden, intermediate)) for index in expert_ids)
    layouts = (
        ParameterPack.from_shapes("gate_up.weight", gate_up, (count, 2 * intermediate, hidden),
                                  permutation=permutation),
        ParameterPack.from_shapes("down.weight", down, (count, hidden, intermediate),
                                  permutation=permutation),
    )
    if config.bias:
        layouts += (
            ParameterPack.from_shapes("gate_up.bias", tuple(
                (f"experts.{index}.{name}.bias", (intermediate,))
                for index in expert_ids for name in ("gate", "up")), (count, 2 * intermediate)),
            ParameterPack.from_shapes("down.bias", tuple(
                (f"experts.{index}.down.bias", (hidden,)) for index in expert_ids), (count, hidden)),
        )
    return layouts


def _gelu_parameter_layouts(config: GPTConfig, expert_ids: Any) -> tuple[ParameterPack, ...]:
    """Describe ScatterMoE's transpose views over complete expert matrices."""
    expert_ids = tuple(expert_ids)
    layouts = []
    for name, output_width, input_width in (("up", config.intermediate_size, config.hidden_size),
                                            ("down", config.hidden_size, config.intermediate_size)):
        layouts.append(ParameterPack.from_shapes(f"{name}.weight", tuple(
            (f"experts.{index}.{name}.weight", (output_width, input_width)) for index in expert_ids),
            (len(expert_ids), output_width, input_width), permutation=(0, 2, 1)))
        if config.bias:
            layouts.append(ParameterPack.from_shapes(f"{name}.bias", tuple(
                (f"experts.{index}.{name}.bias", (output_width,)) for index in expert_ids),
                (len(expert_ids), output_width)))
    return tuple(layouts)


@register_component(
    "mlp", "expert_parallel", modes=("training", "prefill", "decode"), backend="torch",
    comparisons=(_PARALLEL_GELU_MOE,),
    dependencies=("torch",), devices=("cpu", "cuda"),
    dtypes=("float16", "bfloat16", "float32", "float64"),
    contracts=_matching_contracts(
        "tierweave.ffn.expert_parallel_gelu",
        forward_guarantees=lambda dtype: {"router_logits": "float32", "selected_softmax": "float32",
                                          "gates": dtype, "expert_arithmetic": "backend_defined",
                                          "router_matmul_arithmetic": "backend_defined"},
        backward_guarantees={"selected_softmax_operands": "float32", "arithmetic": "backend_defined"},
        communication=lambda dtype: (ComponentCommunication(
            implementation="tierweave.communication",
            operations=("all_gather", "all_to_all", "differentiable_all_to_all"),
            group="ep", adapter="native", backends=("gloo", "nccl"),
            forward_protocol="tierweave.parallel.forward.v1", backward_protocol="tierweave.parallel.backward.v1",
            forward=(_channel("shape_metadata", "int64"), _channel("token_counts", "int64"),
                     _channel("expert_indices", "int64"), _channel("dispatched_tokens", dtype),
                     _channel("expert_outputs", dtype)),
            backward=(_channel("expert_output_gradients", dtype), _channel("token_gradients", dtype)),
            constraints=("Native all-to-all token dispatch/combine; gates remain local.",
                         "Parameter replica reductions are caller-declared, outside this component."),
        ),),
        constraints=("Describes default GELU experts only; custom expert factories invalidate these contracts.",)),
    constraints=("Explicit GroupSpec, native process_group and num_experts required",
                 "Equal partition of complete experts; independent local tokens",
                 "Selected-top-k softmax gates; no auxiliary loss or token dropping",
                 "Parameter schema describes default GELU experts; custom factories may change it"),
    parameter_schema="moe.router_global_experts.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="moe.gelu_experts.direct.v1",
)
def build_expert_parallel_moe(
    config: GPTConfig, group: GroupSpec, process_group: Any, *, num_experts: int, top_k: int = 2,
    expert_factory: Callable[[GPTConfig], Any] | None = None,
    expert_signature: str | None = None,
    communication_implementations: Mapping[str, str] | None = None,
    communication_topology: str = "unknown",
) -> Any:
    """Build a dropless MoE over independent local token batches.

    group is the existing GroupSpec; process_group is its caller-owned native
    handle (an explicit None denotes initialized WORLD).
    Each rank owns an equal contiguous range of complete experts. Router weights
    are replicas; their gradients are local token contributions that the caller
    must SUM over its router replica group. Expert gradients already include all
    dispatched tokens and must only be reduced over copies of that same expert.
    Expert state-dict paths contain global IDs (``experts.3.up.weight``).

    Gates are softmax-normalized over selected top-k logits. With top_k=1 this
    normalized gate is one and has zero router gradient; there is no implicit
    auxiliary loss. Caller-owned initialization/checkpoint loading must ensure
    identical router replicas. Factories can supply existing library experts.
    A custom expert factory requires a common explicit expert_signature covering
    its implementation/recipe, because Python callable identity cannot certify
    that different participants execute compatible expert computation.
    Input Tensor shape/dtype validation is exchanged before dispatch. Supplying a
    non-Tensor or a device incompatible with the process group is a caller error.
    """
    return _build_expert_parallel_moe(
        config, group, process_group, num_experts=num_experts, top_k=top_k,
        expert_factory=expert_factory, expert_signature=expert_signature,
        communication_implementations=communication_implementations,
        communication_topology=communication_topology, token_layout="independent")


@register_component(
    "mlp", "replicated_expert_parallel", modes=("prefill", "decode"), backend="torch",
    comparisons=(_PARALLEL_GELU_MOE,),
    dependencies=("torch",), devices=("cpu", "cuda"),
    dtypes=("float16", "bfloat16", "float32", "float64"),
    contracts=_matching_contracts(
        "tierweave.ffn.replicated_expert_parallel_gelu", modes=("prefill", "decode"),
        forward_guarantees=lambda dtype: {"router_logits": "float32", "selected_softmax": "float32",
                                          "gates": dtype, "expert_arithmetic": "backend_defined",
                                          "router_matmul_arithmetic": "backend_defined"},
        backward_guarantees={},
        communication=lambda dtype: (ComponentCommunication(
            implementation="tierweave.communication", operations=("all_gather", "all_to_all"),
            group="ep", adapter="native", backends=("gloo", "nccl"),
            forward_protocol="tierweave.parallel.forward.v1",
            forward=(_channel("shape_metadata", "int64"), _channel("token_counts", "int64"),
                     _channel("expert_indices", "int64"), _channel("dispatched_tokens", dtype),
                     _channel("expert_outputs", dtype), _channel("replicated_outputs", dtype)),
            constraints=("Replicated token rows are assigned exactly once before dispatch; padded all-gather restores order.",
                         "Eval and disabled gradients; all ranks participate, including empty token owners."),
        ),)),
    constraints=("Explicit EP group and handle; equal contiguous complete-expert partitions.",
                 "Replicated inputs and router weights; eval and no_grad/inference_mode only.",
                 "Selected-top-k softmax, GELU experts, no token dropping."),
    parameter_schema="moe.router_global_experts.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="moe.gelu_experts.direct.v1",
)
def build_replicated_expert_parallel_moe(
    config: GPTConfig, group: GroupSpec, process_group: Any, *, num_experts: int, top_k: int = 2,
    communication_implementations: Mapping[str, str] | None = None,
    communication_topology: str = "unknown",
) -> Any:
    """Preserve replicated token boundaries while routing each token only once.

    Flattened rows are partitioned in contiguous rank order. Ranks with no local
    rows still serve their experts and participate in all communications. The
    final all-gather restores the complete input shape on every rank. This
    forward-only recipe composes with replicated-token TP on the same group.
    """
    return _build_expert_parallel_moe(
        config, group, process_group, num_experts=num_experts, top_k=top_k,
        expert_factory=None, expert_signature=None,
        communication_implementations=communication_implementations,
        communication_topology=communication_topology, token_layout="replicated")


def _build_expert_parallel_moe(
    config: GPTConfig, group: GroupSpec, process_group: Any, *, num_experts: int, top_k: int,
    expert_factory: Callable[[GPTConfig], Any] | None, expert_signature: str | None,
    communication_implementations: Mapping[str, str] | None, communication_topology: str,
    token_layout: str,
) -> Any:
    if not isinstance(config, GPTConfig) or not isinstance(group, GroupSpec):
        raise TypeError("Expected GPTConfig and GroupSpec")
    if type(num_experts) is not int or num_experts < 1 or num_experts % group.size:
        raise ValueError("num_experts must be positive and divisible by the expert-parallel group size")
    if type(top_k) is not int or not 1 <= top_k <= num_experts:
        raise ValueError("top_k must be between one and num_experts")
    if expert_factory is not None and not callable(expert_factory):
        raise TypeError("expert_factory must be callable")
    if expert_factory is None:
        if expert_signature is not None:
            raise ValueError("expert_signature is only used with a custom expert_factory")
        expert_signature = "torch.gelu_mlp.v1"
    elif (not isinstance(expert_signature, str) or not expert_signature
          or expert_signature.strip() != expert_signature):
        raise ValueError("Custom expert factories need a nonempty expert_signature")
    process_group = _validate_process_group(group, process_group)

    import torch
    from torch import nn
    import torch.distributed as dist

    replicated = token_layout == "replicated"
    communication = bind_communication(process_group, group_spec=group,
        operations=(("all_gather", "all_to_all") if replicated else
                    ("all_gather", "all_to_all", "differentiable_all_to_all")),
        implementations=communication_implementations, topology=communication_topology)

    factory = gelu_mlp if expert_factory is None else expert_factory
    local_count = num_experts // group.size
    rank = dist.get_rank(process_group)
    first_expert = rank * local_count

    class ExpertParallelMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = nn.Linear(config.hidden_size, num_experts, bias=False)
            experts = {}
            used = set()
            for index in range(first_expert, first_expert + local_count):
                expert = factory(config)
                if not isinstance(expert, nn.Module):
                    raise TypeError("expert_factory must return an nn.Module")
                identities = {id(child) for child in expert.modules()}
                if used & identities:
                    raise ValueError("Each expert factory call must return a fresh module")
                used.update(identities)
                experts[str(index)] = expert
            self.experts = nn.ModuleDict(experts)
            self.parallel_group = group
            self.parallel_process_group = process_group
            self.parallel_communication = communication
            if replicated:
                self.parallel_token_layout = "replicated"
                self.parallel_expert_rank = rank
                self.parallel_num_experts = num_experts
                self.parallel_expert_paths = tuple((index, f"experts.{index}")
                    for index in range(first_expert, first_expert + local_count))
            self.parallel_signature = (
                f"ep-moe.v1;hidden={config.hidden_size};intermediate={config.intermediate_size};"
                f"experts={num_experts};top_k={top_k};bias={config.bias};ranks={group.size};"
                f"expert={expert_signature!r};"
                f"input={'replicated-partitioned' if replicated else 'local-independent-tokens'};gates=selected-softmax;"
                "control=shape-dtype-all_gather;dispatch=all_to_all_single;"
                f"communication={communication.signature!r}"
            )

        def forward(self, hidden):
            if replicated and torch.is_inference_mode_enabled():
                # Process-group workers may update output tensors outside
                # InferenceMode, so collective buffers use normal allocations.
                with torch.inference_mode(False), torch.no_grad():
                    return self._forward(hidden)
            return self._forward(hidden)

        def _forward(self, hidden):
            if self.parallel_communication is not communication:
                raise RuntimeError("EP communication binding changed; rebuild the component")
            if not isinstance(hidden, torch.Tensor):
                raise TypeError("EP MoE input must be a Tensor")
            dtype_ids = {torch.float16: 1, torch.bfloat16: 2, torch.float32: 3, torch.float64: 4}
            fields = (
                int(hidden.ndim in (2, 3)), hidden.shape[-1] if hidden.ndim else -1,
                config.hidden_size, dtype_ids.get(hidden.dtype, 0), int(hidden.layout == torch.strided),
            )
            if replicated:
                fields += (int(not self.training and not torch.is_grad_enabled()), hidden.ndim,
                           hidden.shape[0] if hidden.ndim else -1,
                           hidden.shape[1] if hidden.ndim == 3 else -1)
            metadata = torch.tensor(fields, device=hidden.device, dtype=torch.long)
            gathered = [torch.empty_like(metadata) for _ in range(group.size)]
            communication.all_gather(gathered, metadata)
            layouts = [value.tolist() for value in gathered]
            if (any(not valid or width != configured or not dtype or not strided
                    for valid, width, configured, dtype, strided in (row[:5] for row in layouts))
                    or len({(row[1], row[2], row[3]) for row in layouts}) != 1):
                raise ValueError("EP MoE ranks need strided 2D/3D inputs with common hidden width and floating dtype")
            if replicated and (any(not row[5] for row in layouts)
                               or len({tuple(row[6:]) for row in layouts}) != 1):
                raise ValueError("Replicated EP requires matching input shapes, eval and disabled gradients on every rank")
            flat = hidden.reshape(-1, config.hidden_size)
            if replicated:
                total = flat.shape[0]
                capacity = max(1, (total + group.size - 1) // group.size)
                flat = flat[rank * capacity:min((rank + 1) * capacity, total)]
            selected, expert_ids = self.router(flat).float().topk(top_k, dim=-1)
            gates = selected.softmax(dim=-1).to(flat.dtype)
            token_ids = torch.arange(flat.shape[0], device=flat.device).repeat_interleave(top_k)
            expert_ids = expert_ids.reshape(-1)
            destinations = expert_ids // local_count
            order = destinations.argsort(stable=True)
            send_counts = torch.bincount(destinations, minlength=group.size)
            receive_counts = torch.empty_like(send_counts)
            communication.all_to_all_single(receive_counts, send_counts)
            # Native all_to_all_single uses host split vectors. Counts may vary
            # per rank and per call; reading them is an explicit control sync.
            send_splits = send_counts.tolist()
            receive_splits = receive_counts.tolist()
            received_ids = torch.empty(sum(receive_splits), device=flat.device, dtype=torch.long)
            communication.all_to_all_single(
                received_ids, expert_ids[order].contiguous(),
                output_split_sizes=receive_splits, input_split_sizes=send_splits,
            )
            # Even an empty local token batch must participate in backward.
            # Autograd collectives need a backward node even if this rank has
            # no input gradients or routed experts. A local temporary leaf
            # keeps that protocol alive without inventing parameter gradients.
            dispatched = flat[token_ids[order]]
            if torch.is_grad_enabled() and not dispatched.requires_grad:
                dispatched.requires_grad_()
            exchange = communication.all_to_all_single if replicated else communication.functional_all_to_all_single
            receive_buffer = flat.new_empty((sum(receive_splits), config.hidden_size))
            received = exchange(
                receive_buffer, dispatched,
                output_split_sizes=receive_splits, input_split_sizes=send_splits,
            )
            if replicated:
                received = receive_buffer
            computed = received * 0.0
            for index, expert in self.experts.items():
                rows = (received_ids == int(index)).nonzero(as_tuple=False).flatten()
                if rows.numel():
                    result = expert(received.index_select(0, rows))
                    if result.shape != (rows.numel(), config.hidden_size):
                        raise ValueError("An EP expert must preserve [tokens, hidden] shape")
                    computed = computed.index_copy(0, rows, result)
            return_buffer = flat.new_empty((sum(send_splits), config.hidden_size))
            returned = exchange(
                return_buffer, computed,
                output_split_sizes=send_splits, input_split_sizes=receive_splits,
            )
            if replicated:
                returned = return_buffer
            weighted = returned * gates.reshape(-1)[order, None]
            result = flat.new_zeros(flat.shape).index_add(0, token_ids[order], weighted)
            if replicated:
                padded = result.new_zeros((capacity, config.hidden_size))
                padded[:result.shape[0]].copy_(result)
                outputs = [torch.empty_like(padded) for _ in range(group.size)]
                communication.all_gather(outputs, padded)
                result = torch.cat(outputs, dim=0)[:total]
            return result.reshape(hidden.shape)

    module = ExpertParallelMoE()
    if expert_factory is not None:
        # Arbitrary custom experts need their own arithmetic/port declarations.
        module._tierweave_contracts_unknown = True
    return declare_parameter_layout(module, "moe.gelu_experts.direct.v1" if expert_factory is None else None)


@register_component(
    "mlp", "scattermoe", modes=("training", "prefill", "decode"), backend="scattermoe",
    operation=GELU_MOE_OPERATION, benchmark=_moe_benchmark("gelu", _gelu_moe_inputs),
    dependencies=("torch", "scattermoe>=0.3,<0.4"), devices=("cuda",),
    dtypes=("float16", "bfloat16", "float32"),
    contracts=_matching_contracts(
        "tierweave.ffn.scattermoe", dtypes=("float16", "bfloat16", "float32"),
        forward_guarantees=lambda dtype: {"router_logits": "float32", "selected_softmax": "float32",
                                          "gates": dtype, "expert_accumulation": "backend_defined",
                                          "router_matmul_arithmetic": "backend_defined"},
        backward_guarantees={"selected_softmax_operands": "float32", "expert_accumulation": "backend_defined",
                             "router_matmul_arithmetic": "backend_defined"}),
    constraints=("ScatterMoE 0.3 functional API; local experts without EP communication",
                 "Selected-top-k softmax gates; no auxiliary loss or token dropping",
                 "Complete 2D expert parameters; planned physical views or differentiable standalone packing",
                 "Plain local strided tensors; DTensor and other tensor subclasses unsupported",
                 "Input and all parameter dtypes/devices must match; CUDA autocast unsupported",
                 "First-order autograd; one backward per forward"),
    parameter_schema="moe.router_global_experts.v1",
    parameter_layout_kind="packed", parameter_layout_recipe="moe.gelu_expert_major.v1",
)
def build_scattermoe(config: GPTConfig, *, num_experts: int = 4, top_k: int = 2) -> Any:
    """Build a local GELU MoE using ScatterMoE's fused expert linear kernels.

    Select ``GPTComponents(mlp='scattermoe')`` or bind expert counts with a
    ``partial(build_scattermoe, num_experts=..., top_k=...)``. The router uses
    softmax over selected logits, matching the reference EP component; top_k=1
    therefore has zero router gradient. There is no implicit auxiliary loss.

    Parameter names and initialization match a single-rank reference EP MoE.
    Every expert matrix remains a complete optimizer unit. Planned functional
    execution supplies current physical parameter views without tensor packing.
    Standalone calls stack their current matrices for each forward; no weight
    cache outlives a functional binding.

    The optional API is ``scattermoe.parallel_experts`` from upstream 0.3.0
    (commit 2d15f319232892ce9389c437fc7c045dd9bc68d4). It supplies both input,
    weight and gate gradients. Its own TF32 policy applies to float32 GEMMs.
    The module holds no mutable buffers and performs no distributed operation.
    Inputs and weights must be ordinary local strided tensors on one device;
    DTensor and other tensor subclasses cannot introduce implicit collectives.
    """
    if not isinstance(config, GPTConfig):
        raise TypeError("Expected GPTConfig")
    if type(num_experts) is not int or num_experts < 1:
        raise ValueError("num_experts must be a positive integer")
    if type(top_k) is not int or not 1 <= top_k <= num_experts:
        raise ValueError("top_k must be between one and num_experts")

    import torch
    from torch import nn
    from torch.nn import functional as F

    try:
        from scattermoe.parallel_experts import flatten_sort_count, parallel_linear
    except ModuleNotFoundError as error:
        if error.name == "scattermoe":
            raise ImportError(
                "The scattermoe component requires optional dependency scattermoe "
                "with its 0.3 functional API; install it before selecting this component"
            ) from error
        raise

    class ScatterMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = nn.Linear(config.hidden_size, num_experts, bias=False)
            self.experts = nn.ModuleDict({str(index): gelu_mlp(config)
                                          for index in range(num_experts)})

        def parameter_layouts(self):
            if not hasattr(self, "_parameter_layouts_cache"):
                self._parameter_layouts_cache = _gelu_parameter_layouts(config, self.experts)
            return self._parameter_layouts_cache

        def forward(self, hidden):
            if type(hidden) not in (torch.Tensor, nn.Parameter):
                raise TypeError("ScatterMoE input must be a plain local Tensor or Parameter")
            if hidden.layout != torch.strided:
                raise ValueError("ScatterMoE input must use strided layout")
            if hidden.ndim not in (2, 3) or hidden.shape[-1] != config.hidden_size:
                raise ValueError("ScatterMoE expects [tokens, hidden] or [batch, sequence, hidden]")
            if not hidden.is_cuda or hidden.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise ValueError("ScatterMoE requires CUDA float16, bfloat16 or float32 input")
            if torch.is_autocast_enabled("cuda"):
                raise ValueError("ScatterMoE requires explicit matching dtypes, without CUDA autocast")
            for name, parameter in _named_parameter_checks(self):
                if type(parameter) not in (torch.Tensor, nn.Parameter):
                    raise TypeError(f"ScatterMoE parameter {name} must be a plain local Tensor or Parameter")
                if parameter.layout != torch.strided:
                    raise ValueError(f"ScatterMoE parameter {name} must use strided layout")
                if parameter.dtype != hidden.dtype:
                    raise ValueError(f"ScatterMoE input and parameter dtypes must match: {name}")
                if parameter.device != hidden.device:
                    raise ValueError(f"ScatterMoE input and parameter devices must match: {name}")
            flat = hidden.reshape(-1, config.hidden_size)
            if not flat.shape[0]:
                # Avoid zero-grid Triton launches while retaining zero gradients
                # for every optimizer unit and the empty input.
                anchor = sum(parameter.reshape(-1)[0] * 0 for parameter in _parameter_check_values(self))
                return (flat + anchor).reshape(hidden.shape)
            selected, expert_ids = self.router(flat).float().topk(top_k, dim=-1)
            gates = selected.softmax(dim=-1).to(flat.dtype)
            sorted_ids, scattered_ids, offsets = flatten_sort_count(expert_ids, num_experts)

            def project(inputs, name, fan_out, **options):
                weights = get_parameter_view(self, f"{name}.weight")
                if weights is None:
                    weights = torch.stack([getattr(expert, name).weight
                                           for expert in self.experts.values()]).transpose(1, 2)
                biases = get_parameter_view(self, f"{name}.bias") if config.bias else None
                if config.bias and biases is None:
                    biases = torch.stack([getattr(expert, name).bias for expert in self.experts.values()])
                return parallel_linear(inputs, weights, fan_out, sorted_ids, scattered_ids,
                                       offsets, expert_biases=biases, **options)

            activated = F.gelu(project(flat, "up", top_k, grouped_out=True))
            result = project(activated, "down", 1, grouped_in=True, gates=gates)
            return result.reshape(hidden.shape)

    module = ScatterMoE()
    return declare_parameter_layout(module, "moe.gelu_expert_major.v1", packs=module.parameter_layouts())


@register_component(
    "mlp", "sonicmoe", modes=("training", "prefill", "decode"), backend="sonicmoe",
    operation=SWIGLU_MOE_OPERATION, benchmark=_SWIGLU_BENCHMARK,
    dependencies=("torch", "sonic-moe>=0.1.2,<0.2"), devices=("cuda",),
    dtypes=("float16", "bfloat16"),
    contracts=_matching_contracts(
        "tierweave.ffn.sonicmoe", dtypes=("float16", "bfloat16"),
        forward_guarantees={"gate_arithmetic": "float32", "kernel_accumulation": "backend_defined"},
        backward_guarantees={"kernel_accumulation": "backend_defined"}),
    constraints=("SonicMoE public moe_TC_softmax_topk_layer API; SwiGLU experts only",
                 "NVIDIA GPU; hidden and intermediate widths divisible by 16",
                 "Local experts without EP communication, auxiliary loss or token dropping",
                 "Selected-top-k softmax; FP32 gate arithmetic follows the upstream kernel",
                 "Complete gate/up/down matrices; planned physical views or differentiable standalone packing",
                 "Plain local strided input/parameters on the current CUDA device with matching dtypes",
                 "CUDA autocast and torch.compile unsupported; first-order autograd only",
                 "No cache required: prefill/decode describe token-local computation, not an inference engine"),
    parameter_schema="moe.router_global_swiglu_experts.v1",
    parameter_layout_kind="packed", parameter_layout_recipe="moe.swiglu_expert_major.v1",
)
def build_sonicmoe(config: GPTConfig, *, num_experts: int = 4, top_k: int = 2) -> Any:
    """Build complete local SwiGLU experts around SonicMoE's public autograd API.

    The reviewed API is ``sonicmoe.functional.moe_TC_softmax_topk_layer`` at
    upstream release 0.1.2 (bf7e7a36f08a7128c2c03895b8e3681eb52a8102).
    That release supports gated activations, not the reference's ungated GELU.
    Parameters and initialization instead match reference EP constructed with
    ``expert_factory=swiglu_mlp``. Kernel FP32 gates/reductions can round
    differently; this is mathematical equivalence, not bitwise equality.

    Gate/up/down weights remain separate complete matrices for optimizers.
    Planned functional calls receive autograd-connected physical expert views.
    Standalone calls pack current bindings; no tensor cache or captured stream
    can outlive a weight lease or parameter version.
    Optional imports occur only when this factory is explicitly constructed.
    Installing its compatible Python/PyTorch/CUDA dependencies is the caller's
    responsibility; this function never installs dependencies or selects a
    replacement backend. The upstream library owns its kernel compile caches.
    """
    if not isinstance(config, GPTConfig):
        raise TypeError("Expected GPTConfig")
    if type(num_experts) is not int or not 1 <= num_experts <= 32768:
        raise ValueError("SonicMoE num_experts must be between one and 32768")
    if type(top_k) is not int or not 1 <= top_k <= num_experts:
        raise ValueError("top_k must be between one and num_experts")
    if config.hidden_size % 16 or config.intermediate_size % 16:
        raise ValueError("SonicMoE hidden and intermediate widths must be divisible by 16")

    import torch
    from torch import nn

    try:
        from sonicmoe.functional import moe_TC_softmax_topk_layer
    except ModuleNotFoundError as error:
        if error.name == "sonicmoe":
            raise ImportError(
                "The sonicmoe component requires optional dependency sonic-moe>=0.1.2,<0.2 "
                "with its public autograd API; install a compatible CUDA build before selecting it"
            ) from error
        raise

    class SonicMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = nn.Linear(config.hidden_size, num_experts, bias=False)
            self.experts = nn.ModuleDict({str(index): swiglu_mlp(config)
                                          for index in range(num_experts)})

        def parameter_layouts(self):
            if not hasattr(self, "_parameter_layouts_cache"):
                self._parameter_layouts_cache = _swiglu_parameter_layouts(config, self.experts, permutation=(1, 2, 0))
            return self._parameter_layouts_cache

        def forward(self, hidden):
            if type(hidden) not in (torch.Tensor, nn.Parameter):
                raise TypeError("SonicMoE input must be a plain local Tensor or Parameter")
            if hidden.layout != torch.strided:
                raise ValueError("SonicMoE input must use strided layout")
            if hidden.ndim not in (2, 3) or hidden.shape[-1] != config.hidden_size:
                raise ValueError("SonicMoE expects [tokens, hidden] or [batch, sequence, hidden]")
            if not hidden.is_cuda or torch.version.hip is not None:
                raise ValueError("SonicMoE requires NVIDIA CUDA tensors")
            if hidden.dtype not in (torch.float16, torch.bfloat16):
                raise ValueError("SonicMoE requires float16 or bfloat16 input")
            if torch.cuda.get_device_capability(hidden.device) not in ((9, 0), (10, 0)):
                raise ValueError("SonicMoE currently supports compatible NVIDIA GPUs")
            if hidden.device.index != torch.cuda.current_device():
                raise ValueError("SonicMoE input must use the current CUDA device")
            if torch.is_autocast_enabled("cuda"):
                raise ValueError("SonicMoE requires explicit matching dtypes, without CUDA autocast")
            if torch.compiler.is_compiling():
                raise ValueError("SonicMoE adapter does not support torch.compile")
            for name, parameter in _named_parameter_checks(self):
                if type(parameter) not in (torch.Tensor, nn.Parameter):
                    raise TypeError(f"SonicMoE parameter {name} must be a plain local Tensor or Parameter")
                if parameter.layout != torch.strided:
                    raise ValueError(f"SonicMoE parameter {name} must use strided layout")
                if parameter.dtype != hidden.dtype:
                    raise ValueError(f"SonicMoE input and parameter dtypes must match: {name}")
                if parameter.device != hidden.device:
                    raise ValueError(f"SonicMoE input and parameter devices must match: {name}")
            flat = hidden.reshape(-1, config.hidden_size).contiguous()
            if flat.shape[0] * top_k >= 2 ** 31:
                raise ValueError("SonicMoE routed token count exceeds int32 metadata capacity")
            if not flat.shape[0]:
                anchor = sum(parameter.reshape(-1)[0] * 0 for parameter in _parameter_check_values(self))
                return (flat + anchor).reshape(hidden.shape)

            experts = self.experts.values()
            # Upstream concatenated layout: [gate rows, up rows] per expert.
            # The trailing expert axis is a view over contiguous [E, rows, H].
            w1 = get_parameter_view(self, "gate_up.weight")
            if w1 is None:
                w1 = torch.stack([torch.cat((expert.gate.weight, expert.up.weight), dim=0)
                                  for expert in experts]).permute(1, 2, 0)
            w2 = get_parameter_view(self, "down.weight")
            if w2 is None:
                w2 = torch.stack([expert.down.weight for expert in experts]).permute(1, 2, 0)
            b1 = get_parameter_view(self, "gate_up.bias") if config.bias else None
            if config.bias and b1 is None:
                b1 = torch.stack([torch.cat((expert.gate.bias, expert.up.bias)) for expert in experts])
            b2 = get_parameter_view(self, "down.bias") if config.bias else None
            if config.bias and b2 is None:
                b2 = torch.stack([expert.down.bias for expert in experts])
            output, _, _ = moe_TC_softmax_topk_layer(
                flat, self.router.weight.contiguous(), w1, b1, w2, b2, top_k,
                torch.cuda.current_stream(hidden.device).cuda_stream,
                activation_type="swiglu", is_inference_mode_enabled=not torch.is_grad_enabled(),
                is_softmax_over_topk=True, norm_topk_probs=False, concat_layout=True,
            )
            return output.reshape(hidden.shape)

    module = SonicMoE()
    return declare_parameter_layout(module, "moe.swiglu_expert_major.v1", packs=module.parameter_layouts())


__all__ = ("build_local_moe", "build_expert_parallel_moe", "build_scattermoe", "build_sonicmoe",
           "build_deep_ep_deepgemm_moe", "build_flash_comm_moe", "flashinfer_fp8_moe", "flashinfer_nvfp4_moe",
           "flashinfer_fp8_quantized_moe", "flashinfer_nvfp4_quantized_moe", "moe_macs")


@register_component(
    "mlp", "deep_ep_deepgemm", modes=("training", "prefill", "decode"),
    comparisons=(_PARALLEL_SWIGLU_MOE,),
    backend="deep_ep+deep_gemm", dependencies=("torch>=2.10", "deep-ep", "deep-gemm"),
    devices=("cuda",), dtypes=("bfloat16",),
    contracts=_matching_contracts(
        "tierweave.ffn.deep_ep_deepgemm", dtypes=("bfloat16",),
        forward_guarantees={"router_logits": "float32", "selected_softmax": "float32",
                            "dispatched_gates": "float32", "expert_weighting": "bfloat16",
                            "grouped_gemm_accumulation": "backend_defined",
                            "route_index": "backend_defined", "router_matmul_arithmetic": "backend_defined"},
        backward_guarantees={"grouped_input_gradient_accumulation": "backend_defined",
                             "weight_gradient_operands": "float32", "weight_gradient_temporary": "float32",
                             "matmul_arithmetic": "backend_defined", "gate_gradient": "float32"},
        communication=lambda dtype: (ComponentCommunication(
            implementation="deep_ep", operations=("all_gather", "dispatch", "combine"),
            group="ep", adapter="deep_ep", backends=("nccl",),
            forward_protocol="tierweave.deep_ep.forward.v1", backward_protocol="tierweave.deep_ep.backward.v1",
            forward=(_channel("validity", "int32"), _channel("dispatched_tokens", dtype),
                     _channel("expert_outputs", dtype), _channel("gates", "float32")),
            backward=(_channel("expert_output_gradients", dtype), _channel("token_gradients", dtype),
                      _channel("gate_gradients", "float32")),
            constraints=("Caller-owned EPBuffer; expanded aligned dispatch/combine joined to the current stream.",
                         "Route-index dtype is the installed DeepEP topk_idx_t alias; opaque control metadata is backend-defined.",
                         "Parameter replica reductions are caller-declared, outside this component."),
        ),),
        constraints=("Grouped BF16 kernel accumulation is backend-defined; FP32 weight-gradient operands retain PyTorch matmul policy.",)),
    parameter_schema="moe.router_global_swiglu_experts.v1",
    parameter_layout_kind="packed", parameter_layout_recipe="moe.swiglu_expert_major.v1",
    constraints=("DeepEP V2.6 EPBuffer and DeepGEMM 2.9.4 grouped BF16 API; see dependency pins in docs",
                 "Explicit NCCL group, caller-owned EPBuffer and positive token capacity",
                 "NVIDIA GPU; hidden/intermediate widths divisible by 128; bias=False",
                 "Selected-top-k softmax; complete bias-free SwiGLU experts; no token dropping",
                 "BF16 forward/input gradients via DeepGEMM; weight gradients via per-expert FP32 torch matmul",
                 "Current-stream joined dispatch/combine; dedicated deep_ep training adapter required",
                 "First-order, one backward per forward; no autocast, torch.compile, FP8, CPU or DTensor",
                 "No concurrent calls sharing a buffer; caller owns its external memory reservation"),
)
def build_deep_ep_deepgemm_moe(
    config: GPTConfig, group: GroupSpec, process_group: Any, *, buffer: Any,
    num_experts: int, max_tokens_per_rank: int, top_k: int = 2,
    routing_implementations: Mapping[str, str] | None = None,
) -> Any:
    """DeepEP expanded dispatch/combine around DeepGEMM BF16 SwiGLU experts.

    The caller creates an EPBuffer collectively, sizes it for these dimensions
    and owns its teardown after all invocations have drained. This factory never
    allocates a communication context. All ranks use the same recipe/capacity.
    Router replicas require SUM gradient reduction; only replicas of the same
    global expert may reduce expert gradients. No auxiliary loss is added.

    Weights stay as complete gate/up/down matrices. Packing is differentiable
    and repeated on every forward, including recomputation. DG's out-parameter
    kernels are wrapped in first-order autograd, not treated as an upstream
    autograd API. Quantized GEMMs are deliberately a different precision recipe.
    """
    if not isinstance(config, GPTConfig) or not isinstance(group, GroupSpec):
        raise TypeError("Expected GPTConfig and GroupSpec")
    if type(num_experts) is not int or num_experts < 1 or num_experts % group.size:
        raise ValueError("num_experts must be positive and divisible by group size")
    if type(top_k) is not int or not 1 <= top_k <= num_experts:
        raise ValueError("top_k must be between one and num_experts")
    if type(max_tokens_per_rank) is not int or max_tokens_per_rank < 1:
        raise ValueError("max_tokens_per_rank must be positive")
    if config.bias or config.hidden_size % 128 or config.intermediate_size % 128:
        raise ValueError("deep_ep_deepgemm requires bias=False and widths divisible by 128")
    import torch
    from torch import nn
    import torch.distributed as dist
    from torch.nn import functional as F
    from .dense import swiglu_mlp
    from ....backends.deep_gemm import DeepGEMMGroupedLinear

    process_group = _validate_process_group(group, process_group)
    if dist.get_backend(process_group) != "nccl":
        raise ValueError("deep_ep_deepgemm requires NCCL")
    try:
        import deep_ep
    except ImportError as error:
        raise ImportError("Install the reviewed external DeepEP V2.6 build; "
                          "see docs/component_backends.md") from error
    if not hasattr(deep_ep, "EPBuffer") or not isinstance(buffer, deep_ep.EPBuffer):
        raise TypeError("buffer must be a caller-owned DeepEP V2.6 EPBuffer")
    if buffer.group is not process_group or getattr(buffer, "runtime", None) is None:
        raise ValueError("EPBuffer must be live and bound to the supplied process group")
    grouped_linear = DeepGEMMGroupedLinear(device="cuda")
    device, alignment = grouped_linear.device, grouped_linear.alignment
    minimum = buffer.get_buffer_size_hint(
        process_group, max_tokens_per_rank, config.hidden_size, num_topk=top_k,
        use_fp8_dispatch=False, allow_hybrid_mode=buffer.allow_hybrid_mode,
        allow_multiple_reduction=buffer.allow_multiple_reduction,
    )
    if buffer.num_bytes < minimum:
        raise ValueError("EPBuffer capacity is smaller than the configured BF16 routing requirement")
    local_count = num_experts // group.size
    first_expert = dist.get_rank(process_group) * local_count
    runtime = buffer.runtime
    from .....communication.collectives.moe_routing import bind_deep_ep

    routing = bind_deep_ep(buffer, group_spec=group, num_experts=num_experts,
        max_tokens_per_rank=max_tokens_per_rank, expert_alignment=alignment,
        implementations=routing_implementations)
    communication = bind_communication(process_group, group_spec=group, operations=("all_gather",))

    class DeepEPDeepGEMMMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = nn.Linear(config.hidden_size, num_experts, bias=False)
            self.experts = nn.ModuleDict({str(i): swiglu_mlp(config)
                                         for i in range(first_expert, first_expert + local_count)})
            self.parallel_group = group
            self.parallel_process_group = process_group
            self.parallel_adapter = "deep_ep"
            self.parallel_buffer = buffer
            self.parallel_communication = communication
            self.parallel_routing = routing
            self.parallel_signature = (
                f"deep-ep-v2.6-deepgemm-bf16.v1;hidden={config.hidden_size};"
                f"intermediate={config.intermediate_size};experts={num_experts};top_k={top_k};"
                f"capacity={max_tokens_per_rank};alignment={alignment};ranks={group.size};"
                "swiglu;bias=False;selected-softmax;sync-expand;wgrad=torch-fp32;"
                f"communication={communication.signature!r};routing={routing.signature!r}"
            )

        def parameter_layouts(self):
            if not hasattr(self, "_parameter_layouts_cache"):
                self._parameter_layouts_cache = _swiglu_parameter_layouts(config, self.experts)
            return self._parameter_layouts_cache

        def forward(self, hidden):
            if self.parallel_communication is not communication or self.parallel_routing is not routing:
                raise RuntimeError("DeepEP communication binding changed; rebuild the component")
            if (self.parallel_buffer is not buffer or buffer.runtime is not runtime
                    or buffer.group is not process_group):
                raise RuntimeError("DeepEP buffer binding changed or was destroyed")
            grouped_linear.check_alignment()
            valid = True
            try:
                grouped_linear.validate_inputs(hidden, _parameter_check_values(self), config.hidden_size)
                valid = hidden.numel() // config.hidden_size <= max_tokens_per_rank
            except (TypeError, ValueError):
                valid = False
            # No peer may enter dispatch while another rejects its local input.
            metadata = torch.tensor([int(valid)], device=device, dtype=torch.int32)
            checks = [torch.empty_like(metadata) for _ in range(group.size)]
            communication.all_gather(checks, metadata)
            if any(not item.item() for item in checks):
                raise ValueError("DeepEP ranks need matching BF16 CUDA inputs/parameters without autocast or "
                                 "torch.compile; Token count must not exceed max_tokens_per_rank")
            flat = hidden.reshape(-1, config.hidden_size).contiguous()
            selected, ids = self.router(flat).float().topk(top_k, dim=-1)
            gates = selected.softmax(dim=-1)
            received, weights, handle = routing.dispatch(flat, ids.to(deep_ep.topk_idx_t), gates)
            # Expanded psum stores aligned-start + actual-count for each expert.
            # Its differences are NOT the unpadded expert counts.
            ends = handle.psum_num_recv_tokens_per_expert
            padded_ends = ((ends + alignment - 1) // alignment) * alignment
            rows = torch.arange(received.shape[0], device=received.device)
            owner = torch.bucketize(rows, padded_ends, right=True).clamp_max(local_count - 1)
            layout = torch.where(rows < ends[owner], owner, -1).to(torch.int32).contiguous()
            weights = weights.masked_fill(layout < 0, 0).to(received.dtype)
            gate_up = get_parameter_view(self, "gate_up.weight")
            if gate_up is None:
                gate_up = torch.stack([torch.cat((e.gate.weight, e.up.weight), dim=0)
                                       for e in self.experts.values()])
            down = get_parameter_view(self, "down.weight")
            if down is None:
                down = torch.stack([e.down.weight for e in self.experts.values()])
            projected = grouped_linear(received, gate_up, layout)
            gate, up = projected.chunk(2, dim=-1)
            activated = F.silu(gate) * up
            computed = grouped_linear(activated, down, layout)
            return routing.combine((computed * weights[:, None]).contiguous(), handle).reshape(hidden.shape)

    module = DeepEPDeepGEMMMoE()
    return declare_parameter_layout(module, "moe.swiglu_expert_major.v1", packs=module.parameter_layouts())


def _flash_comm_reference_replay(
    hidden: Any, indices: Any, gates: Any, w1: Any, w2: Any,
    process_group: Any, group_size: int, first_expert: int, *, communication: Any = None,
) -> Any:
    """Differentiable native EP replay for the FlashComm backward only."""
    import torch
    from torch.nn import functional as F

    if communication is None:
        communication = bind_communication(process_group,
            operations=("all_to_all", "differentiable_all_to_all"))
    local_count = w1.shape[0]
    token_ids = torch.arange(hidden.shape[0], device=hidden.device).repeat_interleave(indices.shape[1])
    expert_ids = indices.reshape(-1)
    destinations = expert_ids // local_count
    order = destinations.argsort(stable=True)
    send_counts = torch.bincount(destinations, minlength=group_size)
    receive_counts = torch.empty_like(send_counts)
    communication.all_to_all_single(receive_counts, send_counts)
    send_splits, receive_splits = send_counts.tolist(), receive_counts.tolist()
    received_ids = torch.empty(sum(receive_splits), dtype=torch.long, device=hidden.device)
    communication.all_to_all_single(received_ids, expert_ids[order].contiguous(),
                                   output_split_sizes=receive_splits, input_split_sizes=send_splits)
    received = communication.functional_all_to_all_single(
        hidden.new_empty((sum(receive_splits), hidden.shape[1])), hidden[token_ids[order]].contiguous(),
        output_split_sizes=receive_splits, input_split_sizes=send_splits,
    )
    received_gates = communication.functional_all_to_all_single(
        gates.new_empty((sum(receive_splits), 1)), gates.reshape(-1)[order, None].contiguous(),
        output_split_sizes=receive_splits, input_split_sizes=send_splits,
    )
    # Keep both transport adjoints and all complete matrices in the graph even
    # when this rank receives no tokens or has unused experts.
    computed = (received * 0 + received_gates.to(received.dtype) * 0
                + (w1.reshape(-1)[0] + w2.reshape(-1)[0]) * 0)
    for index in range(local_count):
        rows = (received_ids == first_expert + index).nonzero(as_tuple=False).flatten()
        if rows.numel():
            gate, up = F.linear(received.index_select(0, rows), w1[index]).chunk(2, -1)
            weighted = (F.silu(gate).float() * up.float()
                        * received_gates.index_select(0, rows)).to(received.dtype)
            computed = computed.index_copy(0, rows, F.linear(weighted, w2[index]))
    returned = communication.functional_all_to_all_single(
        hidden.new_empty((sum(send_splits), hidden.shape[1])), computed,
        output_split_sizes=send_splits, input_split_sizes=receive_splits,
    )
    return hidden.new_zeros(hidden.shape).index_add(0, token_ids[order], returned)


@register_component(
    "mlp", "flash_comm", modes=("training", "prefill", "decode"), backend="flash_comm",
    comparisons=(_PARALLEL_SWIGLU_MOE,),
    dependencies=("torch", "flash-comm"), devices=("cuda",), dtypes=("bfloat16",),
    contracts=_matching_contracts(
        "tierweave.ffn.flash_comm", dtypes=("bfloat16",),
        forward_guarantees={"router_logits": "float32", "selected_softmax": "float32", "gates": "float32",
                            "silu_output": "bfloat16", "weighted_activation_temporary": "float32",
                            "grouped_gemm_accumulation": "backend_defined", "router_matmul_arithmetic": "backend_defined"},
        backward_guarantees={"replay_gates": "float32", "replay_weighted_activation_temporary": "float32",
                             "matmul_arithmetic": "backend_defined"},
        communication=lambda dtype: (ComponentCommunication(
            implementation="flash_comm.ep_overlap", opaque=True,
            operations=("dispatch_group_gemm", "group_gemm_combine", "native_ep_replay"),
            group="ep", adapter="flash_comm", backends=("nccl",),
            forward_protocol="tierweave.flash_comm.forward.v1", backward_protocol="tierweave.flash_comm.backward.v1",
            forward=(_channel("validity", "int32"), _channel("global_expert_counts", "int64", reduction="sum"),
                     _channel("expert_indices", "int32"), _channel("dispatched_tokens", dtype),
                     _channel("expert_outputs", dtype), _channel("gates", "float32")),
            backward=(_channel("replay_token_counts", "int64"), _channel("replay_expert_indices", "int64"),
                      _channel("replay_tokens", dtype), _channel("replay_expert_outputs", dtype),
                      _channel("replay_gates", "float32"), _channel("expert_output_gradients", dtype),
                      _channel("token_gradients", dtype), _channel("gate_gradients", "float32")),
            constraints=("Caller-owned EPOverlapKernels; fused forward, native all-to-all/PyTorch replay backward.",
                         "Forward route indices are converted by FlashComm to int32; backward replay uses int64 indices.",
                         "Parameter replica reductions are caller-declared, outside this component."),
        ),)),
    parameter_schema="moe.router_global_swiglu_experts.v1",
    parameter_layout_kind="packed", parameter_layout_recipe="moe.swiglu_expert_major.v1",
    constraints=("Reviewed FlashComm EPOverlapKernels API; see source pin and build requirements in docs",
                 "Explicit single-node NCCL group and caller-owned live EPOverlapKernels",
                 "NVIDIA GPU, BF16 complete SwiGLU experts, bias=False; widths divisible by 128",
                 "At most 1024 experts; int32 route metadata; CPU-polled dynamic receive counts only",
                 "Every rank must supply tokens and receive at least one routed token; empty experts are allowed",
                 "Selected-top-k softmax; FP32 gates; no auxiliary loss or token dropping",
                 "Fused dispatch/FC1 and FC2/combine forward; native all-to-all/PyTorch replay backward",
                 "Dedicated flash_comm training adapter; current-stream completion; no concurrent shared context use",
                 "Plain local strided matching tensors; no autocast, torch.compile or higher-order gradients"),
)
def build_flash_comm_moe(
    config: GPTConfig, group: GroupSpec, process_group: Any, *, kernels: Any,
    num_experts: int, top_k: int = 2,
) -> Any:
    """Use FlashComm's forward kernels with an explicit native autograd replay.

    Reviewed upstream: ByteDance-Seed/Triton-distributed commit
    5faca681ba50fd6ac5fc7e99db6b885cdd0add2b, FlashComm/python/flash_comm/ep_overlap.
    ``dispatch_group_gemm`` and ``group_gemm_combine`` have no upstream autograd
    contract. This wrapper supplies a first-order backward using native
    all-to-all and PyTorch expert replay; it does not claim a fused backward.
    Bias-free linearity permits weighting the SwiGLU activation before FC2.
    Its casting/reduction order can differ from another mathematically equal
    backend. Router replicas still need SUM-reduced gradients.

    The caller creates and finalizes EPOverlapKernels collectively. Construction
    here only validates that borrowed context; it never allocates one or installs
    a dependency. No context layout is retained for backward, and each forward
    packs the current complete expert parameters. Calls sharing a context must
    be ordered on the current stream through the dedicated training adapter.
    Empty source ranks and empty destination ranks are collectively rejected
    before fused execution because the reviewed kernels require nonzero launch
    and TMA extents. Individual experts may receive no tokens.
    """
    if not isinstance(config, GPTConfig) or not isinstance(group, GroupSpec):
        raise TypeError("Expected GPTConfig and GroupSpec")
    if type(num_experts) is not int or not 1 <= num_experts <= 1024 or num_experts % group.size:
        raise ValueError("flash_comm num_experts must be in 1..1024 and divisible by group size")
    if type(top_k) is not int or not 1 <= top_k <= num_experts:
        raise ValueError("top_k must be between one and num_experts")
    if config.bias or config.hidden_size % 128 or config.intermediate_size % 128:
        raise ValueError("flash_comm requires bias=False and widths divisible by 128")

    import torch
    from torch import nn
    import torch.distributed as dist
    from torch.nn import functional as F
    from torch.autograd.function import once_differentiable

    process_group = _validate_process_group(group, process_group)
    if dist.get_backend(process_group) != "nccl":
        raise ValueError("flash_comm requires an explicit NCCL process group")
    try:
        from flash_comm.ep_overlap import EPOverlapKernels
    except ImportError as error:
        raise ImportError("Install the reviewed external FlashComm EPOverlapKernels build; "
                          "see docs/component_backends.md") from error
    if not isinstance(kernels, EPOverlapKernels):
        raise TypeError("kernels must be a caller-owned FlashComm EPOverlapKernels")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((9, 0), (10, 0)):
        raise ValueError("flash_comm requires a supported CUDA-capable NVIDIA GPU")
    device_index = torch.cuda.current_device()
    control_device = torch.device("cuda", device_index)
    rank = dist.get_rank(process_group)
    local_count, first_expert = num_experts // group.size, rank * (num_experts // group.size)

    def context_signature():
        if getattr(kernels, "_finalized", False) or kernels.ep_group is not process_group:
            raise ValueError("FlashComm context must be live and use the supplied process group")
        cfg = kernels.config
        expected = (config.hidden_size, top_k, num_experts, group.size, group.size, 1, rank,
                    torch.bfloat16, torch.float32, torch.int32)
        actual = (cfg.hidden, cfg.topk, cfg.num_experts, cfg.world_size, cfg.local_world_size,
                  cfg.nnodes, cfg.rank, cfg.token_dtype, cfg.weight_dtype, cfg.offset_dtype)
        if actual != expected or type(cfg.max_m) is not int or cfg.max_m < 1:
            raise ValueError("FlashComm context must match the single-node BF16 model/group and token capacity")
        tile = EPOverlapKernels.cluster_tile_m
        if kernels.expert_alignment < tile or kernels.expert_alignment % tile:
            raise ValueError("FlashComm expert_alignment must be a multiple of cluster_tile_m")
        if type(kernels.num_worst_tokens) is not int or kernels.num_worst_tokens > 0:
            raise ValueError("FlashComm requires num_worst_tokens<=0 and CPU-polled receive counts")
        return (actual, cfg.max_m, kernels.expert_alignment, kernels.num_worst_tokens,
                kernels.check_num_worst_tokens, kernels.capacity_coeff)

    bound_context = context_signature()
    communication = bind_communication(process_group, group_spec=group,
        operations=("all_gather", "all_reduce", "all_to_all", "differentiable_all_to_all"))

    class FlashForward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, indices, gates, w1, w2):
            projected, received_gates, layout = kernels.dispatch_group_gemm(
                hidden, indices.to(torch.int32), w1.permute(1, 2, 0), None, topk_weights=gates,
            )
            # Both metadata and padding may be context-owned or uninitialized.
            # Consume them immediately; never use a numeric multiply to mask NaN.
            valid = layout.token_src_rank_topk_and_indices != -1
            gate, up = projected.chunk(2, -1)
            safe_gate = torch.where(valid[:, None], gate, torch.zeros_like(gate))
            safe_up = torch.where(valid[:, None], up, torch.zeros_like(up))
            safe_weights = torch.where(valid, received_gates, torch.zeros_like(received_gates))
            activated = (F.silu(safe_gate).float() * safe_up.float() * safe_weights[:, None])
            output, _ = kernels.group_gemm_combine(
                activated.to(hidden.dtype).contiguous(), w2.permute(1, 2, 0), layout, run_reduce=True,
            )
            ctx.save_for_backward(hidden, indices, gates, w1, w2)
            return output

        @staticmethod
        @once_differentiable
        def backward(ctx, grad_output):
            hidden, indices, gates, w1, w2 = ctx.saved_tensors
            with torch.enable_grad():
                variables = tuple(value.detach().requires_grad_() for value in (hidden, gates, w1, w2))
                output = _flash_comm_reference_replay(
                    variables[0], indices, variables[1], variables[2], variables[3],
                    process_group, group.size, first_expert, communication=communication,
                )
                dx, dgates, dw1, dw2 = torch.autograd.grad(output, variables, grad_output,
                                                         create_graph=False, retain_graph=False)
            return dx, None, dgates, dw1, dw2

    class FlashCommMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = nn.Linear(config.hidden_size, num_experts, bias=False)
            self.experts = nn.ModuleDict({str(index): swiglu_mlp(config)
                                          for index in range(first_expert, first_expert + local_count)})
            self.parallel_group = group
            self.parallel_process_group = process_group
            self.parallel_adapter = "flash_comm"
            self.parallel_buffer = kernels
            self.parallel_communication = communication
            self.parallel_signature = (
                f"flash-comm-swiglu.v1;hidden={config.hidden_size};intermediate={config.intermediate_size};"
                f"experts={num_experts};top_k={top_k};ranks={group.size};max_tokens={bound_context[1]};"
                f"alignment={bound_context[2]};num_worst_tokens={bound_context[3]};"
                f"check_num_worst_tokens={bound_context[4]};capacity={bound_context[5]};"
                "gates=selected-softmax-fp32;forward=flashcomm;backward=native-all2all-replay;bias=False;"
                f"communication={communication.signature!r}"
            )

        def parameter_layouts(self):
            if not hasattr(self, "_parameter_layouts_cache"):
                self._parameter_layouts_cache = _swiglu_parameter_layouts(config, self.experts)
            return self._parameter_layouts_cache

        def forward(self, hidden):
            if self.parallel_communication is not communication:
                raise RuntimeError("FlashComm communication binding changed; rebuild the component")
            if context_signature() != bound_context or self.parallel_buffer is not kernels:
                raise ValueError("FlashComm context changed after module construction")
            if _validate_process_group(group, process_group) is not process_group:
                raise ValueError("FlashComm process-group binding changed")
            parameters = _parameter_check_values(self)
            local = (type(hidden) in (torch.Tensor, nn.Parameter) and hidden.layout == torch.strided
                     and hidden.ndim in (2, 3) and hidden.shape[-1] == config.hidden_size
                     and hidden.is_cuda and hidden.dtype == torch.bfloat16
                     and hidden.device.index == device_index == torch.cuda.current_device()
                     and not torch.is_autocast_enabled("cuda") and not torch.compiler.is_compiling())
            if local:
                local = (0 < hidden.numel() // config.hidden_size <= bound_context[1]
                         and all(type(value) in (torch.Tensor, nn.Parameter)
                                 and value.layout == torch.strided and value.dtype == hidden.dtype
                                 and value.device == hidden.device for value in parameters))
            # Never take the control tensor device from the tensors being
            # validated: a malformed injected router can live on CPU or meta.
            validity = torch.tensor([int(local)], device=control_device, dtype=torch.int32)
            checks = [torch.empty_like(validity) for _ in range(group.size)]
            communication.all_gather(checks, validity)
            if any(not check.item() for check in checks):
                raise ValueError("flash_comm ranks require nonempty plain matching BF16 CUDA tensors within token capacity, "
                                 "on the bound current device without autocast or torch.compile")
            flat = hidden.reshape(-1, config.hidden_size).contiguous()
            selected, indices = self.router(flat).float().topk(top_k, dim=-1)
            # All ranks inspect the same global counts and therefore take the
            # same rejection branch before a zero-extent fused dispatch/GEMM.
            global_counts = torch.bincount(indices.reshape(-1), minlength=num_experts)
            communication.all_reduce(global_counts)
            alignment = bound_context[2]
            aligned = ((global_counts + alignment - 1) // alignment) * alignment
            if (aligned.reshape(group.size, local_count).sum(1) == 0).any().item():
                raise ValueError("flash_comm requires every destination rank to receive at least one routed token")
            gates = selected.softmax(-1).contiguous()
            w1 = get_parameter_view(self, "gate_up.weight")
            if w1 is None:
                w1 = torch.stack([torch.cat((expert.gate.weight, expert.up.weight), 0)
                                  for expert in self.experts.values()])
            w2 = get_parameter_view(self, "down.weight")
            if w2 is None:
                w2 = torch.stack([expert.down.weight for expert in self.experts.values()])
            output = FlashForward.apply(flat, indices.contiguous(), gates, w1, w2)
            return output.reshape(hidden.shape)

    module = FlashCommMoE()
    return declare_parameter_layout(module, "moe.swiglu_expert_major.v1", packs=module.parameter_layouts())
