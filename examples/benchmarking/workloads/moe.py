"""Local selected-top-k MoE comparisons with complete, globally numbered experts."""
from __future__ import annotations

from functools import partial

from ._component import _local_contract, activation_shape, local_module_case, operation_candidates
from .dense_ffn import dense_formula, dense_functional, dense_state_shapes
from examples.model.nanogpt import build_local_moe
from tierweave.benchmarking import BenchmarkCase, BenchmarkNotApplicable
from tierweave.modeling.gpt import (
    GPTBuilder, GPTComponents, GPTConfig, bind_component_contract, build_transformer_block,
    get_component_info, use_components,
)
from tierweave.modeling.gpt.components import resolve_components
from tierweave.modeling.gpt.components.ffn.moe import GELU_MOE_OPERATION, SWIGLU_MOE_OPERATION


def _operation(activation):
    if activation == "gelu":
        return GELU_MOE_OPERATION
    if activation == "swiglu":
        return SWIGLU_MOE_OPERATION
    raise ValueError("activation must be gelu or swiglu")


def moe_candidates(activation: str = "gelu") -> tuple[str, ...]:
    """Include a local composition of the registered dense experts on CPU and CUDA."""
    return ("routed", *operation_candidates("mlp", _operation(activation)))


def moe_case(*, shape: tuple[int, int, int] = (2, 8, 64), activation: str = "gelu",
             intermediate_size: int | None = None, num_experts: int = 4, top_k: int = 2,
             bias: bool = True, dtype: str = "float32", mode: str = "training", device: str = "cpu",
             seed: int = 2026, rtol: float | None = None, atol: float | None = None) -> BenchmarkCase:
    """Compare all-expert evaluation and sparse dispatch with identical selected-softmax gates."""
    shape = activation_shape(shape)
    batch, length, width = shape
    if type(num_experts) is not int or num_experts < 1:
        raise ValueError("num_experts must be a positive integer")
    if type(top_k) is not int or not 1 <= top_k <= num_experts:
        raise ValueError("top_k must be between one and num_experts")
    operation = _operation(activation)
    config = GPTConfig(vocab_size=1, max_seq_len=length, num_layers=1, num_heads=1, hidden_size=width,
                       intermediate_size=intermediate_size, bias=bias)
    expert = dense_state_shapes(config, activation)

    def state_shapes():
        shapes = {"router.weight": (num_experts, width)}
        for i in range(num_experts):
            shapes.update({f"experts.{i}.{key}": size for key, size in expert.items()})
        return shapes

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

    def routed(config):
        builder = GPTBuilder(config, GPTComponents(mlp=activation), build_transformer_block)
        contract = _local_contract(get_component_info("mlp", activation), mode, dtype)
        module = build_local_moe(config, num_experts=num_experts, top_k=top_k,
                                 expert_factory=lambda _: builder.component("mlp"))
        for expert_module in module.experts.values():
            bind_component_contract(expert_module, contract.name, mode=mode)
        return module

    def build_module(builder):
        if builder.components.mlp == "sonicmoe":
            import torch

            if (torch.version.hip is not None or torch.cuda.get_device_capability() not in ((9, 0), (10, 0))
                    or width % 16 or config.intermediate_size % 16 or num_experts > 32768
                    or batch * length * top_k >= 2**31):
                raise BenchmarkNotApplicable("SonicMoE requires a compatible NVIDIA device and expert dimensions")
        factory = resolve_components(builder.components)["mlp"]

        @use_components(mlp=partial(factory, num_experts=num_experts, top_k=top_k))
        def construct(scoped):
            module = scoped.component("mlp")
            return module, module

        return construct(builder)

    return local_module_case(
        kind="mlp", operation=operation, reference="all_experts", functional=functional, formula=formula,
        local_modules={"routed": routed}, build_module=build_module, config=config, shape=shape,
        dtype=dtype, device=device, mode=mode, seed=seed, rtol=rtol, atol=atol,
        parameter_schema=("moe.router_global_swiglu_experts.v1" if activation == "swiglu"
                          else "moe.router_global_experts.v1"),
        parameter_layout_kind="packed", parameter_layout_recipe=f"moe.{activation}_expert_major.v1",
        state_shapes=state_shapes,
        weight_scale=lambda key: (config.intermediate_size if ".down." in key else width) ** -0.5,
        conditions={"activation": activation, "num_experts": num_experts, "top_k": top_k,
                    "intermediate_size": config.intermediate_size, "bias": bias, "routing": "selected_softmax",
                    "expert_parallel": False, "token_dropping": False, "auxiliary_loss": False},
        timing_scope="completed local MoE " + ("forward and backward" if mode == "training" else "forward")
                     + " including routing, expert computation, combination and any standalone packing",
    )


__all__ = ("moe_case", "moe_candidates")
