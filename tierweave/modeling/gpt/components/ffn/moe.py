"""MoE components with explicit routing and complete expert parameters.

Math family: select top-k router logits, softmax over those selected logits,
then sum their weighted expert outputs. Compare backends with matching routing,
top-k, expert definitions and parameters, mapping EP shards by global expert ID.
Dispatch and grouped computation change execution, not that global function.

Implementation index (slot: mlp; all support training/prefill/decode):
    expert_parallel -> build_expert_parallel_moe
        PyTorch reference; all-to-all dispatch/combine and per-expert compute;
        CPU/CUDA; explicit group/handle and num_experts; equal expert partitions.
    scattermoe -> build_scattermoe
        ScatterMoE grouped GELU experts; local CUDA compute, no EP communication;
        complete expert matrices packed each forward; no CUDA autocast.

Both use selected-top-k softmax, with no auxiliary loss or token dropping;
top_k=1 gives zero router gradient. Parameters remain complete optimizer units.
Callers own group setup and parameter replicas. Training communication binding
is in training/adapters/parallel.py; no training engine is imported here.
Default expert construction is in dense.py; group validation is in ../utils.py.
Exact dependencies, dtypes and constraints are in each register_component record.
"""
from __future__ import annotations

from typing import Any, Callable

from ...config import GPTConfig
from .dense import gelu_mlp
from ..registry import register_component
from ..utils import _validate_process_group
from .....core.communication import GroupSpec


@register_component(
    "mlp", "expert_parallel", modes=("training", "prefill", "decode"), backend="torch",
    dependencies=("torch",), devices=("cpu", "cuda"),
    dtypes=("float16", "bfloat16", "float32", "float64"),
    constraints=("Explicit GroupSpec, native process_group and num_experts required",
                 "Equal partition of complete experts; independent local tokens",
                 "Selected-top-k softmax gates; no auxiliary loss or token dropping",
                 "Parameter schema describes default GELU experts; custom factories may change it"),
    parameter_schema="moe.router_global_experts.v1",
)
def build_expert_parallel_moe(
    config: GPTConfig, group: GroupSpec, process_group: Any, *, num_experts: int, top_k: int = 2,
    expert_factory: Callable[[GPTConfig], Any] | None = None,
    expert_signature: str | None = None,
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
    from torch.distributed.nn.functional import all_to_all_single

    factory = gelu_mlp if expert_factory is None else expert_factory
    local_count = num_experts // group.size
    first_expert = dist.get_rank(process_group) * local_count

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
            self.parallel_signature = (
                f"ep-moe.v1;hidden={config.hidden_size};intermediate={config.intermediate_size};"
                f"experts={num_experts};top_k={top_k};bias={config.bias};ranks={group.size};"
                f"expert={expert_signature!r};"
                "input=local-independent-tokens;gates=selected-softmax;"
                "control=shape-dtype-all_gather;dispatch=all_to_all_single"
            )

        def forward(self, hidden):
            if not isinstance(hidden, torch.Tensor):
                raise TypeError("EP MoE input must be a Tensor")
            dtype_ids = {torch.float16: 1, torch.bfloat16: 2, torch.float32: 3, torch.float64: 4}
            metadata = torch.tensor((
                int(hidden.ndim in (2, 3)), hidden.shape[-1] if hidden.ndim else -1,
                config.hidden_size, dtype_ids.get(hidden.dtype, 0), int(hidden.layout == torch.strided),
            ), device=hidden.device, dtype=torch.long)
            gathered = [torch.empty_like(metadata) for _ in range(group.size)]
            dist.all_gather(gathered, metadata, group=process_group)
            layouts = [value.tolist() for value in gathered]
            if (any(not valid or width != configured or not dtype or not strided
                    for valid, width, configured, dtype, strided in layouts)
                    or len({(width, configured, dtype) for _, width, configured, dtype, _ in layouts}) != 1):
                raise ValueError("EP MoE ranks need strided 2D/3D inputs with common hidden width and floating dtype")
            flat = hidden.reshape(-1, config.hidden_size)
            selected, expert_ids = self.router(flat).float().topk(top_k, dim=-1)
            gates = selected.softmax(dim=-1).to(flat.dtype)
            token_ids = torch.arange(flat.shape[0], device=flat.device).repeat_interleave(top_k)
            expert_ids = expert_ids.reshape(-1)
            destinations = expert_ids // local_count
            order = destinations.argsort(stable=True)
            send_counts = torch.bincount(destinations, minlength=group.size)
            receive_counts = torch.empty_like(send_counts)
            dist.all_to_all_single(receive_counts, send_counts, group=process_group)
            # Native all_to_all_single uses host split vectors. Counts may vary
            # per rank and per call; reading them is an explicit control sync.
            send_splits = send_counts.tolist()
            receive_splits = receive_counts.tolist()
            received_ids = torch.empty(sum(receive_splits), device=flat.device, dtype=torch.long)
            dist.all_to_all_single(
                received_ids, expert_ids[order].contiguous(),
                output_split_sizes=receive_splits, input_split_sizes=send_splits,
                group=process_group,
            )
            # Even an empty local token batch must participate in backward.
            # Autograd collectives need a backward node even if this rank has
            # no input gradients or routed experts. A local temporary leaf
            # keeps that protocol alive without inventing parameter gradients.
            dispatched = flat[token_ids[order]]
            if torch.is_grad_enabled() and not dispatched.requires_grad:
                dispatched.requires_grad_()
            received = all_to_all_single(
                flat.new_empty((sum(receive_splits), config.hidden_size)), dispatched,
                output_split_sizes=receive_splits, input_split_sizes=send_splits,
                group=process_group,
            )
            computed = received * 0.0
            for index, expert in self.experts.items():
                rows = (received_ids == int(index)).nonzero(as_tuple=False).flatten()
                if rows.numel():
                    result = expert(received.index_select(0, rows))
                    if result.shape != (rows.numel(), config.hidden_size):
                        raise ValueError("An EP expert must preserve [tokens, hidden] shape")
                    computed = computed.index_copy(0, rows, result)
            returned = all_to_all_single(
                flat.new_empty((sum(send_splits), config.hidden_size)), computed,
                output_split_sizes=send_splits, input_split_sizes=receive_splits,
                group=process_group,
            )
            weighted = returned * gates.reshape(-1)[order, None]
            result = flat.new_zeros(flat.shape).index_add(0, token_ids[order], weighted)
            return result.reshape(hidden.shape)

    return ExpertParallelMoE()


@register_component(
    "mlp", "scattermoe", modes=("training", "prefill", "decode"), backend="scattermoe",
    dependencies=("torch", "scattermoe>=0.3,<0.4"), devices=("cuda",),
    dtypes=("float16", "bfloat16", "float32"),
    constraints=("ScatterMoE 0.3 functional API; local experts without EP communication",
                 "Selected-top-k softmax gates; no auxiliary loss or token dropping",
                 "Complete 2D expert parameters packed differentiably on each forward",
                 "Plain local strided tensors; DTensor and other tensor subclasses unsupported",
                 "Input and all parameter dtypes/devices must match; CUDA autocast unsupported",
                 "First-order autograd; one backward per forward"),
    parameter_schema="moe.router_global_experts.v1",
)
def build_scattermoe(config: GPTConfig, *, num_experts: int = 4, top_k: int = 2) -> Any:
    """Build a local GELU MoE using ScatterMoE's fused expert linear kernels.

    Select ``GPTComponents(mlp='scattermoe')`` or bind expert counts with a
    ``partial(build_scattermoe, num_experts=..., top_k=...)``. The router uses
    softmax over selected logits, matching the reference EP component; top_k=1
    therefore has zero router gradient. There is no implicit auxiliary loss.

    Parameter names and initialization match a single-rank reference EP MoE.
    Every expert matrix remains a complete optimizer unit. We stack these
    matrices for each forward, including recompute, so no weight cache can
    outlive a functional parameter binding. This costs packing bandwidth and
    memory; using fused kernels alone is not an end-to-end speed guarantee.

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
            for name, parameter in self.named_parameters():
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
                anchor = sum(parameter.reshape(-1)[0] * 0 for parameter in self.parameters())
                return (flat + anchor).reshape(hidden.shape)
            selected, expert_ids = self.router(flat).float().topk(top_k, dim=-1)
            gates = selected.softmax(dim=-1).to(flat.dtype)
            sorted_ids, scattered_ids, offsets = flatten_sort_count(expert_ids, num_experts)

            def project(inputs, name, fan_out, **options):
                layers = [getattr(expert, name) for expert in self.experts.values()]
                weights = torch.stack([layer.weight for layer in layers]).transpose(1, 2)
                biases = torch.stack([layer.bias for layer in layers]) if config.bias else None
                return parallel_linear(inputs, weights, fan_out, sorted_ids, scattered_ids,
                                       offsets, expert_biases=biases, **options)

            activated = F.gelu(project(flat, "up", top_k, grouped_out=True))
            result = project(activated, "down", 1, grouped_in=True, gates=gates)
            return result.reshape(hidden.shape)

    return ScatterMoE()


__all__ = ("build_expert_parallel_moe", "build_scattermoe")
