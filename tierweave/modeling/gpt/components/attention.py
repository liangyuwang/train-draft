"""Dense and context-parallel causal attention components.

Dense attention consumes full sequences. CP attention consumes already-sharded,
equal contiguous sequence intervals in group-rank order, gathers K/V rather
than Q, and keeps complete parameter replicas. The CP implementation is a
correctness reference, not an overlapped ring-attention kernel.
"""
from __future__ import annotations

from typing import Any

from ..config import GPTConfig
from ...communication import ParallelGroup
from .registry import register_component


def _attention(config: GPTConfig, *, sdpa: bool) -> Any:
    import torch
    from torch import nn
    from torch.nn import functional as F

    class CausalAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.bias)
            self.projection = nn.Linear(config.hidden_size, config.hidden_size, bias=config.bias)

        def forward(self, hidden):
            batch, length, width = hidden.shape
            head_size = width // config.num_heads
            q, k, v = self.qkv(hidden).reshape(
                batch, length, 3, config.num_heads, head_size
            ).permute(2, 0, 3, 1, 4).unbind(0)
            dropout = config.dropout if self.training else 0.0
            if sdpa:
                value = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout)
            else:
                scores = (q.float() @ k.float().transpose(-2, -1)) * (head_size ** -0.5)
                future = torch.ones(length, length, device=hidden.device, dtype=torch.bool).triu(1)
                probabilities = scores.masked_fill(future, float("-inf")).softmax(dim=-1).to(v.dtype)
                value = F.dropout(probabilities, p=dropout, training=self.training) @ v
            return self.projection(value.transpose(1, 2).reshape(batch, length, width))

    return CausalAttention()


@register_component(
    "attention", "sdpa", modes=("training", "prefill"), backend="torch",
    dependencies=("torch",), devices=("cpu", "cuda"),
    constraints=("Full sequences; no KV cache or incremental decode",),
    parameter_schema="attention.qkv_projection.v1",
)
def sdpa_attention(config: GPTConfig) -> Any:
    return _attention(config, sdpa=True)


@register_component(
    "attention", "eager", modes=("training", "prefill"), backend="torch",
    dependencies=("torch",), devices=("cpu", "cuda"),
    constraints=("Full sequences; no KV cache or incremental decode",),
    parameter_schema="attention.qkv_projection.v1",
)
def eager_attention(config: GPTConfig) -> Any:
    """Explicit causal attention with the same parameter schema as SDPA."""
    return _attention(config, sdpa=False)


def _check_flash_attention_tensor(qkv: Any) -> None:
    """Validate the CUDA kernel boundary, after any projection autocast."""
    import torch

    if qkv.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("flash_attn attention requires NVIDIA CUDA tensors")
    if qkv.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("flash_attn attention requires FP16/BF16 QKV; use matching weights or autocast")
    if torch.cuda.get_device_capability(qkv.device)[0] not in (8, 9):
        raise ValueError("flash_attn attention currently supports Ampere, Ada and Hopper CUDA GPUs")


@register_component(
    "attention", "flash_attn", modes=("training", "prefill"), backend="flash_attn",
    dependencies=("torch", "flash-attn>=2.5.5,<3"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    constraints=("flash-attn >= 2.5.5; NVIDIA Ampere/Ada/Hopper",
                 "Head dimension <= 256; dimensions > 192 require dropout=0",
                 "Local Tensor parameters and full sequences; no CP or KV cache",
                 "First-order autograd; one backward per forward"),
    parameter_schema="attention.qkv_projection.v1",
)
def flash_attention(config: GPTConfig) -> Any:
    """FlashAttention-2 training with the dense QKV/projection weight schema.

    This calls the public autograd-enabled packed-QKV API, not its KV-cache
    inference entry point. Construction imports the optional package only when
    selected. Parameters remain ordinary Linear weights; the kernel receives
    FP16/BF16 projections, including under CUDA autocast. No fallback or hidden
    parameter/sequence redistribution is performed.
    """
    if not isinstance(config, GPTConfig):
        raise TypeError("config must be a GPTConfig")
    head_size = config.hidden_size // config.num_heads
    if head_size > 256 or (head_size > 192 and config.dropout != 0):
        raise ValueError("flash_attn requires head dimension <= 256 and dropout=0 for dimensions > 192")

    try:
        from flash_attn import flash_attn_qkvpacked_func
    except (ImportError, OSError) as error:
        raise ImportError(
            "flash_attn attention requires a compatible optional flash-attn >= 2.5.5 CUDA installation"
        ) from error
    import torch
    from torch import nn
    from torch.distributed.tensor import DTensor

    class FlashAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.bias)
            self.projection = nn.Linear(config.hidden_size, config.hidden_size, bias=config.bias)

        def forward(self, hidden):
            if not isinstance(hidden, torch.Tensor):
                raise TypeError("flash_attn attention expects a Tensor")
            if any(isinstance(value, DTensor) for value in (hidden, *self.parameters())):
                raise TypeError("flash_attn attention requires local tensors; DTensor communication needs an explicit adapter")
            if (hidden.ndim != 3 or hidden.shape[-1] != config.hidden_size
                    or min(hidden.shape[:2]) < 1 or not hidden.is_floating_point()
                    or hidden.layout != torch.strided):
                raise ValueError("flash_attn attention requires nonempty floating-point [batch, sequence, hidden_size] input")
            batch, length, width = hidden.shape
            qkv = self.qkv(hidden).reshape(batch, length, 3, config.num_heads, head_size)
            _check_flash_attention_tensor(qkv)
            value = flash_attn_qkvpacked_func(
                qkv, dropout_p=config.dropout if self.training else 0.0, causal=True,
                deterministic=torch.are_deterministic_algorithms_enabled(),
            )
            return self.projection(value.reshape(batch, length, width))

    return FlashAttention()


@register_component(
    "attention", "context_parallel", modes=("training", "prefill"), backend="torch",
    dependencies=("torch",), devices=("cpu", "cuda"),
    constraints=("Explicit process group required", "Equal contiguous sequence shards; dropout=0",
                 "All-gather KV reference; no KV cache or incremental decode"),
    parameter_schema="attention.qkv_projection.v1",
)
def build_context_parallel_attention(config: GPTConfig, group: ParallelGroup) -> Any:
    """Map local [batch, sequence, hidden] shards to equally sharded outputs.

    Every rank must call forward/backward in the same order. Each local loss
    covers only that rank's query positions. Differentiable K/V exchange sums
    their remote gradient contributions; complete parameter gradients must
    subsequently be SUM-reduced over their actual replica group exactly once.
    Input slicing, loss normalization and parameter replica declarations belong
    to the caller. Dropout is excluded until distributed RNG semantics exist.
    """
    if not isinstance(config, GPTConfig):
        raise TypeError("config must be a GPTConfig")
    if not isinstance(group, ParallelGroup):
        raise TypeError("group must be a ParallelGroup")
    if config.dropout != 0:
        raise ValueError("Context-parallel attention currently requires dropout=0")
    group.validate()

    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.distributed.nn import functional as distributed
    from torch.nn import functional as F

    class ContextParallelAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.bias)
            self.projection = nn.Linear(config.hidden_size, config.hidden_size, bias=config.bias)
            self.parallel_group = group
            self.parallel_signature = (
                f"cp_attention.v1;hidden={config.hidden_size};heads={config.num_heads};"
                f"bias={config.bias};dropout=0;layout=equal-contiguous-sequence;"
                f"backend={dist.get_backend(group.process_group)};kv=all-gather;"
                "parameters=replicated;parameter-gradients=local-contributions"
            )

        def _check_shards(self, hidden):
            if not isinstance(hidden, torch.Tensor):
                raise TypeError("CP attention expects a Tensor sequence shard")
            # Exchange fixed-size metadata before the variable-size payload so
            # inconsistent Tensor shards fail on every participant together.
            shape = tuple(hidden.shape) if hidden.ndim == 3 else (-1, -1, -1)
            dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            dtype = dtypes.index(hidden.dtype) if hidden.dtype in dtypes else -1
            packet = torch.tensor((*shape, dtype, int(hidden.layout == torch.strided)),
                                  device=hidden.device, dtype=torch.int64)
            packets = [torch.empty_like(packet) for _ in range(group.size)]
            dist.all_gather(packets, packet, group=group.process_group)
            metadata = [tuple(value.tolist()) for value in packets]
            if any(item != metadata[0] for item in metadata[1:]):
                raise ValueError("CP attention requires equal batch/sequence/hidden shapes and dtypes across ranks")
            batch, length, width, dtype, strided = metadata[0]
            if batch < 1 or length < 1 or width != config.hidden_size or dtype < 0 or not strided:
                raise ValueError("CP attention requires nonempty floating-point [batch, local_sequence, hidden_size] shards")
            return batch, length, width

        def forward(self, hidden):
            group.validate()
            batch, length, width = self._check_shards(hidden)
            head_size = width // config.num_heads
            q, k, v = self.qkv(hidden).reshape(
                batch, length, 3, config.num_heads, head_size,
            ).permute(2, 0, 3, 1, 4).unbind(0)
            # One autograd collective keeps the backward communication order
            # identical for K and V on every participant.
            packed = torch.stack((k, v))
            if dist.get_backend(group.process_group) == "gloo":
                # PyTorch 2.5's Gloo all_gather backward uses a scatter fallback
                # whose src assumes local ranks are global ranks. A native
                # differentiable all_to_all_single supports arbitrary subgroups
                # and sums the expanded input's gradients on the owning rank.
                repeated = packed.unsqueeze(0).expand(group.size, *packed.shape).contiguous()
                gathered = distributed.all_to_all_single(
                    torch.empty_like(repeated), repeated, group=group.process_group,
                ).unbind(0)
            else:
                gathered = distributed.all_gather(packed, group=group.process_group)
            keys, values = torch.cat(gathered, dim=3).unbind(0)
            queries = group.rank * length + torch.arange(length, device=hidden.device)
            history = torch.arange(group.size * length, device=hidden.device)
            visible = history.unsqueeze(0) <= queries.unsqueeze(1)
            attended = F.scaled_dot_product_attention(q, keys, values, attn_mask=visible, dropout_p=0.0)
            return self.projection(attended.transpose(1, 2).reshape(batch, length, width))

    return ContextParallelAttention()


__all__ = ("sdpa_attention", "eager_attention", "flash_attention", "build_context_parallel_attention")
