"""Native DeepEP binding and calling-stream-joined routing operations.

Preparation borrows the caller's buffer and process group. Only the capacity
and index dtype check loads the optional DeepEP library.
"""
from __future__ import annotations

from typing import Any


def validate_deep_ep_buffer(buffer: Any, group: Any, *, max_tokens_per_rank: int,
                            hidden_size: int, top_k: int, allow_implicit_world: bool = False) -> Any:
    """Check a borrowed BF16 EPBuffer once and return the native index dtype.

    Standalone routing accepts the default world alias. A model and its
    training adapter require the exact group handle for their lifetime.
    """
    try:
        import deep_ep
    except ImportError as error:
        raise ImportError("Install the reviewed external DeepEP V2.6 build; "
                          "see docs/component_backends.md") from error
    if not hasattr(deep_ep, "EPBuffer") or not isinstance(buffer, deep_ep.EPBuffer):
        raise TypeError("buffer must be a caller-owned DeepEP V2.6 EPBuffer")
    handle = buffer.group
    if handle is None and allow_implicit_world:
        import torch.distributed as dist

        handle = dist.group.WORLD
    if handle is not group or getattr(buffer, "runtime", None) is None:
        raise ValueError("EPBuffer must be live and bound to the supplied process group")
    try:
        minimum = buffer.get_buffer_size_hint(
            group, max_tokens_per_rank, hidden_size, num_topk=top_k, use_fp8_dispatch=False,
            allow_hybrid_mode=buffer.allow_hybrid_mode, allow_multiple_reduction=buffer.allow_multiple_reduction,
        )
    except (ImportError, TypeError, ValueError) as error:
        # A failed native query cannot establish that the buffer is too small.
        raise RuntimeError("DeepEP failed to determine the required BF16 buffer capacity") from error
    capacity = buffer.num_bytes
    if type(minimum) is not int or minimum <= 0 or type(capacity) is not int or capacity < 0:
        raise RuntimeError("DeepEP reported an invalid BF16 buffer capacity")
    if capacity < minimum:
        raise ValueError("EPBuffer capacity is smaller than the configured BF16 routing requirement")
    return deep_ep.topk_idx_t


def bind_deep_ep_buffer(buffer: Any, ranks: tuple[int, ...]) -> tuple[Any, Any, Any]:
    """Resolve the group and retain the original group and runtime for lease checks."""
    import torch.distributed as dist

    runtime = getattr(buffer, "runtime", None)
    buffer_group = getattr(buffer, "group", None)
    group = dist.group.WORLD if buffer_group is None else buffer_group
    if runtime is None or group is None or not all(callable(getattr(buffer, name, None))
                                                 for name in ("dispatch", "combine")):
        raise ValueError("Routing requires a live caller-owned DeepEP buffer")
    if (str(dist.get_backend(group)).lower() != "nccl"
            or tuple(dist.get_process_group_ranks(group)) != ranks
            or dist.get_rank() not in ranks):
        raise ValueError("DeepEP buffer must use the declared NCCL process group")
    return group, buffer_group, runtime


_SYNCHRONOUS = {"async_with_compute_stream": False, "allocate_on_comm_stream": False,
                "defer_epilogue": False}


def dispatch(bound, tensor, indices=None, gates=None, *, handle=None):
    options = dict(num_experts=bound.num_experts, do_expand=True, do_zero_padding=True, **_SYNCHRONOUS)
    if handle is None:
        return bound.buffer.dispatch(tensor, indices, gates, num_max_tokens_per_rank=bound.max_tokens_per_rank,
                                     expert_alignment=bound.expert_alignment, do_cpu_sync=True, **options)
    return bound.buffer.dispatch(tensor, handle=handle, num_sms=handle.num_sms, **options)


def combine(bound, tensor, handle, *, gates=None):
    options = {} if gates is None else {"topk_weights": gates}
    return bound.buffer.combine(tensor, handle, **options, **_SYNCHRONOUS)


__all__ = ("bind_deep_ep_buffer", "validate_deep_ep_buffer", "dispatch", "combine")
