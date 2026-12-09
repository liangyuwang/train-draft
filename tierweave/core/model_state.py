"""Tensor-free model state contracts shared by models and execution adapters.

Models declare state geometry and consume explicit call-scoped computation
views. Allocators, request policy, paging and kernel workspaces are not part of
this contract. State identity is independent of a layer number.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class KVCacheSpec:
    key: str
    num_heads: int
    head_dim: int
    schema: str = "attention.kv.nhd.v1"

    def __post_init__(self) -> None:
        for name in ("key", "schema"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or value.strip() != value:
                raise ValueError(f"KV {name} must be nonempty trimmed text")
        if any(type(value) is not int or value < 1 for value in (self.num_heads, self.head_dim)):
            raise ValueError("KV head dimensions must be positive integers")


class AttentionState(Protocol):
    """Explicit attention computation state, supplied by an execution adapter.

    ``positions`` is absolute int64 [batch, query]. Append accepts matching
    [batch, query, heads, dim] K/V; read returns dense history and its boolean
    [batch, history] validity mask. An integrated kernel may implement attention
    directly over its own representation. An optional ``supports_attention``
    boolean advertises that prepared capability before any writes; its absence
    means append/read only. It is a preparation result, not an instruction to
    probe dependencies or retry failed computation. Consumers must not infer a paging
    scheme, request identity, allocator or active phase from this protocol.
    All operations require a live invocation; writes never publish lengths.
    """

    spec: KVCacheSpec
    positions: Any
    dtype: Any
    device: Any

    def append(self, key: Any, value: Any) -> None: ...

    def read(self) -> tuple[Any, Any, Any]: ...

    def attention(self, query: Any, key: Any, value: Any) -> Any: ...


__all__ = ("KVCacheSpec", "AttentionState")
