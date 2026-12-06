"""Inference-owned execution contracts, independent of model families and Torch."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

from ..core.communication import GroupSpec


@dataclass(frozen=True)
class TensorParallelExecution:
    """Prepared native TP call with replicated tokens/logits and full context.

    Parameters follow the model's explicit shard declarations; cache specs
    describe each component's local heads (TP or replicated). SP and CP require
    different execution contracts, not independent switches on this one.
    The caller owns the native group. The
    signature describes the agreed model computation and global/local layouts,
    excluding this rank's shard offset and native handle identity.
    """

    group: GroupSpec
    process_group: Any
    rank: int
    signature: str

    def __post_init__(self) -> None:
        if not isinstance(self.group, GroupSpec):
            raise TypeError("TP execution requires an explicit GroupSpec")
        if type(self.rank) is not int or not 0 <= self.rank < self.group.size:
            raise ValueError("TP execution rank must be group-local")
        if not isinstance(self.signature, str) or not self.signature.strip():
            raise ValueError("TP execution requires a nonempty computation/layout signature")


@dataclass(frozen=True)
class ModelLimits:
    vocab_size: int
    max_seq_len: int

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 1 for value in (self.vocab_size, self.max_seq_len)):
            raise ValueError("Model vocabulary and sequence limits must be positive integers")


class InferenceAdapter(Protocol):
    """Prepared model binding consumed by the engine, not implemented by models.

    Parameter/schema discovery and model capability admission belong to the
    adapter. Invocation tensors and weight views are borrowed for one forward.
    Backend resources created by prepare are bounded and retired by close only
    after the engine has observed completion.
    Parameter dtypes describe individual physical slots, including quantized
    payloads and scales. Logits and KV storage have independent dtype contracts.
    """

    limits: ModelLimits
    output_dtype: Any
    cache_dtype: Any
    parameters: Mapping[str, Any]
    parameter_dtypes: Mapping[str, Any]
    parameter_names: Mapping[str, str]
    parameter_keys: tuple[str, ...]
    cache_specs: tuple[Any, ...]
    cache_backends: Mapping[str, Any]
    parallel: TensorParallelExecution | None

    def prepare(self, device_operations: Any) -> None: ...
    def check(self) -> None: ...
    def forward(self, tokens: Any, lease: Any, *, positions: Any, cache: Mapping[str, Any]) -> Any: ...
    def close(self) -> None: ...


__all__ = ("InferenceAdapter", "ModelLimits", "TensorParallelExecution")
