"""Inference-owned execution contracts, independent of model families and Torch."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, NamedTuple, Protocol

from ..core.communication import GroupSpec
from ..core.pipeline_layout import PipelineLayout


@dataclass(frozen=True)
class PipelineExecution:
    """One forward-only stage per rank on an explicitly declared PP path."""

    layout: PipelineLayout
    stage: int
    hidden_size: int
    native_ranks: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if (not isinstance(self.layout, PipelineLayout) or self.layout.virtual_chunks != 1
                or self.layout.topology.pipeline_width != 1):
            raise ValueError("Inference PP requires one path and one chunk per rank")
        if type(self.stage) is not int or not 0 <= self.stage < self.layout.logical_stages:
            raise ValueError("Pipeline stage is outside its layout")
        if type(self.hidden_size) is not int or self.hidden_size < 1:
            raise ValueError("Pipeline hidden size must be a positive integer")
        if self.native_ranks is not None and (
                type(self.native_ranks) is not tuple or len(self.native_ranks) != self.layout.physical_stages
                or any(type(rank) is not int or rank < 0 for rank in self.native_ranks)
                or len(set(self.native_ranks)) != len(self.native_ranks)):
            raise ValueError("Pipeline native_ranks must identify one distinct global rank per stage")


@dataclass(frozen=True)
class DistributedExecution:
    """Prepared native replica call with replicated input tokens and logits.

    Parameters and KV follow the adapter's admitted TP, EP or stage placement.
    SP and CP require different execution contracts. ``schema`` optionally
    supplies rank-independent cache/parameter geometry normalized by an adapter
    against explicit ownership declarations; otherwise local schemas must match.
    A pipeline uses its complete declared stage layout, with local weights/KV.
    The caller owns the native group. The
    signature describes the agreed model computation and global/local layouts,
    excluding this rank's shard offset and native handle identity.
    """

    group: GroupSpec
    process_group: Any
    rank: int
    signature: str
    schema: tuple[Any, ...] | None = None
    pipeline: PipelineExecution | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.group, GroupSpec):
            raise TypeError("Distributed execution requires an explicit GroupSpec")
        if type(self.rank) is not int or not 0 <= self.rank < self.group.size:
            raise ValueError("Distributed execution rank must be group-local")
        if not isinstance(self.signature, str) or not self.signature.strip():
            raise ValueError("Distributed execution requires a nonempty computation/layout signature")
        if self.schema is not None and not isinstance(self.schema, tuple):
            raise TypeError("Distributed schema must be an immutable tuple")
        if self.pipeline is not None:
            if not isinstance(self.pipeline, PipelineExecution):
                raise TypeError("pipeline must be a PipelineExecution")
            path, = self.pipeline.layout.topology.pipeline_paths
            ranks = self.pipeline.native_ranks if self.pipeline.native_ranks is not None else path.ranks
            if ranks != self.group.ranks or self.pipeline.stage != self.rank:
                raise ValueError("Pipeline stages must follow the complete execution group in order")


@dataclass(frozen=True)
class ModelLimits:
    vocab_size: int
    max_seq_len: int

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 1 for value in (self.vocab_size, self.max_seq_len)):
            raise ValueError("Model vocabulary and sequence limits must be positive integers")


class GenerationRows(NamedTuple):
    """Selected batch rows in output order. Omitted rows only advance their KV."""

    greedy: tuple[int, ...] = ()
    sample: tuple[int, ...] = ()

    def validate(self, batch_size: int) -> None:
        for indices in self:
            if (type(indices) is not tuple
                    or any(type(i) is not int or not 0 <= i < batch_size for i in indices)
                    or any(a >= b for a, b in zip(indices, indices[1:]))):
                raise ValueError("Generation rows must be increasing tuples of valid batch indices")
        if not set(self.greedy).isdisjoint(self.sample):
            raise ValueError("Greedy and sampling rows must be disjoint")


class WeightAdapter(Protocol):
    """Canonical model weights, their storage bindings and validation at setup."""

    parameters: Mapping[str, Any]
    parameter_dtypes: Mapping[str, Any]
    parameter_names: Mapping[str, str]
    parameter_keys: tuple[str, ...]

    def check(self) -> None: ...


class InferenceAdapter(WeightAdapter, Protocol):
    """Prepared model binding consumed by the engine, not implemented by models.

    Parameter/schema discovery and model capability admission belong to the
    adapter. Invocation tensors and weight views are borrowed for one forward.
    Backend resources created by prepare are bounded and retired by close only
    after the engine has observed completion.
    Optional ``bind_weight_residency(all_resident=...)`` supplies storage
    lifetime information for selecting calculations that borrow fixed addresses.
    An optional ``resolve_execution(device_operations, num_pages=..., page_size=...,
    max_batch_size=...)`` setup hook resolves available implementations before
    resource accounting without allocating native resources. Its immutable tuple
    result participates in distributed setup agreement. Unresolved automatic
    resources remain unknown in allocation-free memory previews.
    An optional ``prepare_weights(lease)`` hook prepares weight-dependent
    resources once after loading. An optional ``prepare_decode(lease, cache)`` binds
    calculations requiring both the loaded weights and the newly allocated empty
    cache. The engine confirms setup completion before releasing the lease.
    An adapter can provide ``wait_decode()`` to order the next call's metadata
    updates after its previous replay on the consuming stream. After setup, a
    local adapter may expose ``prepared_decode_batches``, an immutable tuple of
    batch sizes with a prepared whole-model decode graph. These shapes select
    shorter completion polling for that call, including a later replay miss.
    Parameter dtypes describe individual physical slots, including quantized
    payloads and scales. Logits and KV storage have independent dtype contracts.
    """

    limits: ModelLimits
    output_dtype: Any
    cache_dtype: Any
    cache_specs: tuple[Any, ...]
    cache_backends: Mapping[str, Any]
    parallel: DistributedExecution | None

    def memory_requirements(self, *, num_pages: int, page_size: int) -> Mapping[str, int | None]:
        """Persistent bytes by name; host. names declare CPU placement, None is unknown."""
        ...
    def prepare(self, device_operations: Any) -> None: ...
    def forward(self, tokens: Any, lease: Any, *, positions: Any, cache: Mapping[str, Any]) -> Any: ...
    def close(self) -> None: ...


__all__ = ("WeightAdapter", "InferenceAdapter", "ModelLimits", "DistributedExecution", "PipelineExecution", "GenerationRows")
