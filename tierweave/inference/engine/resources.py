"""Preparation-only resource accounting for one local inference executor.

The immutable result contains no model, tensor, native group or action references.
It describes declared payloads, not allocator usage or a proven whole-device
peak. Dynamic request/page ownership stays in serving and state.cache.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from math import prod
from typing import Any

from ...compiler.preview import ExecutionPlanPreview, describe_execution_plan
from ...runtime.backends.device import get_device_capabilities
from ..backends.generation import score_output_specs
from ..contracts import InferenceAdapter, ScoreSelection
from ..state.cache import validate_cache_geometry
from .graph import build_execution_graph


def _integer(value: Any, name: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _inspection_action(*args: Any, **kwargs: Any) -> None:
    raise RuntimeError("An inference resource preview cannot execute model work")


@dataclass(frozen=True)
class InferencePlan:
    """Declared local capacities and the exact execution graph description.

    ``persistent_bytes`` counts target payloads; None denotes an opaque backend
    allocation. ``call_payload_bytes`` bounds the named payloads for one serial
    call, not all model intermediates. Budget admission includes these known
    values plus the caller's reserve. Unknown costs remain explicit even when
    that admission succeeds. Host persistent/backing/transfer payloads are reported apart
    from a CUDA device budget; CPU execution includes them in its budget.
    """

    device_type: str
    num_pages: int
    page_size: int
    max_batch_size: int
    max_batch_tokens: int
    persistent_bytes: tuple[tuple[str, int | None], ...]
    host_persistent_bytes: tuple[tuple[str, int | None], ...]
    call_payload_bytes: tuple[tuple[str, int], ...]
    host_backing_bytes: int
    host_transfer_bytes: int
    unknown_bytes: tuple[str, ...]
    memory_budget_bytes: int | None
    reserve_bytes: int
    execution: ExecutionPlanPreview

    @property
    def known_persistent_bytes(self) -> int:
        return sum(value for _, value in self.persistent_bytes if value is not None)

    @property
    def known_call_payload_bytes(self) -> int:
        return sum(value for _, value in self.call_payload_bytes)

    @property
    def accounted_bytes(self) -> int:
        host = (self.host_backing_bytes + self.host_transfer_bytes
                + sum(value for _, value in self.host_persistent_bytes if value is not None)
                if self.device_type == "cpu" else 0)
        return self.known_persistent_bytes + self.known_call_payload_bytes + host + self.reserve_bytes

    @property
    def fits_budget(self) -> bool:
        return self.memory_budget_bytes is None or self.accounted_bytes <= self.memory_budget_bytes

    def require_budget(self) -> None:
        if not self.fits_budget:
            raise MemoryError(f"Declared inference capacity needs {self.accounted_bytes} bytes, "
                              f"exceeding memory_budget_bytes={self.memory_budget_bytes}; "
                              "reduce KV pages or batch token capacity. Unknown costs are additional.")

    def require_score_budget(self, selection: ScoreSelection, vocab_size: int, output_dtype: Any, *,
                             select: bool, download: bool) -> None:
        """Admit the extra execution or receive payloads owned by this rank."""
        if self.memory_budget_bytes is None or not (select or download):
            return
        n = len(selection.positions)
        specs = score_output_specs(selection, vocab_size, output_dtype)
        output = sum(prod(spec[0]) * spec[1].itemsize for spec in specs if spec is not None)
        extra = output  # Selected result, or its receive buffers on the PP leader.
        if select:
            extra += n * 16  # Two int64 coordinates per selected position.
            mode = selection.mode
            if mode != "logits":
                score_dtype = specs[0][1]
                rows = n * vocab_size
                extra += rows * output_dtype.itemsize  # Gather before normalization.
                extra += rows * score_dtype.itemsize  # Normalized log probabilities.
                if output_dtype != score_dtype:
                    extra += rows * score_dtype.itemsize  # Cast before normalization.
                if selection.temperature < 1:
                    extra += n * score_dtype.itemsize  # Row maxima before sharpening.
                if mode == "token_log_probs":
                    extra += n * 8
        if download and self.device_type == "cpu":
            # The base CPU budget already covers one ordinary output download.
            extra += max(0, output - self.host_transfer_bytes)
        required = self.accounted_bytes + extra
        if required > self.memory_budget_bytes:
            raise MemoryError(f"Selected scores require {required} accounted bytes, "
                              f"exceeding memory_budget_bytes={self.memory_budget_bytes}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_type": self.device_type,
            "num_pages": self.num_pages, "page_size": self.page_size,
            "max_batch_size": self.max_batch_size, "max_batch_tokens": self.max_batch_tokens,
            "persistent_bytes": dict(self.persistent_bytes),
            "host_persistent_bytes": dict(self.host_persistent_bytes),
            "call_payload_bytes": dict(self.call_payload_bytes),
            "host_backing_bytes": self.host_backing_bytes, "host_transfer_bytes": self.host_transfer_bytes,
            "accounted_bytes": self.accounted_bytes, "memory_budget_bytes": self.memory_budget_bytes,
            "reserve_bytes": self.reserve_bytes, "fits_budget": self.fits_budget,
            "unknown_bytes": self.unknown_bytes,
            "scope": "Local engine payload capacities, not total process memory or a measured peak. "
                     "Caller model/source tensors, extra borrowed-store entries and serving transport "
                     "are outside this plan. Unknown costs require separate allowance/measurement.",
            "execution": self.execution.to_dict(),
        }


def plan_inference(adapter: InferenceAdapter, *, device_type: str = "cpu",
                   num_pages: int = 256, page_size: int = 16, max_batch_size: int = 16,
                   max_batch_tokens: int | None = None, memory_budget_bytes: int | None = None,
                   reserve_bytes: int = 0) -> InferencePlan:
    """Preview before allocating engine weights, KV, workspaces or native state.

    Uses declared shapes/dtypes only, including meta model templates. It neither
    probes free memory nor loads optional kernels. The same calculation runs once
    at engine setup. A budget smaller than the accounted capacity is visible via
    ``fits_budget``; engine setup enforces it through ``require_budget``.
    """
    get_device_capabilities(device_type)
    _integer(num_pages, "num_pages", minimum=0)
    if num_pages:
        validate_cache_geometry(adapter.cache_specs, num_pages, page_size, adapter.limits.max_seq_len)
    else:
        _integer(page_size, "page_size")
        if not getattr(adapter, "supports_score_full", False):
            raise ValueError("A zero-page engine requires an adapter that supports score_full")
    max_batch_size = _integer(max_batch_size, "max_batch_size")
    if memory_budget_bytes is not None:
        _integer(memory_budget_bytes, "memory_budget_bytes")
    _integer(reserve_bytes, "reserve_bytes", minimum=0)
    adapter.check()
    maximum = max_batch_size * adapter.limits.max_seq_len
    max_batch_tokens = maximum if max_batch_tokens is None else _integer(max_batch_tokens, "max_batch_tokens")
    if max_batch_tokens > maximum:
        raise ValueError("max_batch_tokens exceeds batch/sequence capacity")
    weights = sum(prod(value.shape) * adapter.parameter_dtypes[name].itemsize
                  for name, value in adapter.parameters.items())
    kv = 2 * num_pages * page_size * adapter.cache_dtype.itemsize * sum(
        spec.num_heads * spec.head_dim for spec in adapter.cache_specs)
    bounds = {"num_pages": num_pages, "page_size": page_size}
    if getattr(adapter, "memory_depends_on_batch_size", False) is True:
        bounds["max_batch_size"] = max_batch_size
    declared = adapter.memory_requirements(**bounds)
    if not isinstance(declared, Mapping):
        raise TypeError("Adapter memory requirements must be a mapping")
    if any(not isinstance(name, str) or not name or name.strip() != name
           or value is not None and (type(value) is not int or value < 0)
           for name, value in declared.items()):
        raise ValueError("Adapter memory requirements need nonempty names and nonnegative integer bytes or None")
    # A host. declaration has explicit placement, independent of kernel names.
    # Host preparation buffers must not consume a CUDA device-memory budget.
    persistent = (("compute_weights", weights), ("kv_cache", kv),
                  *(("adapter." + name, value) for name, value in declared.items()
                    if not name.startswith("host.")))
    host_persistent = tuple(("adapter." + name, value) for name, value in declared.items()
                            if name.startswith("host."))
    parallel = adapter.parallel
    if parallel is not None:
        from ..backends.distributed import control_storage_bytes

        persistent += (("distributed_control", control_storage_bytes(parallel.group.size)),)
    token_bytes = max_batch_tokens * 8
    logits_bytes = max_batch_tokens * adapter.limits.vocab_size * adapter.output_dtype.itemsize
    call = (("input_tokens", token_bytes), ("logits", logits_bytes))
    if parallel is not None and parallel.pipeline is not None:
        # A stage may retain its received input and output until transfer retires.
        call += (("pipeline_hidden", 2 * max_batch_tokens * parallel.pipeline.hidden_size
                  * adapter.output_dtype.itemsize),)
    unknown = tuple("adapter." + name for name, value in declared.items() if value is None) + (
        "model_activations_and_workspace", *(("cache_metadata_and_dense_history",) if num_pages else ()),
        "generation_selection_workspace", "native_communication_workspace", "allocator_overhead", "weight_layout_padding",
    )
    # Production builders own topology. Inspection has no executable binding;
    # compiler serialization drops the sentinel action along with all actions.
    if parallel is not None and parallel.pipeline is not None:
        from .pipeline import build_pipeline_graph

        graph = build_pipeline_graph(parallel, _inspection_action,
                                     _inspection_action, _inspection_action, _inspection_action)
    else:
        graph = build_execution_graph(_inspection_action, _inspection_action, parallel)
    execution = describe_execution_plan({0 if parallel is None else parallel.rank: graph})
    # A greedy int64 ID can exceed a vocabulary row for very small models.
    output_bytes = max(logits_bytes, min(max_batch_size, max_batch_tokens) * 8)
    host_transfer = output_bytes + (token_bytes if device_type != "cpu" else 0)
    return InferencePlan(device_type, num_pages, page_size, max_batch_size, max_batch_tokens,
                         persistent, host_persistent, call, weights, host_transfer, unknown,
                         memory_budget_bytes, reserve_bytes, execution)


__all__ = ("InferencePlan", "plan_inference")
