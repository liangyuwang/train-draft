"""Training configuration and step results, independent of engine lifecycle.

The engine module re-exports these names for existing imports and checkpoints.
These records do not construct executors, stores or process groups.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from ..core.communication import CommunicationCall, ParallelLayout, as_parallel_topology
from ..core.graph import TaskContext, TaskGraph
from .parameter_contracts import ParameterPlacement
from ..core.pipeline_layout import PipelineLayout, normalize_pipeline_chunks
from .schedule_contracts import normalize_stage_costs
from ..core.tensors import TensorSpec
from ..runtime.executor import ExecutionResult
from .joint_schedule import JointCommunicationPlan
from .pipeline_common import PipelineGraphPlan
from .options import engine_option_default, validate_engine_options


@dataclass(frozen=True)
class Microbatch:
    input: Any
    target: Any = None


@dataclass(frozen=True)
class EngineConfig:
    prefetch_depth: int = engine_option_default("prefetch_depth")
    optimizer_window: int = engine_option_default("optimizer_window")
    check_finite: bool = engine_option_default("check_finite")
    max_grad_norm: float | None = engine_option_default("max_grad_norm")
    max_retained_bytes: int | None = engine_option_default("max_retained_bytes")
    grad_transfer_window: int = engine_option_default("grad_transfer_window")
    coalescing_mode: str = engine_option_default("coalescing_mode")
    coalescing_max_ops: int = engine_option_default("coalescing_max_ops")
    coalescing_max_bytes: int = engine_option_default("coalescing_max_bytes")

    def __post_init__(self) -> None:
        values = validate_engine_options({
            "prefetch_depth": self.prefetch_depth,
            "optimizer_window": self.optimizer_window,
            "check_finite": self.check_finite,
            "max_grad_norm": self.max_grad_norm,
            "max_retained_bytes": self.max_retained_bytes,
            "grad_transfer_window": self.grad_transfer_window,
            "coalescing_mode": self.coalescing_mode,
            "coalescing_max_ops": self.coalescing_max_ops,
            "coalescing_max_bytes": self.coalescing_max_bytes,
        })
        for name, value in values.items():
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class PipelineConfig:
    """Global metadata shared by every rank; model modules remain stage-local.

    The registry contains every unique parameter, its one pipeline stage,
    actual replica group and complete-unit owner. Boundary shapes describe one
    local microbatch. Cross-stage shared parameter replication is rejected.

    With virtual_chunks > 1, stages are logical: chunk * physical_PP + stage.
    chunks[global_rank][chunk] lists that chunk's invocation IDs in forward
    order. Every rank hosts the same number of nonempty chunks of whole blocks;
    its flat invocation list is their concatenation. Physical groups are unchanged.
    """

    boundaries: tuple[TensorSpec, ...]
    parameters: tuple[ParameterPlacement, ...]
    gradient_boundaries: tuple[TensorSpec, ...] | None = None
    virtual_chunks: int | None = None
    chunks: tuple[tuple[tuple[str, ...], ...], ...] = ()
    layout: PipelineLayout | None = None
    stage_costs: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        if self.layout is not None and not isinstance(self.layout, PipelineLayout):
            raise TypeError("layout must be a PipelineLayout")
        virtual_chunks = self.virtual_chunks
        if virtual_chunks is None:
            virtual_chunks = self.layout.virtual_chunks if self.layout is not None else 1
        chunks = normalize_pipeline_chunks(virtual_chunks, self.chunks)
        if self.layout is not None:
            if virtual_chunks != self.layout.virtual_chunks or (chunks and chunks != self.layout.chunks):
                raise ValueError("Legacy chunk settings differ from the supplied PipelineLayout")
            chunks = self.layout.chunks
        if virtual_chunks > 1 and not chunks:
            raise ValueError("VPP requires an explicit chunk registry for every rank")
        boundaries = tuple(self.boundaries)
        parameters = tuple(self.parameters)
        gradients = tuple(self.gradient_boundaries) if self.gradient_boundaries is not None else boundaries
        if any(not isinstance(spec, TensorSpec) for spec in (*boundaries, *gradients)):
            raise TypeError("Pipeline boundaries must be TensorSpec values")
        if not parameters or any(not isinstance(spec, ParameterPlacement) for spec in parameters):
            raise ValueError("Pipeline parameters require a nonempty ParameterPlacement registry")
        if len({spec.key for spec in parameters}) != len(parameters):
            raise ValueError("Parameter registry keys must be unique across pipeline stages")
        if len(gradients) != len(boundaries) or any(a.shape != g.shape for a, g in zip(boundaries, gradients)):
            raise ValueError("Activation and gradient boundary shapes must match")
        if any(a.dtype != g.dtype for a, g in zip(boundaries, gradients)):
            raise ValueError(
                "Functional stages produce input gradients in the activation dtype; "
                "different wire dtypes require a custom StageGraphLowerer with explicit casts"
            )
        object.__setattr__(self, "boundaries", boundaries)
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "gradient_boundaries", gradients)
        object.__setattr__(self, "virtual_chunks", virtual_chunks)
        object.__setattr__(self, "chunks", chunks)
        object.__setattr__(self, "stage_costs", normalize_stage_costs(self.stage_costs, len(boundaries) + 1))

    def resolve_layout(self, topology: ParallelLayout) -> PipelineLayout:
        """Resolve legacy inputs once, or consume the planner's exact layout."""
        topology = as_parallel_topology(topology)
        if self.layout is not None:
            if self.layout.topology != topology:
                raise ValueError("Pipeline layout topology differs from the communicator")
            layout = self.layout
        else:
            layout = PipelineLayout(topology, self.virtual_chunks, self.chunks)
        if len(self.boundaries) != layout.logical_stages - 1:
            raise ValueError("Boundary count must equal logical PP degree minus one")
        return layout

    def signature(self, layout: PipelineLayout) -> tuple[Any, ...]:
        """Certify resolved semantics independently of legacy/new input syntax."""
        return (layout, self.boundaries, self.gradient_boundaries, self.parameters, self.stage_costs)


@dataclass(frozen=True)
class CompiledStep:
    graph: TaskGraph
    result_id: str
    manifest: tuple[CommunicationCall, ...]
    pipeline_plan: PipelineGraphPlan | None = None
    joint_plan: JointCommunicationPlan | None = None
    certificate: tuple[Any, ...] = ()
    # Trusted DP tensor accessors; arbitrary user actions are never captured
    # inside a collective coalescing context.
    collective_inputs: Mapping[str, Callable[[TaskContext], Any]] = field(default_factory=dict, repr=False, compare=False)
    coalescing_settings: tuple[str, int, int] = ("off", 8, 1048576)
    coalescing_candidates: tuple[tuple[int, ...], ...] = ()
    coalescing_batches: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class StepResult:
    version: int
    # Sum of this rank's loss_fn outputs multiplied by the supplied loss_scale.
    local_loss: float
    execution: ExecutionResult


