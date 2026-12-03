"""Step input/output and compiled-plan records, without engine lifecycle.

Microbatch/StepResult carry execution values; CompiledStep owns the graph and
wire metadata. This module never imports the engine package.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping
from ...core.communication import CommunicationCall
from ...core.graph import TaskContext, TaskGraph
from ...runtime.executor import ExecutionResult
from ..pipeline.common import PipelineGraphPlan
from .joint import JointCommunicationPlan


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
class Microbatch:
    input: Any
    target: Any = None



@dataclass(frozen=True)
class StepResult:
    version: int
    # Sum of this rank's loss_fn outputs multiplied by the supplied loss_scale.
    local_loss: float
    execution: ExecutionResult


__all__ = ('CompiledStep', 'Microbatch', 'StepResult')
