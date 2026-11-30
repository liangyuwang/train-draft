"""Pure graph composition validation; no models, training policy or execution."""

from .validation import (
    RankGraphDescription,
    describe_rank_graph,
    deterministic_topological_order,
    validate_joint_graphs,
)
from .preview import (
    ExecutionPlanPreview,
    describe_execution_plan,
)

__all__ = [
    "RankGraphDescription",
    "describe_rank_graph",
    "deterministic_topological_order",
    "validate_joint_graphs",
    "ExecutionPlanPreview",
    "describe_execution_plan",
]
