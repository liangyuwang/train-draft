"""Pure placement and ownership planning from explicit profiles."""

from .profiles import BandwidthProfile, InfeasiblePlacementError, InvocationProfile, ParameterProfile
from .placement import (
    OwnerAssignment,
    PlacementConfig,
    PlacementPlan,
    StagePlacement,
    assign_optimizer_owners,
    partition_pipeline,
    search_pipeline_plans,
)
from .buckets import DEFAULT_BUCKET_TARGET_BYTES, DEFAULT_OPTIMIZER_GROUP_BYTES, plan_bucket_layout
from .sharded_windows import ShardedWeightPlan, ShardedWeightPlanner, ShardedWeightWindow
from .virtual_pipeline import (
    PipelineRankMemory, PipelineSearchLimitError, VirtualPipelineConfig, VirtualPipelinePlan,
    evaluate_virtual_pipeline, partition_virtual_pipeline, search_virtual_pipeline_plans,
)

__all__ = [
    "BandwidthProfile",
    "DEFAULT_BUCKET_TARGET_BYTES",
    "DEFAULT_OPTIMIZER_GROUP_BYTES",
    "InfeasiblePlacementError",
    "InvocationProfile",
    "OwnerAssignment",
    "ParameterProfile",
    "PlacementConfig",
    "PlacementPlan",
    "ShardedWeightPlan",
    "ShardedWeightPlanner",
    "ShardedWeightWindow",
    "StagePlacement",
    "assign_optimizer_owners",
    "partition_pipeline",
    "search_pipeline_plans",
    "plan_bucket_layout",
    "PipelineRankMemory",
    "PipelineSearchLimitError",
    "VirtualPipelineConfig",
    "VirtualPipelinePlan",
    "evaluate_virtual_pipeline",
    "partition_virtual_pipeline",
    "search_virtual_pipeline_plans",
]
