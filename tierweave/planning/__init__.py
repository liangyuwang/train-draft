"""Compatibility exports; implementations live in the training layer."""

from ..core._compat import resolve


__compat_exports__ = {
    'BandwidthProfile': ('tierweave.training.planning', 'BandwidthProfile'),
    'InfeasiblePlacementError': ('tierweave.training.planning', 'InfeasiblePlacementError'),
    'InvocationProfile': ('tierweave.training.planning', 'InvocationProfile'),
    'ParameterProfile': ('tierweave.training.planning', 'ParameterProfile'),
    'OwnerAssignment': ('tierweave.training.planning', 'OwnerAssignment'),
    'PlacementConfig': ('tierweave.training.planning', 'PlacementConfig'),
    'PlacementPlan': ('tierweave.training.planning', 'PlacementPlan'),
    'StagePlacement': ('tierweave.training.planning', 'StagePlacement'),
    'assign_optimizer_owners': ('tierweave.training.planning', 'assign_optimizer_owners'),
    'partition_pipeline': ('tierweave.training.planning', 'partition_pipeline'),
    'search_pipeline_plans': ('tierweave.training.planning', 'search_pipeline_plans'),
    'plan_bucket_layout': ('tierweave.training.planning', 'plan_bucket_layout'),
    'PipelineRankMemory': ('tierweave.training.planning', 'PipelineRankMemory'),
    'PipelineSearchLimitError': ('tierweave.training.planning', 'PipelineSearchLimitError'),
    'VirtualPipelineConfig': ('tierweave.training.planning', 'VirtualPipelineConfig'),
    'VirtualPipelinePlan': ('tierweave.training.planning', 'VirtualPipelinePlan'),
    'evaluate_virtual_pipeline': ('tierweave.training.planning', 'evaluate_virtual_pipeline'),
    'partition_virtual_pipeline': ('tierweave.training.planning', 'partition_virtual_pipeline'),
    'search_virtual_pipeline_plans': ('tierweave.training.planning', 'search_virtual_pipeline_plans'),
}

__all__ = (
    'BandwidthProfile',
    'InfeasiblePlacementError',
    'InvocationProfile',
    'OwnerAssignment',
    'ParameterProfile',
    'PlacementConfig',
    'PlacementPlan',
    'StagePlacement',
    'assign_optimizer_owners',
    'partition_pipeline',
    'search_pipeline_plans',
    'plan_bucket_layout',
    'PipelineRankMemory',
    'PipelineSearchLimitError',
    'VirtualPipelineConfig',
    'VirtualPipelinePlan',
    'evaluate_virtual_pipeline',
    'partition_virtual_pipeline',
    'search_virtual_pipeline_plans',
)


def __getattr__(name):
    return resolve(name, __compat_exports__)
