"""Compatibility exports; implementations live in the training layer."""

from ..core._compat import resolve


__compat_exports__ = {
    'PipelineScheduleView': ('tierweave.training.planning.placement', 'PipelineScheduleView'),
    'BandwidthProfile': ('tierweave.training.planning.placement', 'BandwidthProfile'),
    'InfeasiblePlacementError': ('tierweave.training.planning.placement', 'InfeasiblePlacementError'),
    'InvocationProfile': ('tierweave.training.planning.placement', 'InvocationProfile'),
    'ParameterProfile': ('tierweave.training.planning.placement', 'ParameterProfile'),
    '_nonnegative_integer': ('tierweave.training.planning.placement', '_nonnegative_integer'),
    'ProfileModel': ('tierweave.training.planning.placement', 'ProfileModel'),
    'segment_cost': ('tierweave.training.planning.placement', 'segment_cost'),
    'streaming_buffer_bytes': ('tierweave.training.planning.placement', 'streaming_buffer_bytes'),
    'workspace_bytes': ('tierweave.training.planning.placement', 'workspace_bytes'),
    'PlacementConfig': ('tierweave.training.planning.placement', 'PlacementConfig'),
    'StagePlacement': ('tierweave.training.planning.placement', 'StagePlacement'),
    'PlacementPlan': ('tierweave.training.planning.placement', 'PlacementPlan'),
    'partition_pipeline': ('tierweave.training.planning.placement', 'partition_pipeline'),
    'search_pipeline_plans': ('tierweave.training.planning.placement', 'search_pipeline_plans'),
    'OwnerAssignment': ('tierweave.training.planning.placement', 'OwnerAssignment'),
    'assign_optimizer_owners': ('tierweave.training.planning.placement', 'assign_optimizer_owners'),
}

__all__ = (
    'PipelineScheduleView',
    'BandwidthProfile',
    'InfeasiblePlacementError',
    'InvocationProfile',
    'ParameterProfile',
    'ProfileModel',
    'segment_cost',
    'streaming_buffer_bytes',
    'workspace_bytes',
    'PlacementConfig',
    'StagePlacement',
    'PlacementPlan',
    'partition_pipeline',
    'search_pipeline_plans',
    'OwnerAssignment',
    'assign_optimizer_owners',
)


def __getattr__(name):
    return resolve(name, __compat_exports__)
