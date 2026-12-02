"""Compatibility exports; implementations live in the training layer."""

from ..core._compat import resolve


__compat_exports__ = {
    'ParallelLayout': ('tierweave.training.planning.virtual_pipeline', 'ParallelLayout'),
    'as_parallel_topology': ('tierweave.training.planning.virtual_pipeline', 'as_parallel_topology'),
    'PipelineLayout': ('tierweave.training.planning.virtual_pipeline', 'PipelineLayout'),
    'VirtualPipelineScheduleView': ('tierweave.training.planning.virtual_pipeline', 'VirtualPipelineScheduleView'),
    'BandwidthProfile': ('tierweave.training.planning.virtual_pipeline', 'BandwidthProfile'),
    'InfeasiblePlacementError': ('tierweave.training.planning.virtual_pipeline', 'InfeasiblePlacementError'),
    'InvocationProfile': ('tierweave.training.planning.virtual_pipeline', 'InvocationProfile'),
    'ParameterProfile': ('tierweave.training.planning.virtual_pipeline', 'ParameterProfile'),
    '_nonnegative_integer': ('tierweave.training.planning.virtual_pipeline', '_nonnegative_integer'),
    'ProfileModel': ('tierweave.training.planning.virtual_pipeline', 'ProfileModel'),
    'segment_cost': ('tierweave.training.planning.virtual_pipeline', 'segment_cost'),
    'streaming_buffer_bytes': ('tierweave.training.planning.virtual_pipeline', 'streaming_buffer_bytes'),
    'workspace_bytes': ('tierweave.training.planning.virtual_pipeline', 'workspace_bytes'),
    'PipelineSearchLimitError': ('tierweave.training.planning.virtual_pipeline', 'PipelineSearchLimitError'),
    'VirtualPipelineConfig': ('tierweave.training.planning.virtual_pipeline', 'VirtualPipelineConfig'),
    'PipelineRankMemory': ('tierweave.training.planning.virtual_pipeline', 'PipelineRankMemory'),
    'VirtualPipelinePlan': ('tierweave.training.planning.virtual_pipeline', 'VirtualPipelinePlan'),
    '_ScheduleFactory': ('tierweave.training.planning.virtual_pipeline', '_ScheduleFactory'),
    '_Problem': ('tierweave.training.planning.virtual_pipeline', '_Problem'),
    '_combination_at': ('tierweave.training.planning.virtual_pipeline', '_combination_at'),
    '_candidates': ('tierweave.training.planning.virtual_pipeline', '_candidates'),
    'evaluate_virtual_pipeline': ('tierweave.training.planning.virtual_pipeline', 'evaluate_virtual_pipeline'),
    'partition_virtual_pipeline': ('tierweave.training.planning.virtual_pipeline', 'partition_virtual_pipeline'),
    'search_virtual_pipeline_plans': ('tierweave.training.planning.virtual_pipeline', 'search_virtual_pipeline_plans'),
}

__all__ = (
    'ParallelLayout',
    'as_parallel_topology',
    'PipelineLayout',
    'VirtualPipelineScheduleView',
    'BandwidthProfile',
    'InfeasiblePlacementError',
    'InvocationProfile',
    'ParameterProfile',
    'ProfileModel',
    'segment_cost',
    'streaming_buffer_bytes',
    'workspace_bytes',
    'PipelineSearchLimitError',
    'VirtualPipelineConfig',
    'PipelineRankMemory',
    'VirtualPipelinePlan',
    'evaluate_virtual_pipeline',
    'partition_virtual_pipeline',
    'search_virtual_pipeline_plans',
)


def __getattr__(name):
    return resolve(name, __compat_exports__)
