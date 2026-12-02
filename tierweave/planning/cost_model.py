"""Compatibility exports; implementations live in the training layer."""

from ..core._compat import resolve


__compat_exports__ = {
    'BandwidthProfile': ('tierweave.training.planning.cost_model', 'BandwidthProfile'),
    'InvocationProfile': ('tierweave.training.planning.cost_model', 'InvocationProfile'),
    'ParameterProfile': ('tierweave.training.planning.cost_model', 'ParameterProfile'),
    'SegmentProfile': ('tierweave.training.planning.cost_model', 'SegmentProfile'),
    'SegmentCost': ('tierweave.training.planning.cost_model', 'SegmentCost'),
    'ProfileModel': ('tierweave.training.planning.cost_model', 'ProfileModel'),
    'segment_cost': ('tierweave.training.planning.cost_model', 'segment_cost'),
    'streaming_buffer_bytes': ('tierweave.training.planning.cost_model', 'streaming_buffer_bytes'),
    'workspace_bytes': ('tierweave.training.planning.cost_model', 'workspace_bytes'),
}

__all__ = (
    'BandwidthProfile',
    'InvocationProfile',
    'ParameterProfile',
    'SegmentProfile',
    'SegmentCost',
    'ProfileModel',
    'segment_cost',
    'streaming_buffer_bytes',
    'workspace_bytes',
)


def __getattr__(name):
    return resolve(name, __compat_exports__)
