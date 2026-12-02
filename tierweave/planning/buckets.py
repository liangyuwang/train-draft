"""Compatibility exports; implementations live in the training layer."""

from ..core._compat import resolve


__compat_exports__ = {
    'GroupSpec': ('tierweave.training.planning.buckets', 'GroupSpec'),
    'BucketHierarchy': ('tierweave.training.planning.buckets', 'BucketHierarchy'),
    'BucketLayout': ('tierweave.training.planning.buckets', 'BucketLayout'),
    'BucketLayoutPlan': ('tierweave.training.planning.buckets', 'BucketLayoutPlan'),
    'OptimizerShardLayout': ('tierweave.training.planning.buckets', 'OptimizerShardLayout'),
    'ParameterLayoutSpec': ('tierweave.training.planning.buckets', 'ParameterLayoutSpec'),
    'ParameterRegion': ('tierweave.training.planning.buckets', 'ParameterRegion'),
    'PersistentBufferSpec': ('tierweave.training.planning.buckets', 'PersistentBufferSpec'),
    'MemoryDomain': ('tierweave.training.planning.buckets', 'MemoryDomain'),
    'ResourceTopology': ('tierweave.training.planning.buckets', 'ResourceTopology'),
    'InfeasiblePlacementError': ('tierweave.training.planning.buckets', 'InfeasiblePlacementError'),
    '_DTYPE_WIDTH': ('tierweave.training.planning.buckets', '_DTYPE_WIDTH'),
    '_PlacementDomain': ('tierweave.training.planning.buckets', '_PlacementDomain'),
    '_placement_domain': ('tierweave.training.planning.buckets', '_placement_domain'),
    '_integer': ('tierweave.training.planning.buckets', '_integer'),
    '_regions': ('tierweave.training.planning.buckets', '_regions'),
    '_round_trip_cost': ('tierweave.training.planning.buckets', '_round_trip_cost'),
    '_complete_costs': ('tierweave.training.planning.buckets', '_complete_costs'),
    '_accumulation_groups': ('tierweave.training.planning.buckets', '_accumulation_groups'),
    'plan_bucket_layout': ('tierweave.training.planning.buckets', 'plan_bucket_layout'),
}

__all__ = (
    'plan_bucket_layout',
)


def __getattr__(name):
    return resolve(name, __compat_exports__)
