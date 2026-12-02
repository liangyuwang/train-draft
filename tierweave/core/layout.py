"""Compatibility exports; implementations live in the training layer."""

from ._compat import resolve


__compat_exports__ = {
    'ParameterLayoutSpec': ('tierweave.training.layout', 'ParameterLayoutSpec'),
    'ParameterRegion': ('tierweave.core.storage', 'ParameterRegion'),
    'PersistentBufferSpec': ('tierweave.training.layout', 'PersistentBufferSpec'),
    'BucketLayout': ('tierweave.training.layout', 'BucketLayout'),
    'OptimizerShardLayout': ('tierweave.training.layout', 'OptimizerShardLayout'),
    'BucketHierarchy': ('tierweave.training.layout', 'BucketHierarchy'),
    'BucketLayoutPlan': ('tierweave.training.layout', 'BucketLayoutPlan'),
}

__all__ = (
    'ParameterLayoutSpec',
    'ParameterRegion',
    'PersistentBufferSpec',
    'BucketLayout',
    'OptimizerShardLayout',
    'BucketHierarchy',
    'BucketLayoutPlan',
)


def __getattr__(name):
    return resolve(name, __compat_exports__)
