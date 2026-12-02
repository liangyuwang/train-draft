"""Compatibility exports; implementations live in the training layer."""

from ..core._compat import resolve


__compat_exports__ = {
    'InfeasiblePlacementError': ('tierweave.training.planning.profiles', 'InfeasiblePlacementError'),
    '_nonnegative_integer': ('tierweave.training.planning.profiles', '_nonnegative_integer'),
    '_nonnegative_seconds': ('tierweave.training.planning.profiles', '_nonnegative_seconds'),
    'ParameterProfile': ('tierweave.training.planning.profiles', 'ParameterProfile'),
    'InvocationProfile': ('tierweave.training.planning.profiles', 'InvocationProfile'),
    'BandwidthProfile': ('tierweave.training.planning.profiles', 'BandwidthProfile'),
}

__all__ = (
    'InfeasiblePlacementError',
    'ParameterProfile',
    'InvocationProfile',
    'BandwidthProfile',
)


def __getattr__(name):
    return resolve(name, __compat_exports__)
