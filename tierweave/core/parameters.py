"""Compatibility imports for training-owned contracts."""

from ._compat import resolve as _resolve


__compat_exports__ = {
    'ParameterPlacement': ('tierweave.training.parameter_contracts', 'ParameterPlacement'),
}

__all__ = (
    'ParameterPlacement',
)


def __getattr__(name: str):
    return _resolve(name, __compat_exports__)
