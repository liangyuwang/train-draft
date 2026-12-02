"""Compatibility imports for the functional training adapter."""

from ..core._compat import resolve as _resolve


__compat_exports__ = {
    'ForwardRecord': ('tierweave.training.adapters.functional', 'ForwardRecord'),
    'FunctionalBlock': ('tierweave.training.adapters.functional', 'FunctionalBlock'),
}

__all__ = (
    'ForwardRecord',
    'FunctionalBlock',
)


def __getattr__(name: str):
    return _resolve(name, __compat_exports__)
