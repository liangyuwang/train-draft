"""Model components and mathematical implementations.

The historical FunctionalBlock adapter is loaded only when explicitly requested;
its training behavior is implemented in tierweave.training.adapters.
"""

from ..core._compat import resolve as _resolve
from .communication import ParallelGroup
from .gpt import GPTBuilder, GPTComponents, GPTConfig, build_gpt, register_component, use_components


__compat_exports__ = {
    'ForwardRecord': ('tierweave.training.adapters.functional', 'ForwardRecord'),
    'FunctionalBlock': ('tierweave.training.adapters.functional', 'FunctionalBlock'),
}

__all__ = (
    'ParallelGroup',
    'GPTConfig',
    'GPTBuilder',
    'GPTComponents',
    'build_gpt',
    'register_component',
    'use_components',
    'ForwardRecord',
    'FunctionalBlock',
)


def __getattr__(name: str):
    return _resolve(name, __compat_exports__)
