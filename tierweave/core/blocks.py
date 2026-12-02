"""Compatibility imports for training blocks; weight views remain shared."""

from .weights import WeightView
from ._compat import resolve as _resolve


__compat_exports__ = {
    'BlockCommunication': ('tierweave.training.block_contracts', 'BlockCommunication'),
    'BlockPlan': ('tierweave.training.block_contracts', 'BlockPlan'),
    'GradientSink': ('tierweave.training.block_contracts', 'GradientSink'),
    'ForwardState': ('tierweave.training.block_contracts', 'ForwardState'),
    'Block': ('tierweave.training.block_contracts', 'Block'),
    'Invocation': ('tierweave.training.block_contracts', 'Invocation'),
}

__all__ = (
    'WeightView',
    'BlockCommunication',
    'BlockPlan',
    'GradientSink',
    'ForwardState',
    'Block',
    'Invocation',
)


def __getattr__(name: str):
    return _resolve(name, __compat_exports__)
