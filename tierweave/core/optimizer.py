"""Compatibility imports for training-owned contracts."""

from ._compat import resolve as _resolve


__compat_exports__ = {
    'OptimizerStateSpec': ('tierweave.training.optimizer_contracts', 'OptimizerStateSpec'),
    'OptimizerPhaseSpec': ('tierweave.training.optimizer_contracts', 'OptimizerPhaseSpec'),
    'OptimizerPlan': ('tierweave.training.optimizer_contracts', 'OptimizerPlan'),
}

__all__ = (
    'OptimizerStateSpec',
    'OptimizerPhaseSpec',
    'OptimizerPlan',
)


def __getattr__(name: str):
    return _resolve(name, __compat_exports__)
