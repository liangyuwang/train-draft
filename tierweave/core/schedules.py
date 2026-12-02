"""Compatibility imports for training schedule views."""

from ._compat import resolve as _resolve


__compat_exports__ = {
    'ScheduledOperation': ('tierweave.training.schedule_contracts', 'ScheduledOperation'),
    'PipelineScheduleView': ('tierweave.training.schedule_contracts', 'PipelineScheduleView'),
    'VirtualPipelineScheduleView': ('tierweave.training.schedule_contracts', 'VirtualPipelineScheduleView'),
}

__all__ = (
    'ScheduledOperation',
    'PipelineScheduleView',
    'VirtualPipelineScheduleView',
)


def __getattr__(name: str):
    return _resolve(name, __compat_exports__)
