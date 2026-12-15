"""Shared declarations. Load execution helpers only when preparing a comparison."""
from .registry import ComponentComparison


def parallel_inputs(**settings):
    from .parallel_inputs import parallel_inputs as prepare

    return prepare(**settings)


def _low_precision_inputs(**settings):
    from .low_precision import _inputs

    return _inputs(**settings)


def low_precision_comparison(base, name, *, workload=None, **options):
    """Keep the logical owner's inputs, reference and settings across physical layouts."""
    return ComponentComparison(
        name=f"{name}_low_precision", workload=f"{workload or base.workload}.low_precision",
        logical=base.workload, reference=base.reference, inputs=_low_precision_inputs, devices=("cuda",),
        defaults={**base.defaults, "hidden_size": 128, "mode": "prefill", "dtype": "bfloat16", **options},
    )
