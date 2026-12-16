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


def matmul_metrics(shape, forward_macs, work, *, mode, dtype=None):
    """Convert an owner's logical MAC count to token and effective FLOP rates."""
    from ....core.comparison import Metric, token_rate

    training = mode == "training"
    factor = 3 if training else 1
    scope = "forward plus two gradient products" if training else "forward"
    definition = f"Logical {work} matmuls only, {scope}, two FLOPs per multiply-add, counted once across ranks"
    return (token_rate(shape[0] * shape[1]),
            Metric("effective_tflops", "TFLOP/s", definition,
                   amount=2 * factor * forward_macs / 1e12, kind="estimated"))
