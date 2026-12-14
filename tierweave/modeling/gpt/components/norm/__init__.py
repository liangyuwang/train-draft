"""Normalization families and their public factories (slot: norm).

Family index:
    rms.py  RMSNorm: reference, native PyTorch and Liger implementations.
    benchmark.py  Local RMSNorm comparisons for training, prefill and decode.

The default is rms_norm. See rms.py for math, casting differences and limits.
"""

from .rms import liger_rms_norm, rms_norm, torch_rms_norm

__all__ = ("rms_norm", "torch_rms_norm", "liger_rms_norm")
