"""Output-head families and their public factories (slot: head).

Family index:
    linear.py  Untied, bias-free vocabulary projection returning logits.

See the family's index for its output contract; loss and sampling are external.
"""

from .linear import (linear_head, flashinfer_fp8_head, flashinfer_nvfp4_head,
                     flashinfer_fp8_quantized_head, flashinfer_nvfp4_quantized_head)

__all__ = ("linear_head", "flashinfer_fp8_head", "flashinfer_nvfp4_head",
           "flashinfer_fp8_quantized_head", "flashinfer_nvfp4_quantized_head")
