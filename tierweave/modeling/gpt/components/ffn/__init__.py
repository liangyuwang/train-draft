"""Feed-forward families and their public factories (selection slot: mlp).

Family index:
    dense.py  Dense FFN with configurable activation/gating; PyTorch and Liger.
    moe.py    Selected-top-k softmax MoE; native EP and local ScatterMoE.

Activation and expert choices stay within a family. Backend equivalence requires
matching those choices, routing semantics and parameters; see each file's index.
"""

from .dense import gelu_mlp, liger_swiglu_mlp, swiglu_mlp
from .moe import build_expert_parallel_moe, build_scattermoe

__all__ = ("gelu_mlp", "swiglu_mlp", "liger_swiglu_mlp",
           "build_expert_parallel_moe", "build_scattermoe")
