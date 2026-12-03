"""Feed-forward families and their public factories (selection slot: mlp).

Family index:
    dense.py  Dense FFN with configurable activation/gating; PyTorch and Liger.
    moe.py    Selected-top-k softmax MoE; native EP, ScatterMoE, SonicMoE,
              DeepEP + DeepGEMM and FlashComm.

Activation and expert choices stay within a family. Backend equivalence requires
matching those choices, routing semantics and parameters; see each file's index.
"""

from .dense import gelu_mlp, liger_swiglu_mlp, swiglu_mlp
from .moe import (
    build_expert_parallel_moe, build_scattermoe, build_sonicmoe,
    build_deep_ep_deepgemm_moe, build_flash_comm_moe,
)

__all__ = ("gelu_mlp", "swiglu_mlp", "liger_swiglu_mlp",
           "build_expert_parallel_moe", "build_scattermoe", "build_sonicmoe",
           "build_deep_ep_deepgemm_moe", "build_flash_comm_moe")
