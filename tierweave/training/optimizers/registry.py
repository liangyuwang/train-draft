"""Explicit algorithm registration; an existing identifier cannot be replaced."""
from __future__ import annotations

import re

from .adamw import AdamWOptimizer
from .base import Optimizer
from .config import OptimizerConfig
from .muon import MuonOptimizer
from .catalog import add_algorithm, find_algorithm


def register_optimizer(optimizer: Optimizer) -> None:
    if not isinstance(optimizer, Optimizer):
        raise TypeError("Registered optimizers must implement Optimizer")
    if not isinstance(optimizer.kind, str) or not optimizer.kind or optimizer.kind.strip() != optimizer.kind:
        raise ValueError("Optimizer kind must be nonempty text without surrounding whitespace")
    if not isinstance(optimizer.recipe, str) or re.search(r"[.@/:-]v?[0-9][A-Za-z0-9_.+-]*$", optimizer.recipe) is None:
        raise ValueError("Optimizer recipe must be a versioned identifier")
    add_algorithm(optimizer.kind, optimizer)


def get_optimizer(config: OptimizerConfig) -> Optimizer:
    return find_algorithm(config.kind)


register_optimizer(AdamWOptimizer())
register_optimizer(MuonOptimizer())
