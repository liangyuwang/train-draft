"""Optimizer algorithms composed from explicit computation phases."""
from .base import Optimizer
from .adamw import AdamWOptimizer
from .muon import MuonOptimizer
from .config import OptimizerConfig
from .units import OptimizerUnitLayout
from .contracts import OptimizerBenchmark
from .registry import get_optimizer, register_optimizer
from .runtime import RuntimeOptimizerConfig, OptimizerRuntimeAdmission, resolve_optimizer_config
from .distributed import (DistributedOptimizerPlan, DistributedOptimizerTask, OptimizerMicroGroup,
                          OptimizerParameterShard, OptimizerRankTransfer, OptimizerShardRoute, OptimizerTaskShard)


def list_tensor_benchmarks() -> tuple[OptimizerBenchmark, ...]:
    """Resolve operation declarations only on explicit discovery."""
    from .comparisons import list_tensor_benchmarks as discover

    return discover()


__all__ = ["Optimizer", "AdamWOptimizer", "MuonOptimizer", "OptimizerConfig", "RuntimeOptimizerConfig",
           "OptimizerRuntimeAdmission", "resolve_optimizer_config", "OptimizerUnitLayout",
           "get_optimizer", "register_optimizer", "OptimizerBenchmark", "list_tensor_benchmarks",
           "DistributedOptimizerPlan", "DistributedOptimizerTask", "OptimizerMicroGroup",
           "OptimizerParameterShard", "OptimizerRankTransfer", "OptimizerShardRoute", "OptimizerTaskShard"]
