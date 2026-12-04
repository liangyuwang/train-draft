"""Shared optimizer-planning fixtures with one canonical registration module."""
from tierweave.core.communication import GroupSpec
from tierweave.core.parameter_sharding import ParameterShard
from tierweave.training.optimizers import Optimizer, OptimizerConfig, register_optimizer
from tierweave.training.optimizers.contracts import OptimizerPhaseSpec, OptimizerStateSpec
from tierweave.training.optimizers.distributed import OptimizerParameterShard
from tierweave.training.planning import plan_bucket_layout
from tierweave.training.state.layout import ParameterLayoutSpec


class _FactoredMetadataOptimizer(Optimizer):
    kind = "test.distributed_planning.factored"
    recipe = "test.distributed_planning.factored.v1"

    def state_specs(self, shape, config):
        return (OptimizerStateSpec("rows", (shape[0],)), OptimizerStateSpec("columns", (shape[1],)),
                OptimizerStateSpec("gram", (shape[0], shape[0])), OptimizerStateSpec("step", ()))

    def phases(self, config):
        return (OptimizerPhaseSpec("factor", "matrix", reads_state=True, writes_state=True),)

    def execute_phase(self, name, value, state, config, step):
        raise NotImplementedError("Metadata fixture")


register_optimizer(_FactoredMetadataOptimizer())


def fixture(*, units=("w",), axis=0, qkv=False, state_residency="cpu"):
    group = GroupSpec("tp", "tp", (0, 1))
    groups = (group, *(GroupSpec(f"replica/{rank}", "replica", (rank,)) for rank in group.ranks))
    shape = (12, 4) if qkv else (8, 4)
    parameters, bindings = [], []
    for unit in units:
        for rank in group.ranks:
            ranges = (tuple((base + rank * 2, base + rank * 2 + 2) for base in (0, 4, 8)) if qkv
                      else ((rank * (shape[axis] // 2), (rank + 1) * (shape[axis] // 2)),))
            shard = ParameterShard("weight", shape, axis, ranges)
            key = f"{unit}/storage/{rank}"
            parameters.append(ParameterLayoutSpec(key, shard.local_shape, 0, f"replica/{rank}",
                                                  optimizer_state_residency=state_residency))
            bindings.append(OptimizerParameterShard(unit, key, rank, group, shard))
    return parameters, groups, bindings


def plan(parameters, groups, bindings, **kwargs):
    configs = kwargs.pop("optimizer_configs", {binding.logical_key: OptimizerConfig() for binding in bindings})
    stages = kwargs.pop("rank_stages", {rank: 0 for group in groups for rank in group.ranks})
    return plan_bucket_layout(parameters, groups, rank_stages=stages, bucket_target_bytes=1 << 20,
        optimizer_parameter_shards=bindings, optimizer_configs=configs, **kwargs)
