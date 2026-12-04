"""Complete optimizer matrices retain their TP coordinates and DP ownership."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from tierweave.core.communication import GroupSpec
from tierweave.core.parameter_sharding import ParameterShard, ParameterShardingContract, declare_parameter_sharding
from tierweave.training.adapters.optimizer_sharding import collect_optimizer_parameter_shards
from tierweave.training.optimizers import Optimizer, OptimizerConfig, register_optimizer
from tierweave.training.optimizers.contracts import OptimizerPhaseSpec, OptimizerStateSpec
from tierweave.training.optimizers.distributed import OptimizerParameterShard
from tierweave.training.planning import plan_bucket_layout
from tierweave.training.planning.profiles import InfeasiblePlacementError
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


class DistributedOptimizerPlanningTests(unittest.TestCase):
    def test_row_column_and_fused_qkv_restore_full_shape_and_preserve_regions(self):
        for axis, qkv in ((0, False), (1, False), (0, True)):
            with self.subTest(axis=axis, qkv=qkv):
                parameters, groups, bindings = fixture(axis=axis, qkv=qkv)
                result = plan(parameters, groups, bindings)
                task, = result.optimizer_plan.tasks
                self.assertEqual(task.shape, bindings[0].shard.global_shape)
                self.assertEqual([item.shard.ranges for item in task.shards], [item.shard.ranges for item in bindings])
                self.assertEqual(task.math_plan.parameter_shape, task.shape)
                self.assertEqual(task.state_bytes, task.numel * 4)
                self.assertTrue(all(item.state_names == () and item.optimizer_unit == "w" for item in result.parameters))
                self.assertFalse(any(buffer.kind == "state" for buffer in result.buffers))
                self.assertEqual(sum(result.state_bytes_by_rank.values()), task.numel * 8)
                self.assertEqual(result.to_dict()["schema_version"], 9)

    def test_no_implicit_algorithm_selection_or_unit_inference(self):
        parameters, groups, bindings = fixture()
        result = plan(parameters, groups, bindings, optimizer_configs={})
        self.assertIsNone(result.optimizer_plan)
        self.assertTrue(all(item.state_names == ("momentum",) for item in result.parameters))
        result = plan(parameters, groups, bindings, optimizer_configs={"w": OptimizerConfig(kind="adamw")})
        self.assertEqual(result.optimizer_plan.tasks[0].math_plan.algorithm, "adamw")
        self.assertEqual(result.optimizer_plan.tasks[0].state_bytes, 32 * 8)

    def test_non_parameter_shaped_states_use_their_true_geometry(self):
        parameters, groups, bindings = fixture()
        result = plan(parameters, groups, bindings,
                      optimizer_configs={"w": OptimizerConfig(kind=_FactoredMetadataOptimizer.kind)})
        task, = result.optimizer_plan.tasks
        self.assertEqual(task.state_bytes, (8 + 4 + 8 * 8 + 1) * 4)
        self.assertEqual(task.transient_bytes, 32 * 8 + task.state_bytes)
        self.assertEqual(sum(result.state_bytes_by_rank.values()), 32 * 4 + task.state_bytes)
        with self.assertRaisesRegex(InfeasiblePlacementError, "complete optimizer unit"):
            plan(parameters, groups, bindings, optimizer_configs={"w": task.optimizer},
                 state_memory_limits={0: 64 + task.state_bytes - 1, 1: 64 + task.state_bytes - 1})

    def test_full_unit_host_assignment_and_transport_are_deterministic(self):
        parameters, groups, bindings = fixture(units=("a", "b", "c"))
        first = plan(parameters, groups, bindings)
        second = plan(list(reversed(parameters)), tuple(reversed(groups)), list(reversed(bindings)))
        self.assertEqual(first.signature, second.signature)
        self.assertEqual({task.host_rank for task in first.optimizer_plan.tasks}, {0, 1})
        microgroup, = first.optimizer_plan.microgroups
        for route in microgroup.routes:
            sender = microgroup.rank_transfers[route.owner_rank]
            receiver = microgroup.rank_transfers[route.host_rank]
            self.assertLessEqual(route.send_offset + route.numel, sender.send_numel)
            self.assertLessEqual(route.receive_offset + route.numel, receiver.receive_numel)
        for rank, transfer in microgroup.rank_transfers.items():
            rank_index = microgroup.group.ranks.index(rank)
            for peer_index, peer in enumerate(microgroup.group.ranks):
                self.assertEqual(transfer.send_splits[peer_index],
                                 microgroup.rank_transfers[peer].receive_splits[rank_index])
        self.assertIs(first.optimizer_plan.task_by_id, first.optimizer_plan.task_by_id)
        self.assertIs(first.optimizer_plan.signature, first.optimizer_plan.signature)
        self.assertIs(first.optimizer_plan.parameter_shards_by_rank[0]["a/storage/0"],
                      next(binding for binding in bindings if binding.rank == 0 and binding.logical_key == "a"))

    def test_transport_soft_limit_never_splits_a_complete_matrix(self):
        parameters, groups, bindings = fixture(units=("a", "b"))
        result = plan(parameters, groups, bindings, optimizer_group_bytes=1)
        self.assertEqual(len(result.optimizer_plan.microgroups), 2)
        self.assertTrue(all(len(group.tasks) == 1 and group.numel == 32 for group in result.optimizer_plan.microgroups))

    def test_task_routing_cannot_silently_swap_original_coordinates(self):
        parameters, groups, bindings = fixture()
        result = plan(parameters, groups, bindings)
        task, = result.optimizer_plan.tasks
        swapped = replace(task, shards=(replace(task.shards[0], shard=task.shards[1].shard),
                                        replace(task.shards[1], shard=task.shards[0].shard)))
        group = replace(result.optimizer_plan.microgroups[0], tasks=(swapped,))
        with self.assertRaisesRegex(ValueError, "coordinates differ"):
            replace(result.optimizer_plan, tasks=(swapped,), microgroups=(group,))

    def test_each_microgroup_balances_work_before_cumulative_host_load(self):
        _, groups, _ = fixture()
        group = groups[0]
        parameters, bindings = [], []
        # Global LPT followed by lexical grouping places (a,b) on one host
        # and (c,d) on the other, despite balanced total work. Group-local LPT
        # instead pairs the two large matrices, then the two small matrices.
        for unit, rows in (("a", 16), ("b", 2), ("c", 14), ("d", 4)):
            for rank in group.ranks:
                shard = ParameterShard("weight", (rows, 4), 0, ((rank * rows // 2, (rank + 1) * rows // 2),))
                key = f"{unit}/{rank}"
                parameters.append(ParameterLayoutSpec(key, shard.local_shape, 0, f"replica/{rank}"))
                bindings.append(OptimizerParameterShard(unit, key, rank, group, shard))
        result = plan(parameters, groups, bindings, optimizer_group_bytes=120 * 4)
        microgroups = result.optimizer_plan.microgroups
        self.assertEqual([tuple(task.unit_key for task in item.tasks) for item in microgroups], [("a", "c"), ("d", "b")])
        self.assertTrue(all({task.host_rank for task in item.tasks} == {0, 1} for item in microgroups))
        self.assertEqual(result.optimizer_plan.signature,
            plan(list(reversed(parameters)), tuple(reversed(groups)), list(reversed(bindings)),
                 optimizer_group_bytes=120 * 4).optimizer_plan.signature)

    def test_reported_transient_peak_includes_all_group_tasks_and_transport(self):
        parameters, groups, bindings = fixture(units=("a", "b", "c", "d"))
        result = plan(parameters, groups, bindings)
        microgroup, = result.optimizer_plan.microgroups
        for rank in microgroup.group.ranks:
            expected = (microgroup.rank_transfers[rank].send_numel + microgroup.rank_transfers[rank].receive_numel) * 4
            expected += sum(task.transient_bytes for task in microgroup.tasks if task.host_rank == rank)
            self.assertEqual(result.optimizer_plan.transient_bytes_by_rank[rank], expected)
            self.assertEqual(microgroup.transient_bytes_by_rank[rank], expected)

    def test_capacity_counts_complete_state_and_device_residency(self):
        parameters, groups, bindings = fixture(state_residency="device")
        with self.assertRaisesRegex(InfeasiblePlacementError, "complete optimizer unit"):
            plan(parameters, groups, bindings, state_memory_limits={0: 100, 1: 100})
        result = plan(parameters, groups, bindings, state_memory_limits={0: 192, 1: 64})
        task, = result.optimizer_plan.tasks
        self.assertEqual(task.host_rank, 0)
        self.assertEqual(result.state_bytes_by_rank, {0: 192, 1: 64})
        self.assertEqual(result.device_bytes_by_rank[0], 16 * 2 + 16 * 4 + 32 * 4)

    def test_gaps_overlaps_missing_replicas_and_wrong_shapes_reject(self):
        parameters, groups, bindings = fixture()
        bad = replace(bindings[1], shard=ParameterShard("weight", (8, 4), 0, ((3, 7),)))
        with self.assertRaisesRegex(ValueError, "exactly without overlap"):
            plan(parameters, groups, [bindings[0], bad])
        with self.assertRaisesRegex(ValueError, "complete global axis"):
            plan(parameters[:1], groups, bindings[:1])
        bad = replace(bindings[1], shard=ParameterShard("weight", (8, 4), 0, ((4, 7),)))
        with self.assertRaisesRegex(ValueError, "incompatible local storage"):
            plan(parameters, groups, [bindings[0], bad])
        with self.assertRaisesRegex(ValueError, "explicit TP shard"):
            plan(parameters, groups, [], optimizer_configs={"missing": OptimizerConfig()})

    def test_dp_owners_can_span_forward_tp_groups_and_hsdp_copies_remain_complete(self):
        world = GroupSpec("world", "world", (0, 1, 2, 3))
        tps = (GroupSpec("tp/0", "tp", (0, 1)), GroupSpec("tp/1", "tp", (2, 3)))
        dps = (GroupSpec("dp/0", "replica", (0, 2)), GroupSpec("dp/1", "replica", (1, 3)))
        parameters, bindings = [], []
        for index, dp in enumerate(dps):
            key = f"w/{index}"
            shard = ParameterShard("w", (8, 4), 0, ((index * 4, (index + 1) * 4),))
            parameters.append(ParameterLayoutSpec(key, shard.local_shape, 0, dp.name, owner_rank=(0 if index == 0 else 3)))
            for rank in dp.ranks:
                bindings.append(OptimizerParameterShard("w", key, rank, tps[rank // 2], shard))
        result = plan(parameters, (*tps, *dps, world), bindings)
        task, = result.optimizer_plan.tasks
        self.assertEqual(tuple(shard.owner_rank for shard in task.shards), (0, 3))
        self.assertEqual(task.group, world)
        partitions = {dp.name: tuple(GroupSpec(f"{dp.name}/{rank}", "optimizer", (rank,)) for rank in dp.ranks) for dp in dps}
        result = plan(parameters, (*tps, *dps, world), bindings, optimizer_shard_groups=partitions)
        self.assertEqual(len(result.optimizer_plan.tasks), 2)
        self.assertEqual({shard.owner_rank for task in result.optimizer_plan.tasks for shard in task.shards}, {0, 1, 2, 3})
        self.assertTrue(all(len(task.shards) == 2 for task in result.optimizer_plan.tasks))
        with self.assertRaisesRegex(ValueError, "cover every actual parameter replica"):
            plan(parameters, (*tps, *dps, world), bindings[:-1])

    def test_hosts_stay_in_pipeline_stage_and_all_collective_ranks_need_engines(self):
        parameters, groups, bindings = fixture()
        world = GroupSpec("world", "world", (0, 1, 2))
        groups = tuple(group for group in groups if group.name != "tp") + (world,)
        with self.assertRaisesRegex(ValueError, "participating engines"):
            plan(parameters, groups, bindings)
        groups += (GroupSpec("replica/2", "replica", (2,)),)
        parameters.append(ParameterLayoutSpec("other-stage", (1,), 1, "replica/2", state_names=()))
        result = plan(parameters, groups, bindings, rank_stages={0: 0, 1: 0, 2: 1})
        self.assertIn(result.optimizer_plan.tasks[0].host_rank, (0, 1))
        self.assertEqual(result.optimizer_plan.microgroups[0].rank_transfers[2].send_numel, 0)


class OptimizerShardAdapterTests(unittest.TestCase):
    class Module:
        def __init__(self, values):
            self.values = values

        def named_parameters(self, remove_duplicate=False):
            return iter(self.values.items())

    def test_explicit_storage_keys_and_aliases_preserve_original_logical_identity(self):
        weight, bias = SimpleNamespace(shape=(4, 4)), SimpleNamespace(shape=(4,))
        module = self.Module({"block.weight": weight, "alias": weight, "bias": bias})
        group = GroupSpec("tp", "tp", (3, 9))
        declare_parameter_sharding(module, ParameterShardingContract(group, 1, (
            ParameterShard("block.weight", (8, 4), 0, ((4, 8),)),
            ParameterShard("alias", (8, 4), 0, ((4, 8),)), ParameterShard("bias", (4,)))))
        result = collect_optimizer_parameter_shards(module, {"block.weight": "arbitrary-key", "alias": "arbitrary-key", "bias": "bias"})
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0].logical_key, result[0].store_key, result[0].rank), ("block.weight", "arbitrary-key", 9))
        self.assertEqual(collect_optimizer_parameter_shards(module)[0].store_key, "block.weight")
        with self.assertRaisesRegex(ValueError, "Aliases"):
            collect_optimizer_parameter_shards(module, {"block.weight": "one", "alias": "two", "bias": "bias"})


if __name__ == "__main__":
    unittest.main()
