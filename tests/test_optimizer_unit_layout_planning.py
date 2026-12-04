"""Independent matrix units keep the same math across TP layouts and DP owners."""
from dataclasses import replace
import unittest

from tierweave.core.communication import GroupSpec
from tierweave.core.parameter_sharding import ParameterShard
from tierweave.training.optimizers import OptimizerConfig, OptimizerUnitLayout
from tierweave.training.optimizers.distributed import OptimizerParameterShard
from tierweave.training.state.layout import ParameterLayoutSpec
from tests.optimizer_task_fixtures import _FactoredMetadataOptimizer, fixture, plan


class OptimizerUnitLayoutPlanningTests(unittest.TestCase):
    def test_layout_describes_fixed_global_units_and_validates_boundaries(self):
        rows, columns = OptimizerUnitLayout(0, 2), OptimizerUnitLayout(1, 2)
        self.assertEqual(rows.batch_shape((12, 4)), (6, 2, 4))
        self.assertEqual(columns.batch_shape((12, 4)), (2, 12, 2))
        self.assertTrue(rows.is_local(ParameterShard("w", (12, 4))))
        self.assertTrue(rows.is_local(ParameterShard("w", (12, 4), 0, ((0, 2), (4, 6), (8, 10)))))
        self.assertFalse(rows.is_local(ParameterShard("w", (12, 4), 0, ((0, 3),))))
        self.assertFalse(rows.is_local(ParameterShard("w", (12, 4), 1, ((0, 2),))))
        for axis, size in ((2, 2), (True, 2), (0, 0), (1, True)):
            with self.subTest(axis=axis, size=size), self.assertRaises(ValueError):
                OptimizerUnitLayout(axis, size)
        for shape in ((3, 4), (2, 3, 4), (0, 4)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                rows.batch_shape(shape)

    def test_row_column_and_fused_qkv_batch_whole_local_heads(self):
        for axis, qkv in ((0, False), (1, False), (0, True)):
            with self.subTest(axis=axis, qkv=qkv):
                parameters, groups, bindings = fixture(axis=axis, qkv=qkv)
                layout = OptimizerUnitLayout(axis, 2)
                result = plan(parameters, groups, bindings, optimizer_unit_layouts={"w": layout})
                self.assertEqual(len(result.optimizer_plan.tasks), 2)
                self.assertEqual(result.optimizer_plan.groups, ())
                self.assertEqual(result.to_dict()["schema_version"], 9)
                for task in result.optimizer_plan.tasks:
                    shard, = task.shards
                    self.assertTrue(task.is_local)
                    self.assertFalse(task.needs_communication)
                    self.assertEqual(task.host_rank, shard.owner_rank)
                    self.assertEqual(task.shape, shard.shard.local_shape)
                    self.assertEqual(task.math_shape, layout.batch_shape(task.shape))
                    self.assertEqual(task.math_plan.parameter_shape, task.math_shape)
                    self.assertEqual(task.state_bytes, task.numel * 4)
                    self.assertEqual(task.layout_conversion_bytes, task.numel * 4)
                    self.assertEqual(task.transient_bytes, task.numel * 12 + task.layout_conversion_bytes)
                    self.assertEqual(shard.shard.global_shape, bindings[0].shard.global_shape)
                for group in result.optimizer_plan.microgroups:
                    self.assertTrue(group.is_local)
                    self.assertEqual({task.host_rank for task in group.tasks}, {group.tasks[0].host_rank})
                    self.assertEqual(group.transient_bytes_by_rank[group.tasks[0].host_rank],
                                     sum(task.transient_bytes for task in group.tasks))
                self.assertEqual(sum(result.state_bytes_by_rank.values()),
                                 sum(parameter.numel for parameter in parameters) * 8)

    def test_cut_heads_or_different_shard_axis_use_whole_assembly(self):
        for axis, width in ((0, 8), (1, 2)):
            parameters, groups, bindings = fixture(axis=axis)
            layout = OptimizerUnitLayout(0, width)
            result = plan(parameters, groups, bindings, optimizer_unit_layouts={"w": layout})
            task, = result.optimizer_plan.tasks
            self.assertFalse(task.is_local)
            self.assertTrue(task.needs_communication)
            self.assertEqual(task.shape, (8, 4))
            self.assertEqual(task.math_shape, layout.batch_shape((8, 4)))
            self.assertEqual(len(task.shards), 2)
            self.assertEqual(result.optimizer_plan.groups, (groups[0],))

    def test_uneven_numbers_of_whole_heads_remain_local(self):
        parameters, groups, bindings = fixture()
        for rank, region in enumerate(((0, 2), (2, 8))):
            shard = ParameterShard("weight", (8, 4), 0, (region,))
            parameters[rank] = replace(parameters[rank], shape=shard.local_shape)
            bindings[rank] = replace(bindings[rank], shard=shard)
        result = plan(parameters, groups, bindings, optimizer_unit_layouts={"w": OptimizerUnitLayout(0, 2)})
        self.assertEqual([task.math_shape for task in result.optimizer_plan.tasks], [(1, 2, 4), (3, 2, 4)])

    def test_tp_one_uses_the_same_math_without_a_new_singleton_group(self):
        replica = GroupSpec("replicas", "replica", (0, 1))
        shard = ParameterShard("weight", (8, 4))
        parameters = [ParameterLayoutSpec("w", (8, 4), 0, replica.name)]
        bindings = [OptimizerParameterShard("w", "w", rank, replica, shard) for rank in replica.ranks]
        result = plan(parameters, (replica,), bindings, optimizer_unit_layouts={"w": OptimizerUnitLayout(0, 2)})
        task, = result.optimizer_plan.tasks
        self.assertTrue(task.is_local)
        self.assertEqual(task.math_shape, (4, 2, 4))
        self.assertEqual(task.group, replica)
        self.assertEqual(task.host_rank, result.buckets[0].owner_rank)
        self.assertEqual(result.optimizer_plan.groups, ())
        whole = plan(parameters, (replica,), bindings)
        self.assertTrue(whole.optimizer_plan.tasks[0].is_local)
        self.assertEqual(whole.optimizer_plan.tasks[0].math_shape, (8, 4))
        self.assertEqual(whole.optimizer_plan.groups, ())

    def test_hsdp_copies_preserve_owner_and_compare_only_the_same_heads(self):
        world = GroupSpec("world", "world", (0, 1, 2, 3))
        tps = (GroupSpec("tp/0", "tp", (0, 1)), GroupSpec("tp/1", "tp", (2, 3)))
        dps = (GroupSpec("dp/0", "replica", (0, 2)), GroupSpec("dp/1", "replica", (1, 3)))
        parameters, bindings = [], []
        for index, dp in enumerate(dps):
            shard = ParameterShard("w", (8, 4), 0, ((index * 4, (index + 1) * 4),))
            key = f"w/{index}"
            parameters.append(ParameterLayoutSpec(key, shard.local_shape, 0, dp.name, owner_rank=dp.ranks[-1]))
            bindings.extend(OptimizerParameterShard("w", key, rank, tps[rank // 2], shard) for rank in dp.ranks)
        partitions = {dp.name: tuple(GroupSpec(f"{dp.name}/{rank}", "optimizer", (rank,)) for rank in dp.ranks) for dp in dps}
        result = plan(parameters, (*tps, *dps, world), bindings, optimizer_shard_groups=partitions,
                      optimizer_unit_layouts={"w": OptimizerUnitLayout(0, 2)})
        self.assertEqual(len(result.optimizer_plan.tasks), 4)
        self.assertEqual({task.host_rank for task in result.optimizer_plan.tasks}, {0, 1, 2, 3})
        self.assertEqual(len({task.replica_key for task in result.optimizer_plan.tasks}), 2)
        for key_tasks in result.optimizer_plan.tasks_by_key.values():
            self.assertEqual(len({task.replica_key for task in key_tasks}), 1)
            self.assertEqual({task.copy_index for task in key_tasks}, {0, 1})
        self.assertTrue(all(len(task.group.ranks) == 2 for task in result.optimizer_plan.tasks))

    def test_local_microgroup_budget_is_bounded_and_host_specific(self):
        parameters, groups, bindings = fixture(units=("a", "b"))
        layouts = {name: OptimizerUnitLayout(0, 2) for name in ("a", "b")}
        result = plan(parameters, groups, bindings, optimizer_unit_layouts=layouts, optimizer_group_bytes=1)
        self.assertEqual(len(result.optimizer_plan.microgroups), 4)
        self.assertTrue(all(len(group.tasks) == 1 for group in result.optimizer_plan.microgroups))
        reverse = plan(list(reversed(parameters)), tuple(reversed(groups)), list(reversed(bindings)),
                       optimizer_unit_layouts=layouts, optimizer_group_bytes=1)
        self.assertEqual(result.signature, reverse.signature)

    def test_local_union_must_cover_global_parameter_without_overlap_or_tampering(self):
        parameters, groups, bindings = fixture()
        result = plan(parameters, groups, bindings, optimizer_unit_layouts={"w": OptimizerUnitLayout(0, 2)})
        original = result.optimizer_plan
        first, second = original.tasks
        with self.assertRaisesRegex(ValueError, "complete global axis"):
            replace(original, tasks=(first,), microgroups=(replace(original.microgroups[0], tasks=(first,)),))
        duplicate = replace(first, id=first.id + "/duplicate")
        with self.assertRaisesRegex(ValueError, "exactly without overlap"):
            replace(original, tasks=(*original.tasks, duplicate), microgroups=(
                replace(original.microgroups[0], tasks=(first, duplicate)), original.microgroups[1]))
        swapped = (replace(first, shards=(replace(first.shards[0], shard=second.shards[0].shard),)),
                   replace(second, shards=(replace(second.shards[0], shard=first.shards[0].shard),)))
        with self.assertRaisesRegex(ValueError, "coordinates differ"):
            replace(original, tasks=swapped, microgroups=tuple(
                replace(group, tasks=(task,)) for group, task in zip(original.microgroups, swapped)))

    def test_layout_requires_explicit_selection_and_batch_capable_optimizer(self):
        parameters, groups, bindings = fixture()
        with self.assertRaisesRegex(ValueError, "subset"):
            plan(parameters, groups, bindings, optimizer_unit_layouts={"missing": OptimizerUnitLayout(0, 2)})
        with self.assertRaisesRegex(ValueError, "independent matrix batches"):
            plan(parameters, groups, bindings, optimizer_unit_layouts={"w": OptimizerUnitLayout(0, 2)},
                 optimizer_configs={"w": OptimizerConfig(kind=_FactoredMetadataOptimizer.kind)})
        with self.assertRaisesRegex(TypeError, "OptimizerUnitLayout"):
            plan(parameters, groups, bindings, optimizer_unit_layouts={"w": (0, 2)})


if __name__ == "__main__":
    unittest.main()
