"""Batched independent-unit state matches explicit per-matrix Muon updates."""
from copy import deepcopy
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.core import GroupSpec, ParameterShard, TaskContext
from tierweave.runtime import Residency
from tierweave.runtime.backends.device import DeviceCapabilities
from tierweave.training import ParameterSpec, ParameterStore
from tierweave.training.compilation.optimizer_tasks import collective_schedule, collective_token, lower_optimizer_tasks
from tierweave.training.optimizers import OptimizerConfig, OptimizerUnitLayout, get_optimizer
from tierweave.training.optimizers.distributed import OptimizerParameterShard
from tierweave.training.planning import plan_bucket_layout
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.state.snapshots import _tensor_fingerprint


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class OptimizerUnitStateTests(unittest.TestCase):
    def make_stores(self, *, axis=0, tp_size=2, qkv=False, split_units=False, state_where="cpu"):
        import torch

        width, block = 8, 2
        shape = (width * (3 if qkv else 1), 5) if axis == 0 else (5, width)
        weight = torch.linspace(-.4, .6, shape[0] * shape[1]).reshape(shape)
        config = OptimizerConfig(kind="muon", lr=.03, weight_decay=.1, momentum=.8,
                                 ns_steps=2, orthogonal_dtype="float32")
        layout = OptimizerUnitLayout(axis, block)
        tp = GroupSpec("tp", "tp", tuple(range(tp_size)))
        dp = tuple(GroupSpec(f"dp/{rank}", "dp", (rank,)) for rank in range(tp_size))
        parameters, bindings, initial = [], [], {}
        for rank in range(tp_size):
            key = f"weight/tp/{rank}"
            if tp_size == 1:
                shard = ParameterShard("weight", shape)
            else:
                start, stop = rank * width // tp_size, (rank + 1) * width // tp_size
                if split_units:
                    start, stop = ((0, 3), (3, width))[rank]
                offsets = (0, width, 2 * width) if qkv else (0,)
                shard = ParameterShard("weight", shape, axis,
                                       tuple((start + offset, stop + offset) for offset in offsets))
            initial[key] = self.local(weight, shard)
            parameters.append(ParameterLayoutSpec(key, shard.local_shape, 0, dp[rank].name,
                dtype="float32", residency="streamed", state_names=(),
                optimizer_state_residency=state_where))
            bindings.append(OptimizerParameterShard("weight", key, rank, tp, shard))
        plan = plan_bucket_layout(parameters, (*dp, tp), rank_stages=dict.fromkeys(range(tp_size), 0),
            bucket_target_bytes=64, optimizer_parameter_shards=bindings,
            optimizer_configs={"weight": config}, optimizer_unit_layouts={"weight": layout})
        specs = {key: ParameterSpec(key, optimizer=config, dtype="float32", residency=Residency.STREAMED,
                                  optimizer_state_residency=state_where) for key in initial}
        stores = tuple(ParameterStore.from_plan(plan, specs, initial, device="cpu", rank=rank)
                       for rank in range(tp_size))
        for store in stores:
            self.addCleanup(store.close)
            store.configure_slots(1, 1)
        return stores, plan.optimizer_plan, weight, config, layout

    @staticmethod
    def local(value, shard):
        import torch

        return (value.clone() if shard.axis is None else torch.cat([
            value.narrow(shard.axis, start, stop - start) for start, stop in shard.ranges], dim=shard.axis))

    @staticmethod
    def publish(store, key, direction, version, ctx):
        store.apply_task_shard(key, direction, version, ctx)
        store.prepare_task_shard_publication(key, version + 1, None)
        bucket = store.layout_plan.bucket_for_parameter(key)
        store.commit_local_bucket_publication(bucket.id, version + 1)

    def run_reference(self, stores, plan, weight, config, layout, steps=3):
        import torch

        algorithm = get_optimizer(config)
        matrices = tuple(weight.split(layout.block_size, dim=layout.axis))
        states = [algorithm.initial_state(matrix, config) for matrix in matrices]
        for step in range(steps):
            gradient = torch.sin(torch.arange(weight.numel()).reshape(weight.shape) * .13 + step * .2)
            expected_direction = torch.empty_like(weight)
            for index, matrix in enumerate(matrices):
                matrix_gradient = gradient.narrow(layout.axis, index * layout.block_size, layout.block_size)
                direction, states[index] = algorithm.update_direction(matrix_gradient * .4, states[index], config, step + 1)
                expected_direction.narrow(layout.axis, index * layout.block_size, layout.block_size).copy_(direction)
                algorithm.apply_master_(matrix, direction, config)
            for task in plan.tasks:
                host = stores[task.host_rank]
                task_gradient = self.local(gradient, task.shards[0].shard) if task.local else gradient
                reference = self.local(expected_direction, task.shards[0].shard) if task.local else expected_direction
                ctx = TaskContext("compute", {}, None)
                candidate = host.compute_task(task.id, task_gradient, .4, step, ctx)
                self.assertEqual(tuple(candidate.direction.shape), task.shape)
                torch.testing.assert_close(candidate.direction, reference, atol=2e-6, rtol=2e-5)
                for shard in task.shards:
                    direction = candidate.direction if task.local else self.local(candidate.direction, shard.shard)
                    self.publish(stores[shard.owner_rank], shard.key, direction, step, ctx)
                host.copy_task_candidate(candidate, ctx)
                host.commit_task(candidate)
                head_indices = range(len(matrices))
                if task.local and task.shards[0].shard.axis is not None:
                    head_indices = [index for start, stop in task.shards[0].shard.ranges
                                    for index in range(start // layout.block_size, stop // layout.block_size)]
                expected_state = torch.stack([states[index]["momentum"] for index in head_indices])
                torch.testing.assert_close(host.optimizer_unit_states[task.id].states["momentum"], expected_state)
            for store in stores:
                store.finish_optimizer_tasks(step + 1, updated=True)
                store.begin_step(step + 1)
            for task in plan.tasks:
                for shard in task.shards:
                    torch.testing.assert_close(stores[shard.owner_rank].entries[shard.key].master,
                                               self.local(weight, shard.shard), atol=2e-6, rtol=2e-5)

    def test_local_batched_qkv_and_output_match_per_head_reference_across_tp(self):
        for axis, qkv in ((0, True), (1, False)):
            for tp_size in (1, 2, 4):
                for state_where in ("cpu", "device"):
                    with self.subTest(axis=axis, tp=tp_size, state=state_where):
                        stores, plan, weight, config, layout = self.make_stores(
                            axis=axis, qkv=qkv, tp_size=tp_size, state_where=state_where)
                        self.assertTrue(all(task.local for task in plan.tasks))
                        self.assertEqual(len(plan.tasks), tp_size)
                        self.run_reference(stores, plan, weight, config, layout)

    def test_split_heads_use_global_batch_with_same_per_head_reference(self):
        for axis in (0, 1):
            with self.subTest(axis=axis):
                stores, plan, weight, config, layout = self.make_stores(axis=axis, split_units=True)
                self.assertEqual(len(plan.tasks), 1)
                self.assertFalse(plan.tasks[0].local)
                self.run_reference(stores, plan, weight, config, layout)

    def test_local_slots_exclude_transport_but_include_candidate_and_cpu_state(self):
        for axis in (0, 1):
            stores, plan, _, _, _ = self.make_stores(axis=axis)
            for task in plan.tasks:
                with self.subTest(axis=axis, rank=task.host_rank):
                    host, device = stores[task.host_rank]._slot_layouts(1, 1, ())
                    self.assertEqual(host["optimizer_task_states"], ({"float32": task.numel}, 1))
                    self.assertEqual(host["optimizer_task_directions"], ({"float32": task.numel}, 1))
                    # Gradient, direction, candidate momentum, CPU momentum input;
                    # strided unit directions may also need a canonical-layout copy.
                    self.assertEqual(device["optimizer_task_compute"],
                                     ({"float32": task.numel * 5}, 1))
                    self.assertEqual(task.transient_bytes, task.numel * 16)

    def test_cpu_masters_receive_local_and_scattered_directions_with_pageable_staging(self):
        import torch

        for split in (False, True):
            with self.subTest(split=split):
                stores, plan, _, _, _ = self.make_stores(split_units=split)
                group = plan.microgroups[0]
                self.assertEqual(group.is_local, not split)
                task = group.tasks[0]
                store = stores[task.host_rank]
                shard = next(shard for shard in task.shards if shard.owner_rank == store.rank)
                actions = {}

                def add(name, lane, action, dependencies, **kwargs):
                    actions[name] = action
                    return name

                orders = {collective_token(group, phase): i for i, (group, phase) in
                          enumerate(collective_schedule(plan, 1))}
                # Exercise a device with D2H and a pageable host pool using CPU tensors.
                with patch("tierweave.runtime.backends.device._DEVICE_CAPABILITIES",
                           {"cpu": DeviceCapabilities("cpu", False, ("h2d", "d2h"))}):
                    lower_optimizer_tasks(plan, store=store, communicator=None, add=add, orders=orders, window=1,
                        begin_id="begin", reductions={}, acceptance_id=None, reader_releases={},
                        commit_dependencies=(), optimizer_dependencies=(), version=lambda ctx: 0,
                        device_publication_keys=frozenset())
                prefix = f"optimizer_task/{group.id}"
                candidate = store.compute_task(task.id, torch.ones(task.shape), 1., 0, TaskContext("compute", {}, None))
                direction = candidate.direction if group.is_local else self.local(candidate.direction, shard.shard)
                values = {prefix + "/compute": {task.id: candidate}, prefix + "/scatter": direction.flatten()}
                copied = actions[prefix + "/copy"](TaskContext("copy", values, None))
                staged = copied.directions[shard.key]
                self.assertEqual(copied.host_directions.slot_group, "optimizer_task_directions")
                self.assertFalse(staged.is_pinned())
                self.assertNotEqual(staged.data_ptr(), direction.data_ptr())
                torch.testing.assert_close(staged, direction)
                actions[prefix + "/retire"](TaskContext("retire", {prefix + "/copy": copied}, None))
                self.assertEqual(store.pool.active_leases, 0)

    def test_revoked_batch_semantics_rejects_state_allocation_and_direct_compute(self):
        import torch

        stores, plan, _, config, _ = self.make_stores()
        task = plan.tasks[0]
        host = stores[task.host_rank]
        state = host.optimizer_unit_states[task.id]
        before = state.states["momentum"].clone()
        fresh = ParameterStore("cpu", rank=task.host_rank)
        self.addCleanup(fresh.close)
        with patch.object(get_optimizer(config), "supports_independent_matrix_batches", False):
            with self.assertRaisesRegex(ValueError, "matrix-batch semantics"):
                fresh._configure_optimizer_tasks(plan)
            self.assertFalse(fresh.optimizer_unit_states)
            with self.assertRaisesRegex(ValueError, "matrix-batch semantics"):
                host.compute_task(task.id, torch.ones(task.shape), 1., 0, TaskContext("compute", {}, None))
            self.assertFalse(host._optimizer_task_candidates)
            self.assertEqual((state.version, state.optimizer_step), (0, 0))
            torch.testing.assert_close(state.states["momentum"], before)
        candidate = host.compute_task(task.id, torch.ones(task.shape), 1., 0, TaskContext("compute", {}, None))
        host.discard_task(candidate)
        torch.testing.assert_close(state.states["momentum"], before)

    def test_checkpoint_distinguishes_local_head_batches_and_keeps_batch_state_shape(self):
        import torch

        stores, plan, weight, config, layout = self.make_stores(axis=1)
        self.run_reference(stores, plan, weight, config, layout, steps=1)
        checkpoints = [store.state_dict() for store in stores]
        packets = [(None, {key: saved["version"] for key, saved in checkpoint["parameters"].items()}, {},
            {task_id: (saved["version"], saved["optimizer_step"], tuple(
                (name, _tensor_fingerprint(value)) for name, value in sorted(saved["states"].items())))
             for task_id, saved in checkpoint["optimizer_tasks"].items()},
            {key: saved["optimizer_step"] for key, saved in checkpoint["parameters"].items()},
            checkpoint["optimizer_task_plan"], "exact") for checkpoint in checkpoints]
        for store, checkpoint in zip(stores, checkpoints):
            with self.subTest(rank=store.rank):
                store._communicator = SimpleNamespace(groups=SimpleNamespace(
                    exchange_cpu_metadata=Mock(return_value=packets), cpu_world_barrier=Mock()))
                for state in store.optimizer_unit_states.values():
                    state.states["momentum"].zero_()
                store.load_state_dict(checkpoint)
                for task_id, state in store.optimizer_unit_states.items():
                    torch.testing.assert_close(state.states["momentum"], checkpoint["optimizer_tasks"][task_id]["states"]["momentum"])
                store._communicator = None
                bad = deepcopy(checkpoint)
                task_id = next(iter(bad["optimizer_tasks"]))
                saved = bad["optimizer_tasks"][task_id]["states"]
                saved["momentum"] = saved["momentum"].reshape(plan.task_by_id[task_id].shape)
                with self.assertRaisesRegex(ValueError, "task tensor"):
                    store.load_state_dict(bad)
                bad = deepcopy(checkpoint)
                bad["optimizer_task_plan"] = ("different unit layout",)
                with self.assertRaisesRegex(ValueError, "topology"):
                    store.load_state_dict(bad)
