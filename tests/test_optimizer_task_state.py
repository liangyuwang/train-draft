"""Host-owned full state, shard commits, and same-layout checkpoint boundaries."""
from copy import deepcopy
from dataclasses import replace
import importlib.util
import unittest

from tierweave.core import GroupSpec, ParameterShard, TaskContext
from tierweave.runtime import Residency
from tierweave.training import ParameterSpec, ParameterStore
from tierweave.training.optimizers import Optimizer, OptimizerConfig, get_optimizer, register_optimizer
from tierweave.training.optimizers.contracts import OptimizerStateSpec, OptimizerPhaseSpec
from tierweave.training.optimizers.distributed import OptimizerParameterShard
from tierweave.training.optimizers.distributed import DistributedOptimizerPlan, OptimizerMicroGroup
from tierweave.training.planning import plan_bucket_layout
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.state.buffers import buffer_slot_layouts


class _TaskStateOptimizer(Optimizer):
    kind = "test.task_state_geometry"
    recipe = "test.task_state_geometry.v1"

    def state_specs(self, shape, config):
        return (OptimizerStateSpec("momentum", shape), OptimizerStateSpec("rows", (shape[0],)))

    def phases(self, config):
        return (OptimizerPhaseSpec("update", "matrix", reads_state=True, writes_state=True),)

    def execute_phase(self, name, value, state, config, step):
        momentum = .8 * state["momentum"] + .2 * value
        rows = .7 * state["rows"] + .3 * value.square().mean(-1)
        return momentum / (1 + rows.sqrt()[:, None]), {"momentum": momentum, "rows": rows}


register_optimizer(_TaskStateOptimizer())


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class OptimizerTaskStateTests(unittest.TestCase):
    def make_stores(self, *, state_where="cpu", master_where="cpu", kind="muon"):
        import torch

        config = OptimizerConfig(kind=kind, lr=.03, weight_decay=.1, orthogonal_dtype="float32")
        algorithm = get_optimizer(config)
        whole = torch.arange(15, dtype=torch.float32).reshape(5, 3) / 10
        initial = {"left": whole[:2].clone(), "right": whole[2:].clone()}
        tp = GroupSpec("tp", "tp", (0, 1))
        dp = tuple(GroupSpec(f"dp/{rank}", "dp", (rank,)) for rank in range(2))
        parameters, bindings = [], []
        residency = "resident" if master_where == "device" else "streamed"
        for rank, (key, (start, stop)) in enumerate(zip(initial, ((0, 2), (2, 5)))):
            shape = tuple(initial[key].shape)
            parameters.append(ParameterLayoutSpec(key, shape, 0, dp[rank].name,
                dtype="float32", residency=residency, state_names=algorithm.plan(shape, config).state_names,
                master_weight_residency=master_where, optimizer_state_residency=state_where))
            bindings.append(OptimizerParameterShard("weight", key, rank, tp,
                ParameterShard("weight", (5, 3), 0, ((start, stop),))))
        plan = plan_bucket_layout(parameters, (*dp, tp), rank_stages={0: 0, 1: 0}, bucket_target_bytes=64,
            optimizer_parameter_shards=bindings, optimizer_configs={"weight": config})
        specs = {key: ParameterSpec(key, optimizer=config, dtype="float32", residency=Residency(residency),
                 master_weight_residency=master_where, optimizer_state_residency=state_where) for key in initial}
        stores = tuple(ParameterStore.from_plan(plan, specs, initial, device="cpu", rank=rank)
                       for rank in range(2))
        for store in stores:
            self.addCleanup(store.close)
            store.configure_slots(1, 1)
        return stores, plan.optimizer_plan.tasks[0], whole, config

    def publish(self, stores, task, direction, version):
        ctx = TaskContext("test", {}, None)
        for shard in task.shards:
            store = stores[shard.owner_rank]
            pieces = [direction.narrow(shard.shard.axis, start, stop - start)
                      for start, stop in shard.shard.ranges]
            import torch
            local = torch.cat(pieces, dim=shard.shard.axis)
            store.apply_task_shard(shard.key, local, version, ctx)
            mirror = store.copy_task_shard_master(shard.key, version + 1, ctx)
            store.prepare_task_shard_publication(shard.key, version + 1, mirror)
            bucket = store.layout_plan.bucket_for_parameter(shard.key)
            if bucket.device_publication:
                self.assertIsNone(mirror)
                tensor = store.prepare_device_bucket_publication(bucket.id, version + 1, ctx)
                store.commit_device_bucket_publication(bucket.id, version + 1, tensor)
            elif bucket.residency == "streamed":
                store.commit_local_bucket_publication(bucket.id, version + 1)
            else:
                staging = store.publication_stage_bucket(bucket.id, version + 1)
                tensor = store.load_publication_bucket(staging, ctx)
                staging.release()
                store.commit_local_bucket_publication(bucket.id, version + 1, tensor)

    def test_full_host_state_and_sharded_updates_match_complete_reference(self):
        import torch

        for state_where in ("cpu", "device"):
            for master_where in ("cpu", "device"):
                with self.subTest(state=state_where, master=master_where):
                    stores, task, weight, config = self.make_stores(state_where=state_where, master_where=master_where)
                    host = stores[task.host_rank]
                    self.assertEqual(sum(len(store.optimizer_unit_states) for store in stores), 1)
                    self.assertTrue(all(not entry.optimizer_state for store in stores for entry in store.entries.values()))
                    algorithm = get_optimizer(config)
                    state = algorithm.initial_state(weight, config)
                    for step in range(2):
                        gradient = torch.linspace(-1, 1, 15).reshape(5, 3) + .1 * step
                        direction, state = algorithm.update_direction(gradient * .4, state, config, step + 1)
                        algorithm.apply_master_(weight, direction, config)
                        ctx = TaskContext("test", {}, None)
                        candidate = host.compute_task(task.id, gradient, .4, step, ctx)
                        torch.testing.assert_close(candidate.direction, direction)
                        self.assertEqual(host.optimizer_unit_states[task.id].optimizer_step, step)
                        self.publish(stores, task, candidate.direction, step)
                        host.copy_task_candidate(candidate, ctx)
                        host.commit_task(candidate)
                        self.assertIsNone(candidate.direction)
                        self.assertFalse(candidate.states)
                        for store in stores:
                            store.finish_optimizer_tasks(step + 1, updated=True)
                            store.begin_step(step + 1)
                        actual = torch.cat([stores[s.owner_rank].entries[s.key].master for s in task.shards])
                        torch.testing.assert_close(actual, weight)
                        torch.testing.assert_close(host.optimizer_unit_states[task.id].states["momentum"], state["momentum"])

    def test_discard_preserves_authoritative_state_and_checkpoint_requires_drained(self):
        import torch

        stores, task, _, _ = self.make_stores()
        host = stores[task.host_rank]
        before = host.state_dict()
        candidate = host.compute_task(task.id, torch.ones(task.shape), 1., 0, TaskContext("test", {}, None))
        with self.assertRaisesRegex(RuntimeError, "candidates"):
            host.state_dict()
        with self.assertRaisesRegex(RuntimeError, "outstanding"):
            host.compute_task(task.id, torch.ones(task.shape), 1., 0, TaskContext("test", {}, None))
        host.discard_task(candidate)
        after = host.state_dict()
        self.assertEqual(before["optimizer_tasks"][task.id]["optimizer_step"], 0)
        torch.testing.assert_close(before["optimizer_tasks"][task.id]["states"]["momentum"],
                                   after["optimizer_tasks"][task.id]["states"]["momentum"])

    def test_factored_state_roundtrip_and_validation_before_writes(self):
        import torch

        stores, task, _, _ = self.make_stores(kind=_TaskStateOptimizer.kind)
        host = stores[task.host_rank]
        state = host.optimizer_unit_states[task.id]
        self.assertEqual(state.states["rows"].shape, (5,))
        candidate = host.compute_task(task.id, torch.ones(task.shape), 1., 0, TaskContext("test", {}, None))
        self.publish(stores, task, candidate.direction, 0)
        host.copy_task_candidate(candidate, TaskContext("copy", {}, None))
        host.commit_task(candidate)
        for store in stores:
            store.finish_optimizer_tasks(1, updated=True)
        checkpoint = host.state_dict()
        self.assertEqual(checkpoint["format_version"], 3)
        state.states["rows"].zero_()
        host.load_state_dict(checkpoint)
        torch.testing.assert_close(state.states["rows"], checkpoint["optimizer_tasks"][task.id]["states"]["rows"])
        bad = deepcopy(checkpoint)
        key = next(iter(bad["parameters"]))
        bad["parameters"][key]["master"].fill_(900)
        bad["optimizer_tasks"][task.id]["states"]["rows"] = torch.ones(2)
        before = host.entries[key].master.clone()
        with self.assertRaisesRegex(ValueError, "task tensor"):
            host.load_state_dict(bad)
        torch.testing.assert_close(host.entries[key].master, before)
        bad = deepcopy(checkpoint)
        bad["optimizer_task_plan"] = ("changed",)
        with self.assertRaisesRegex(ValueError, "topology"):
            host.load_state_dict(bad)

    def test_no_update_epoch_preserves_optimizer_step(self):
        stores, task, _, _ = self.make_stores()
        for store in stores:
            for bucket in store.buckets.values():
                store.prepare_unchanged_bucket_publication(bucket.id, 1)
                store.commit_local_bucket_publication(bucket.id, 1)
            store.finish_optimizer_tasks(1, updated=False)
            store.begin_step(1)
        state = stores[task.host_rank].optimizer_unit_states[task.id]
        self.assertEqual((state.version, state.optimizer_step), (1, 0))

    def test_legacy_local_store_rejects_factored_state(self):
        import torch

        store = ParameterStore("cpu")
        self.addCleanup(store.close)
        with self.assertRaisesRegex(ValueError, "same-shape"):
            store.register(ParameterSpec("weight", optimizer=OptimizerConfig(kind=_TaskStateOptimizer.kind)),
                           torch.ones(5, 3))

    def test_state_replacement_is_rejected_at_step_boundary(self):
        stores, task, _, _ = self.make_stores()
        host = stores[task.host_rank]
        state = host.optimizer_unit_states[task.id]
        original = state.states["momentum"]
        state.states["momentum"] = original.clone()
        with self.assertRaisesRegex(ValueError, "geometry or storage"):
            host.begin_step(0)
        state.states["momentum"] = original
        host.begin_step(0)

    def test_task_slots_include_full_state_and_bound_cpu_leases(self):
        stores, task, _, _ = self.make_stores()
        host = stores[task.host_rank]
        layouts, device = host._slot_layouts(1, 1, ())
        self.assertEqual(layouts["optimizer_task_states"], ({"float32": 15}, 1))
        self.assertIn("optimizer_task_directions", layouts)
        self.assertIn("optimizer_task_compute", device)
        self.assertEqual(layouts["optimizer_in"][0]["float32"], 0)
        self.assertEqual(layouts["optimizer_out"][0]["float32"], 0)

    def test_cpu_gradient_device_master_mirrors_outlive_microgroup_window(self):
        stores, task, _, _ = self.make_stores(master_where="device")
        rank = 0
        original_bucket = next(iter(stores[rank].buckets.values()))
        original_key = original_bucket.keys[0]
        tasks, buckets, parameters = [], [], {}
        for index in range(3):
            keys = {shard.key: f"{shard.key}/{index}" for shard in task.shards}
            tasks.append(replace(task, id=f"task/{index}", unit_key=f"weight/{index}",
                shards=tuple(replace(shard, key=keys[shard.key]) for shard in task.shards)))
            key = keys[original_key]
            buckets.append(replace(original_bucket, id=f"bucket/{index}", keys=(key,),
                regions=tuple(replace(region, key=key) for region in original_bucket.regions),
                gradient_residency="cpu"))
            parameters[key] = (original_bucket.numel, "float32", "resident", ())
        bindings = tuple(replace(binding, logical_key=f"weight/{index}", store_key=f"{binding.store_key}/{index}")
            for index in range(3) for binding in stores[rank].optimizer_plan.parameter_shards)
        plan = DistributedOptimizerPlan(tuple(tasks), tuple(
            OptimizerMicroGroup(f"micro/{index}", (item,), item.group) for index, item in enumerate(tasks)), bindings)
        host, _ = buffer_slot_layouts(parameters, buckets, rank, 1, 1,
            optimizer_task_keys=tuple(parameters), optimizer_task_plan=plan)
        self.assertEqual(host["optimizer_task_masters"], ({"float32": original_bucket.numel}, 3))

    def test_runtime_config_changes_are_rejected_before_state_or_master_writes(self):
        import torch

        stores, task, _, _ = self.make_stores()
        host = stores[task.host_rank]
        key = next(iter(host.entries))
        entry = host.entries[key]
        original = entry.spec
        entry.spec = replace(original, optimizer=replace(original.optimizer, momentum=.5))
        try:
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                host.compute_task(task.id, torch.ones(task.shape), 1., 0, TaskContext("compute", {}, None))
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                host.apply_task_shard(key, torch.ones_like(entry.master), 0, TaskContext("apply", {}, None))
            self.assertEqual(entry.master_version, 0)
        finally:
            entry.spec = original


if __name__ == "__main__":
    unittest.main()
