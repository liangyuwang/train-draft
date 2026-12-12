"""Step-bound optimizer values reach every compute and master-commit path."""
from dataclasses import replace
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core import TaskContext
from tierweave.core.step_context import StepContext, bind_step_context
from tierweave.training import ParameterSpec, ParameterStore
from tierweave.training.optimizers import OptimizerConfig, RuntimeOptimizerConfig, get_optimizer


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class RuntimeOptimizerStateTests(unittest.TestCase):
    def configs(self, kind):
        values = (
            dict(lr=.07, weight_decay=.3, momentum=.2, nesterov=False, ns_steps=1, eps=.02),
            dict(lr=.006, weight_decay=.05, momentum=.75, nesterov=True, ns_steps=3, eps=3.),
        ) if kind == "muon" else (
            dict(lr=.07, weight_decay=.3, beta1=.2, beta2=.7, eps=.02),
            dict(lr=.006, weight_decay=.05, beta1=.75, beta2=.95, eps=.1),
        )
        base = RuntimeOptimizerConfig(kind=kind, orthogonal_dtype="float32",
            bindings={field: f"optim.{field}" for field in values[0]})
        effective = tuple(OptimizerConfig(kind=kind, orthogonal_dtype="float32", **value)
                          for value in values)
        return base, effective

    def context(self, base, effective, version):
        return TaskContext("runtime-optimizer", {}, None, bindings=SimpleNamespace(
            optimizer_configs={id(base): effective},
            step_context=StepContext(version, "train", {})))

    def publish(self, store, version, ctx):
        bucket = store.bucket_order[0]
        if store.buckets[bucket].device_publication:
            value = store.prepare_device_bucket_publication(bucket, version, ctx)
            store.commit_device_bucket_publication(bucket, version, value)
        elif store.buckets[bucket].gradient_residency == "cpu":
            store.prepare_cpu_publication(bucket, version)
            staged = store.stage_cpu_publication(bucket, version)
            store.load_cpu_publication(staged, ctx)
            staged.release()
            store.commit_cpu_publication(bucket, version)
        else:
            staged = store.publication_stage_bucket(bucket, version)
            value = store.load_publication_bucket(staged, ctx)
            staged.release()
            store.commit_local_bucket_publication(bucket, version, value)

    def update(self, store, path, ctx):
        bucket = store.bucket_order[0]
        entry = store.entries["weight"]
        if entry.spec.optimizer.kind == "adamw" and path in ("cpu", "bucket"):
            packet = store.copy_cpu_adamw_gradients(bucket, ctx) if path == "bucket" else None
            store.apply_cpu_adamw(bucket, entry.version, 1., ctx, gradients=packet)
        elif path == "cpu":
            packet = store.prepare_cpu_update(bucket, ctx=ctx)
            if packet.host_input is not None:
                store.load_cpu_transform(packet, ctx)
                store.compute_cpu_transform(packet, ctx)
                store.copy_cpu_transform(packet, ctx)
                store.retire_cpu_transform(packet)
            store.apply_cpu_update(packet, ctx=ctx)
        elif path == "component":
            packet = store.stage_component_update(bucket)
            store.load_component_update(packet, ctx)
            store.compute_component_update(packet, ctx)
            store.commit_component_device(packet, ctx)
            store.copy_component_update(packet, ctx)
            store.apply_component_update(packet, ctx=ctx)
        else:
            staged = (store.stage_optimizer("weight") if path == "single"
                      else store.stage_optimizer_bucket(bucket))
            loaded = (store.load_optimizer(staged, ctx) if path == "single"
                      else store.load_optimizer_bucket(staged, ctx))
            staged.release()
            candidate = (store.compute_update("weight", loaded, ctx) if path == "single"
                         else store.compute_bucket_update(bucket, loaded, ctx))
            packet = (store.copy_update_to_cpu(candidate, ctx) if path == "single"
                      else store.copy_bucket_update_to_cpu(candidate, ctx))
            store.release_bucket_update(candidate, loaded)
            if path == "single":
                store.apply_update(packet, ctx=ctx)
            else:
                store.apply_bucket_update(packet, ctx=ctx)

    def test_all_update_paths_use_the_same_step_snapshot_across_updates(self):
        import torch

        placements = (("cpu", "cpu", "cpu", "cpu"),
                      ("single", "cpu", "cpu", "device"),
                      ("bucket", "cpu", "cpu", "device"),
                      *(("component", master, state, gradient)
                        for master, state in (("cpu", "device"), ("device", "cpu"), ("device", "device"))
                        for gradient in ("cpu", "device")))
        for kind in ("muon", "adamw"):
            for path, master, state, gradient in placements:
                with self.subTest(kind=kind, path=path, master=master, state=state, gradient=gradient):
                    base, effective = self.configs(kind)
                    initial = torch.tensor([[1., -2., 3.], [-4., 5., -6.]])
                    store = ParameterStore("cpu", max_pinned_bytes=1 << 16)
                    self.addCleanup(store.close)
                    store.register(ParameterSpec("weight", dtype="float32", optimizer=base,
                        master_weight_residency=master, optimizer_state_residency=state,
                        gradient_residency=gradient), initial)
                    store.configure_slots(1, 1, invocation_keys=(("weight",),))
                    expected = initial.clone()
                    algorithm = get_optimizer(base)
                    states = algorithm.initial_state(expected, base)
                    for version, config in enumerate(effective):
                        ctx = self.context(base, config, version)
                        store.begin_step(version)
                        grad = torch.tensor([[.2, -.5, .3], [.6, .1, -.4]]) + version * .1
                        store.gradient("weight").copy_(grad)
                        direction, states = algorithm.update_direction(grad, states, config, version + 1)
                        algorithm.apply_master_(expected, direction, config)
                        # An unrelated action context must never override the
                        # execution's already admitted optimizer snapshot.
                        with bind_step_context(StepContext(version, "unrelated", {})):
                            self.update(store, path, ctx)
                        entry = store.entries["weight"]
                        torch.testing.assert_close(entry.master, expected)
                        for name, value in states.items():
                            torch.testing.assert_close(entry.optimizer_state[name], value)
                        self.publish(store, version + 1, ctx)
                        store.weights.require_drained()
                        self.assertIs(entry.spec.optimizer, base)
                    store.close()

    def test_standalone_cpu_calls_resolve_the_explicit_current_context(self):
        import torch

        base, effective = self.configs("adamw")
        store = ParameterStore("cpu")
        self.addCleanup(store.close)
        initial = torch.tensor([[1., 2.], [3., 4.]])
        entry = store.register(ParameterSpec("weight", dtype="float32", optimizer=base,
            gradient_residency="cpu"), initial)
        store.begin_step(0)
        entry.gradient.fill_(.3)
        algorithm = get_optimizer(base)
        config = effective[0]
        direction, _ = algorithm.update_direction(entry.gradient, entry.optimizer_state, config, 1)
        expected = initial.clone()
        algorithm.apply_master_(expected, direction, config)
        controls = {name: getattr(config, field) for field, name in base.bindings}
        with bind_step_context(StepContext(0, "train", controls)):
            store.apply_cpu_adamw("weight", 0, 1.)
        torch.testing.assert_close(entry.master, expected)

    def test_cpu_adamw_rebound_gradient_and_moment_overlap_uses_tentative_updates(self):
        import torch

        config = OptimizerConfig(kind="adamw")
        store = ParameterStore("cpu")
        self.addCleanup(store.close)
        entry = store.register(ParameterSpec("weight", dtype="float32", optimizer=config,
                                             gradient_residency="cpu"), torch.ones(3))
        shared = torch.tensor([.2, -.3, .7, .8])
        entry.gradient = shared[:3]
        entry.optimizer_state["first_moment"] = shared[1:]
        algorithm = get_optimizer(config)
        direction, expected_state = algorithm.prepare(
            entry.gradient.clone(), {name: value.clone() for name, value in entry.optimizer_state.items()},
            config, 1)
        expected = entry.master.clone()
        algorithm.apply_master_(expected, direction, config)
        with patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as fused:
            store.apply_cpu_adamw("weight", 0, 1.)
            fused.assert_not_called()
        torch.testing.assert_close(entry.master, expected)
        for name, value in expected_state.items():
            torch.testing.assert_close(entry.optimizer_state[name], value)

    def test_discarded_runtime_candidates_leave_master_state_and_step_unchanged(self):
        import torch

        for path in ("single", "bucket"):
            with self.subTest(path=path):
                base, effective = self.configs("muon")
                store = ParameterStore("cpu")
                self.addCleanup(store.close)
                initial = torch.tensor([[1., 2.], [3., 4.]])
                entry = store.register(ParameterSpec("weight", dtype="float32", optimizer=base), initial)
                store.begin_step(0)
                entry.gradient.fill_(.3)
                ctx = self.context(base, effective[0], 0)
                staged = (store.stage_optimizer("weight") if path == "single"
                          else store.stage_optimizer_bucket("weight"))
                loaded = (store.load_optimizer(staged, ctx) if path == "single"
                          else store.load_optimizer_bucket(staged, ctx))
                staged.release()
                candidate = (store.compute_update("weight", loaded, ctx) if path == "single"
                             else store.compute_bucket_update("weight", loaded, ctx))
                copied = (store.copy_update_to_cpu(candidate, ctx) if path == "single"
                          else store.copy_bucket_update_to_cpu(candidate, ctx))
                store.release_bucket_update(candidate, loaded)
                # Discard must not need controls or execute a master update.
                if path == "single":
                    store.apply_update(copied, commit=False)
                else:
                    store.apply_bucket_update(copied, commit=False)
                torch.testing.assert_close(entry.master, initial)
                self.assertEqual(torch.count_nonzero(entry.optimizer_state["momentum"]).item(), 0)
                self.assertEqual((entry.version, entry.master_version, entry.optimizer_step), (0, 0, 0))
                self.assertTrue(copied.consumed)

    def test_planned_host_without_local_entries_and_shard_owners_use_runtime_values(self):
        import torch
        from tests.optimizer_task_fixtures import fixture, plan

        base, effective = self.configs("muon")
        parameters, groups, bindings = fixture()
        parameters = [replace(parameter, dtype="float32") for parameter in parameters]
        layout = plan(parameters, groups, bindings, optimizer_configs={"w": base})
        task = layout.optimizer_plan.tasks[0]
        whole = torch.arange(32, dtype=torch.float32).reshape(8, 4) / 7
        initial = {binding.store_key: whole[rank * 4:(rank + 1) * 4].clone()
                   for rank, binding in enumerate(bindings)}
        # Equal static contracts need not be the same Python object. Admission
        # supplies snapshots for both the task and each entry's original config.
        owner_config = replace(base)
        specs = {key: ParameterSpec(key, dtype="float32", optimizer=owner_config) for key in initial}
        owners = tuple(ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank)
                       for rank in range(2))
        for store in owners:
            self.addCleanup(store.close)
        host = ParameterStore("cpu", rank=task.host_rank)
        self.addCleanup(host.close)
        host._configure_optimizer_tasks(layout.optimizer_plan)
        self.assertFalse(host.entries)
        config = effective[0]
        ctx = self.context(base, config, 0)
        ctx.bindings.optimizer_configs[id(owner_config)] = config
        grad = torch.linspace(-.5, .7, 32).reshape(8, 4)
        algorithm = get_optimizer(config)
        direction, states = algorithm.update_direction(
            grad, algorithm.initial_state(whole, config), config, 1)
        candidate = host.compute_task(task.id, grad, 1., 0, ctx)
        torch.testing.assert_close(candidate.direction, direction)
        expected = whole.clone()
        algorithm.apply_master_(expected, direction, config)
        for rank, binding in enumerate(bindings):
            owners[rank].apply_task_shard(binding.store_key, candidate.direction[rank * 4:(rank + 1) * 4], 0, ctx)
            torch.testing.assert_close(owners[rank].entries[binding.store_key].master,
                                       expected[rank * 4:(rank + 1) * 4])
        host.copy_task_candidate(candidate, ctx)
        host.commit_task(candidate)
        torch.testing.assert_close(host.optimizer_unit_states[task.id].states["momentum"], states["momentum"])


if __name__ == "__main__":
    unittest.main()
