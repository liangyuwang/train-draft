"""Runtime optimizer declarations survive real DCP resharding and later schedules."""
from dataclasses import replace
from copy import deepcopy
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core import GroupSpec, ParameterShard, TaskContext
from tierweave.core.step_context import StepContext
from tierweave.training import ParameterSpec, ParameterStore
from tierweave.training.checkpointing import CheckpointError, CheckpointManager, ParameterStoreState
from tierweave.training.checkpointing import dcp_backend
from tierweave.training.optimizers import (
    OptimizerRuntimeAdmission, OptimizerUnitLayout, RuntimeOptimizerConfig, get_optimizer,
)
from tierweave.training.optimizers.distributed import OptimizerParameterShard
from tierweave.training.planning import plan_bucket_layout
from tierweave.training.state.layout import ParameterLayoutSpec
from tests.test_checkpoint_distributed import _equal, _install_epoch


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class RuntimeOptimizerReshardTests(unittest.TestCase):
    def make_provider(self, key, config, *, heads=False):
        import torch

        shape = (4, 3)
        shard = ParameterShard("model.weight", shape)
        initial = torch.arange(12, dtype=torch.float32).reshape(shape) / 11
        specs = {key: ParameterSpec(key, dtype="float32", optimizer=config, gradient_residency="cpu")}
        if config.kind == "adamw":
            store = ParameterStore("cpu", max_pinned_bytes=1 << 20)
            store.register(specs[key], initial)
            provider = ParameterStoreState(store, parameter_shards={key: shard})
        else:
            group = GroupSpec(f"{key}.replica", "replica", (0,))
            layout = plan_bucket_layout(
                (ParameterLayoutSpec(key, shape, 0, group.name, dtype="float32", state_names=(),
                                    gradient_residency="cpu", optimizer_unit=shard.key),),
                (group,), rank_stages={0: 0}, bucket_target_bytes=1024,
                optimizer_parameter_shards=(OptimizerParameterShard(shard.key, key, 0, group, shard),),
                optimizer_configs={shard.key: config},
                optimizer_unit_layouts={shard.key: OptimizerUnitLayout(0, 2)} if heads else None,
            )
            store = ParameterStore.from_plan(layout, specs, {key: initial}, device="cpu", rank=0)
            provider = ParameterStoreState(store)
            self.assertTrue(store.optimizer_unit_states)
        self.addCleanup(store.close)
        return provider

    @staticmethod
    def config(kind, *, empty=False):
        field = "beta1" if kind == "adamw" else "momentum"
        return RuntimeOptimizerConfig(kind=kind, lr=.02, weight_decay=.1,
            beta1=.8, beta2=.9, momentum=.7, ns_steps=2, orthogonal_dtype="float32",
            bindings={} if empty else {"lr": "optimizer.lr", field: f"optimizer.{field}"})

    def assert_values(self, source, target):
        left = next(iter(source.store.entries.values()))
        right = next(iter(target.store.entries.values()))
        for name in ("backing", "master"):
            _equal(getattr(right, name), getattr(left, name))
        _equal(dict(right.optimizer_state), dict(left.optimizer_state))
        self.assertEqual((right.version, right.optimizer_step), (3, 2))
        self.assertIsInstance(right.spec.optimizer, RuntimeOptimizerConfig)
        self.assertEqual(right.spec.optimizer, left.spec.optimizer)
        for actual, expected in zip(target.store.optimizer_unit_states.values(), source.store.optimizer_unit_states.values()):
            _equal(actual.states, expected.states)
            self.assertEqual((actual.version, actual.optimizer_step), (3, 2))
            self.assertIsInstance(actual.task.optimizer, RuntimeOptimizerConfig)
            self.assertEqual(actual.task.optimizer.bindings, expected.task.optimizer.bindings)

    def continue_updates(self, provider):
        import torch

        store = provider.store
        key, entry = next(iter(store.entries.items()))
        bucket = store.bucket_order[0]
        base = entry.spec.optimizer
        algorithm = get_optimizer(base)
        task_state = next(iter(store.optimizer_unit_states.values()), None)
        expected = entry.master.clone()
        states = {name: value.clone() for name, value in (
            entry.optimizer_state if task_state is None else task_state.states).items()}
        admission = OptimizerRuntimeAdmission()
        field = "beta1" if base.kind == "adamw" else "momentum"
        for version, lr, value in ((3, .003, .2), (4, .011, .6)):
            effective = replace(base, lr=lr, **{field: value})
            step = StepContext(version, "train", {"optimizer.lr": lr, f"optimizer.{field}": value})
            snapshots = admission.resolve(store.entries, store.optimizer_plan, step)
            context = TaskContext("resume-update", {}, None, bindings=SimpleNamespace(
                optimizer_configs=snapshots, step_context=step))
            store.begin_step(version)
            gradient = torch.linspace(-.2, .3, entry.master.numel()).reshape(entry.master.shape) + version * .01
            math_gradient = gradient if task_state is None else gradient.reshape(task_state.task.math_shape)
            direction, states = algorithm.update_direction(math_gradient, states, effective, version)
            algorithm.apply_master_(expected, direction.reshape(expected.shape), effective)
            if task_state is None:
                entry.gradient.copy_(gradient)
                candidate = store.prepare_cpu_update(bucket, ctx=context)
                store.apply_cpu_update(candidate, ctx=context)
                actual_states = entry.optimizer_state
            else:
                candidate = store.compute_task(task_state.task.id, gradient, 1., version, context)
                store.apply_task_shard(key, candidate.direction, version, context)
                store.copy_task_candidate(candidate, context)
                store.commit_task(candidate)
                store.prepare_task_shard_publication(key, version + 1)
                actual_states = task_state.states
            store.prepare_cpu_publication(bucket, version + 1)
            staged = store.stage_cpu_publication(bucket, version + 1)
            store.load_cpu_publication(staged, context)
            staged.release()
            store.commit_cpu_publication(bucket, version + 1)
            torch.testing.assert_close(entry.master, expected)
            torch.testing.assert_close(entry.backing, expected)
            for name, tensor in states.items():
                torch.testing.assert_close(actual_states[name], tensor)
            self.assertEqual((entry.version, entry.optimizer_step), (version + 1, version))
            self.assertEqual(entry.spec.optimizer, base)
            store.weights.require_drained()

    def test_reshard_preserves_runtime_bindings_and_continues_scheduled_updates(self):
        for kind, heads in (("adamw", False), ("muon", False), ("muon", True)):
            with self.subTest(kind=kind, heads=heads), tempfile.TemporaryDirectory() as directory:
                config = self.config(kind)
                source = self.make_provider("old", config, heads=heads)
                target = self.make_provider("renamed", replace(config), heads=heads)
                _install_epoch(source.store, 3)
                with CheckpointManager(Path(directory)) as manager:
                    manager.save(step=3, states={"store": source}, compatibility={})
                    manager.load(states={"store": target}, expected_compatibility={}, reshard=True)
                self.assert_values(source, target)
                self.continue_updates(target)

    def test_empty_runtime_bindings_remain_a_runtime_declaration(self):
        for kind in ("adamw", "muon"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                config = self.config(kind, empty=True)
                source = self.make_provider("old", config)
                target = self.make_provider("renamed", replace(config))
                _install_epoch(source.store, 3)
                with CheckpointManager(Path(directory)) as manager:
                    manager.save(step=3, states={"store": source}, compatibility={})
                    manager.load(states={"store": target}, expected_compatibility={}, reshard=True)
                self.assert_values(source, target)

    def test_changed_binding_is_rejected_before_reads_or_live_state_mutation(self):
        for kind in ("adamw", "muon"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                config = self.config(kind)
                source = self.make_provider("old", config)
                changed = dict(config.bindings, lr="another.lr")
                target = self.make_provider("renamed", replace(config, bindings=changed))
                before = target.state_dict()
                _install_epoch(source.store, 3)
                with CheckpointManager(Path(directory)) as manager:
                    manager.save(step=3, states={"store": source}, compatibility={})
                    with patch.object(dcp_backend, "prepare_reads") as reads, \
                         patch.object(target, "load_state_dict") as apply, self.assertRaisesRegex(CheckpointError, "mathematics"):
                        manager.load(states={"store": target}, expected_compatibility={}, reshard=True)
                    reads.assert_not_called()
                    apply.assert_not_called()
                _equal(target.state_dict(), before)

    def test_malformed_saved_runtime_config_is_rejected_before_reads_or_apply(self):
        for kind in ("adamw", "muon"):
            for damage, message in (({"unknown_field": 1}, "unexpected keyword"),
                                    ({"bindings": (("orthogonal_dtype", "bad.dtype"),)}, "does not support runtime field")):
                with self.subTest(kind=kind, damage=damage), tempfile.TemporaryDirectory() as directory:
                    source = self.make_provider("old", self.config(kind))
                    target = self.make_provider("renamed", self.config(kind))
                    before = target.state_dict()
                    _install_epoch(source.store, 3)
                    save = dcp_backend.save

                    def damaged_save(path, payload, **kwargs):
                        payload = deepcopy(payload)
                        record = payload["states"]["store"]
                        config = (record["state"]["parameters"]["old"]["optimizer"] if kind == "adamw" else
                                  record["descriptor"]["layout"]["plan"]["optimizer_plan"]["tasks"][0]["optimizer"])
                        config.update(damage)
                        return save(path, payload, **kwargs)

                    with CheckpointManager(Path(directory)) as manager:
                        with patch.object(dcp_backend, "save", damaged_save):
                            manager.save(step=3, states={"store": source}, compatibility={})
                        with patch.object(dcp_backend, "prepare_reads") as reads, \
                             patch.object(target, "load_state_dict") as apply, self.assertRaisesRegex(CheckpointError, message):
                            manager.load(states={"store": target}, expected_compatibility={}, reshard=True)
                        reads.assert_not_called()
                        apply.assert_not_called()
                    _equal(target.state_dict(), before)


if __name__ == "__main__":
    unittest.main()
