"""Logical checkpoint identities and side-effect-free ParameterStore admission."""
from copy import deepcopy
from dataclasses import replace
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from tierweave.core.communication import GroupSpec
from tierweave.core.parameter_layout import ParameterPack
from tierweave.core.parameter_sharding import ParameterShard
from tierweave.training.checkpointing.store import ParameterStoreState
from tierweave.training.optimizers.config import OptimizerConfig
from tierweave.training.optimizers.units import OptimizerUnitLayout
from tierweave.training.planning import plan_bucket_layout
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.state.records import ParameterSpec
from tierweave.training.state.store import ParameterStore
from tierweave.training.state.snapshots import _tensor_fingerprint


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch runtime")
class CheckpointStoreTests(unittest.TestCase):
    def simple_store(self, key="w", *, rank=0):
        import torch
        store = ParameterStore("cpu", rank=rank, max_pinned_bytes=1 << 20)
        self.addCleanup(store.close)
        store.register(ParameterSpec(key, owner_rank=rank, dtype="float32"),
                       torch.arange(6, dtype=torch.float32).reshape(2, 3))
        return store

    def test_replica_policy_is_explicit_and_never_disables_local_schema_checks(self):
        import torch

        store = self.simple_store()
        snapshot = store.state_dict()
        for invalid in (None, False, "tolerant", []):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "replica_validation"):
                    ParameterStoreState(store, replica_validation=invalid)
                with self.assertRaisesRegex(ValueError, "replica_validation"):
                    store.validate_state_dict(snapshot, replica_validation=invalid)
                with self.assertRaisesRegex(ValueError, "replica_validation"):
                    store.load_state_dict(snapshot, replica_validation=invalid)
        provider = ParameterStoreState(store, replica_validation="off")
        malformed = deepcopy(snapshot)
        malformed["parameters"]["w"]["master"] = torch.zeros(99)
        with self.assertRaisesRegex(ValueError, "tensor shape"):
            provider.load_state_dict(malformed)
        torch.testing.assert_close(store.entries["w"].master, snapshot["parameters"]["w"]["master"], rtol=0, atol=0)

    def test_replicated_plan_without_communicator_allows_only_local_snapshot_checks(self):
        import torch

        group = GroupSpec("replicas", "dp", (0, 1))
        declaration = ParameterLayoutSpec("w", (2, 3), 0, group.name, dtype="float32", owner_rank=0)
        plan = plan_bucket_layout((declaration,), (group,), rank_stages={0: 0, 1: 0}, bucket_target_bytes=128)
        store = ParameterStore.from_plan(plan, {"w": ParameterSpec("w", dtype="float32")},
                                         {"w": torch.ones(2, 3)}, device="cpu")
        self.addCleanup(store.close)
        snapshot = store.state_dict()
        snapshot["parameters"]["w"]["backing"].zero_()
        store.validate_state_dict(snapshot)
        with self.assertRaisesRegex(ValueError, "communicator"):
            store.check_replicas()
        for policy in ("exact", "off"):
            provider = ParameterStoreState(store, replica_validation=policy)
            for operation in (provider.validate_distributed_state_dict, provider.load_state_dict):
                with self.assertRaisesRegex(ValueError, "communicator"):
                    operation(snapshot)
        torch.testing.assert_close(store.entries["w"].backing, torch.ones(2, 3))

    def test_validation_does_not_change_tensor_state_counters_or_rng(self):
        import torch
        store = self.simple_store()
        provider = ParameterStoreState(store)
        saved = provider.state_dict()
        saved["parameters"]["w"]["master"].fill_(91)
        saved["parameters"]["w"]["backing"].fill_(92)
        saved["parameters"]["w"]["optimizer_state"]["momentum"].fill_(93)
        saved["parameters"]["w"]["version"] = 4
        saved["parameters"]["w"]["optimizer_step"] = 2
        entry = store.entries["w"]
        before = provider.state_dict()
        rng = torch.get_rng_state().clone()
        provider.validate_state_dict(saved)
        provider.validate_distributed_state_dict(saved)
        provider.validate_checkpoint_step(4, saved)
        torch.testing.assert_close(entry.master, before["parameters"]["w"]["master"], rtol=0, atol=0)
        torch.testing.assert_close(entry.backing, before["parameters"]["w"]["backing"], rtol=0, atol=0)
        torch.testing.assert_close(entry.optimizer_state["momentum"], before["parameters"]["w"]["optimizer_state"]["momentum"], rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        self.assertEqual((entry.version, entry.master_version, entry.optimizer_step), (0, 0, 0))
        provider.load_state_dict(saved)
        self.assertEqual((entry.version, entry.master_version, entry.optimizer_step), (4, 4, 2))
        torch.testing.assert_close(entry.master, saved["parameters"]["w"]["master"], rtol=0, atol=0)

    def test_invalid_state_and_step_are_rejected_without_writes(self):
        import torch
        store = self.simple_store()
        provider = ParameterStoreState(store)
        saved = provider.state_dict()
        bad = deepcopy(saved)
        bad["parameters"]["w"]["optimizer_state"]["momentum"] = torch.zeros(99)
        with self.assertRaisesRegex(ValueError, "tensor shape"):
            provider.validate_state_dict(bad)
        with self.assertRaisesRegex(ValueError, "versions differ"):
            provider.validate_checkpoint_step(1, saved)
        with self.assertRaisesRegex(ValueError, "mapping"):
            provider.validate_state_dict(None)
        torch.testing.assert_close(store.entries["w"].master, saved["parameters"]["w"]["master"], rtol=0, atol=0)

    def test_sparse_parameter_states_are_rejected_before_any_tensor_write(self):
        import torch
        store = self.simple_store()
        provider = ParameterStoreState(store)
        original = provider.state_dict()
        for field in ("backing", "master", "optimizer_state"):
            with self.subTest(field=field):
                malformed = deepcopy(original)
                saved = malformed["parameters"]["w"]
                saved["backing"].fill_(91)
                if field == "optimizer_state":
                    saved[field]["momentum"] = saved[field]["momentum"].to_sparse()
                else:
                    saved[field] = saved[field].to_sparse()
                for validate in (provider.validate_state_dict, provider.validate_distributed_state_dict,
                                 provider.load_state_dict):
                    with self.assertRaisesRegex(ValueError, "layout mismatch"):
                        validate(malformed)
                entry, before = store.entries["w"], original["parameters"]["w"]
                for current, expected in ((entry.backing, before["backing"]),
                                          (entry.master, before["master"]),
                                          (entry.optimizer_state["momentum"], before["optimizer_state"]["momentum"])):
                    torch.testing.assert_close(current, expected, rtol=0, atol=0)
                self.assertEqual((entry.version, entry.master_version, entry.optimizer_step), (0, 0, 0))

    def test_dense_noncontiguous_snapshot_tensors_remain_supported(self):
        import torch
        store = self.simple_store()
        provider = ParameterStoreState(store)
        saved = provider.state_dict()
        record = saved["parameters"]["w"]
        for field in ("backing", "master"):
            record[field] = record[field].add(4).mT.contiguous().mT
            self.assertFalse(record[field].is_contiguous())
        record["optimizer_state"]["momentum"] = record["master"].clone(memory_format=torch.preserve_format)
        self.assertFalse(record["optimizer_state"]["momentum"].is_contiguous())
        provider.validate_state_dict(saved)
        provider.validate_distributed_state_dict(saved)
        provider.load_state_dict(saved)
        torch.testing.assert_close(store.entries["w"].backing, record["backing"], rtol=0, atol=0)
        torch.testing.assert_close(store.entries["w"].master, record["master"], rtol=0, atol=0)
        torch.testing.assert_close(store.entries["w"].optimizer_state["momentum"],
                                   record["optimizer_state"]["momentum"], rtol=0, atol=0)

    def test_sparse_optimizer_task_state_is_rejected_before_parameter_writes(self):
        import torch
        from tests.optimizer_task_fixtures import fixture, plan
        parameters, groups, bindings = fixture()
        parameters = [replace(value, dtype="float32") for value in parameters]
        initial = {binding.store_key: torch.ones(binding.shard.local_shape) for binding in bindings}
        specs = {key: ParameterSpec(key, dtype="float32") for key in initial}
        for unit_layout in (None, OptimizerUnitLayout(0, 2)):
            with self.subTest(unit_layout=unit_layout):
                layout = plan(parameters, groups, bindings,
                              optimizer_unit_layouts={} if unit_layout is None else {"w": unit_layout})
                task = layout.optimizer_plan.tasks[0]
                store = ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=task.host_rank)
                self.addCleanup(store.close)
                provider = ParameterStoreState(store)
                original = provider.state_dict()
                malformed = deepcopy(original)
                for saved in malformed["parameters"].values():
                    saved["backing"].fill_(91)
                saved_states = malformed["optimizer_tasks"][task.id]["states"]
                state_name = next(iter(saved_states))
                saved_states[state_name] = saved_states[state_name].to_sparse()
                for validate in (provider.validate_state_dict, provider.validate_distributed_state_dict,
                                 provider.load_state_dict):
                    with self.assertRaisesRegex(ValueError, "task tensor.*layout mismatch"):
                        validate(malformed)
                for key, entry in store.entries.items():
                    torch.testing.assert_close(entry.backing, original["parameters"][key]["backing"], rtol=0, atol=0)
                    self.assertEqual(entry.version, 0)
                torch.testing.assert_close(store.optimizer_unit_states[task.id].states[state_name],
                    original["optimizer_tasks"][task.id]["states"][state_name], rtol=0, atol=0)

    def test_logical_identity_ignores_storage_key_rank_and_owner(self):
        first = self.simple_store("local_a", rank=0)
        second = self.simple_store("local_b", rank=1)
        shard = ParameterShard("model.weight", (2, 3))
        left = ParameterStoreState(first, parameter_shards={"local_a": shard}).descriptor()
        right = ParameterStoreState(second, parameter_shards={"local_b": shard}).descriptor()
        self.assertEqual(left.logical, right.logical)
        self.assertNotEqual(left.layout, right.layout)
        record = left.as_dict()["logical"]["parameters"][0]
        self.assertEqual(record["id"], "model.weight")
        self.assertEqual(record["global_shape"], [2, 3])
        self.assertNotIn("owner_rank", record)
        local = ParameterStoreState(first).descriptor().as_dict()["logical"]["parameters"][0]
        self.assertEqual(local["identity_scope"], "local")
        self.assertNotIn("global_shape", local)

    def test_physical_pack_changes_only_layout_descriptor_and_preserves_canonical_payload(self):
        import torch
        groups = (GroupSpec("dp", "replica", (0,)),)
        parameters = [ParameterLayoutSpec(key, (2, 3), 0, "dp", dtype="float32") for key in ("a", "b")]
        values = {key: torch.arange(6, dtype=torch.float32).reshape(2, 3) + index
                  for index, key in enumerate(("a", "b"))}
        specs = {key: ParameterSpec(key, dtype="float32") for key in values}
        pack = ParameterPack.from_shapes("pair", (("a", (2, 3)), ("b", (2, 3))),
                                         (2, 2, 3), permutation=(1, 2, 0))
        providers = []
        for layouts in ((), (pack,)):
            plan = plan_bucket_layout(parameters, groups, rank_stages={0: 0},
                                      bucket_target_bytes=1 << 20, parameter_layouts=layouts)
            store = ParameterStore.from_plan(plan, specs, values, device="cpu", rank=0)
            self.addCleanup(store.close)
            providers.append(ParameterStoreState(store))
        left, right = [provider.descriptor() for provider in providers]
        self.assertEqual(left.logical, right.logical)
        self.assertNotEqual(left.layout, right.layout)
        payload = providers[1].state_dict()
        self.assertEqual(set(payload["parameters"]), {"a", "b"})
        for key in values:
            torch.testing.assert_close(payload["parameters"][key]["backing"], values[key], rtol=0, atol=0)

    def test_tp_regions_are_layout_coordinates_not_global_parameter_identity(self):
        first = ParameterStoreState(self.simple_store("part_a", rank=0), parameter_shards={
            "part_a": ParameterShard("model.weight", (4, 3), 0, ((0, 2),))})
        second = ParameterStoreState(self.simple_store("part_b", rank=1), parameter_shards={
            "part_b": ParameterShard("model.weight", (4, 3), 0, ((2, 4),))})
        left, right = first.descriptor().as_dict(), second.descriptor().as_dict()
        self.assertEqual(left["logical"], right["logical"])
        self.assertNotEqual(left["layout"], right["layout"])
        parameter = left["logical"]["parameters"][0]
        self.assertEqual(parameter["global_shape"], [4, 3])
        self.assertNotIn("axis", parameter)
        self.assertNotIn("ranges", parameter)
        self.assertEqual(left["layout"]["parameters"][0]["logical"]["ranges"], [[0, 2]])
        self.assertEqual(right["layout"]["parameters"][0]["logical"]["ranges"], [[2, 4]])

    def test_planned_heads_have_global_units_and_physical_host_mappings(self):
        import torch
        from tests.optimizer_task_fixtures import fixture, plan
        parameters, groups, bindings = fixture()
        parameters = [replace(value, dtype="float32") for value in parameters]
        config = OptimizerConfig()
        layout = plan(parameters, groups, bindings, optimizer_configs={"w": config},
                      optimizer_unit_layouts={"w": OptimizerUnitLayout(0, 2)})
        initial = {binding.store_key: torch.ones(binding.shard.local_shape) for binding in bindings}
        specs = {key: ParameterSpec(key, dtype="float32", optimizer=config) for key in initial}
        records = []
        for rank in range(2):
            store = ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank)
            self.addCleanup(store.close)
            provider = ParameterStoreState(store)
            record = provider.descriptor().as_dict()
            unit = record["logical"]["optimizer_units"][0]
            self.assertEqual(unit["id"], "w")
            self.assertEqual(unit["global_shape"], [8, 4])
            self.assertEqual(unit["math_shape"], [4, 2, 4])
            self.assertEqual(unit["unit_layout"], {"axis": 0, "block_size": 2})
            self.assertEqual(unit["states"], [{"name": "momentum", "shape": [4, 2, 4], "dtype": "float32"}])
            self.assertNotIn("host_rank", unit)
            self.assertEqual(record["logical"]["parameters"][0]["id"], "w")
            self.assertEqual(record["logical"]["parameters"][0]["global_shape"], [8, 4])
            task_records = record["layout"]["optimizer_tasks"]
            self.assertEqual([task["unit_ranges"] for task in task_records], [[[0, 2]], [[2, 4]]])
            self.assertEqual([task["host_rank"] for task in task_records], [0, 1])
            provider.validate_state_dict(provider.state_dict())
            records.append(record)
        self.assertEqual(records[0]["logical"]["optimizer_units"], records[1]["logical"]["optimizer_units"])

    def test_explicit_declarations_cannot_conflict_with_optimizer_coordinates(self):
        import torch
        from tests.optimizer_task_fixtures import fixture, plan
        parameters, groups, bindings = fixture()
        parameters = [replace(value, dtype="float32") for value in parameters]
        layout = plan(parameters, groups, bindings)
        initial = {binding.store_key: torch.ones(binding.shard.local_shape) for binding in bindings}
        store = ParameterStore.from_plan(layout, {key: ParameterSpec(key, dtype="float32") for key in initial},
                                         initial, device="cpu", rank=0)
        self.addCleanup(store.close)
        key = next(iter(store.entries))
        bad = ParameterStoreState(store, parameter_shards={key: ParameterShard("wrong", (8, 4), 0, ((0, 4),))})
        with self.assertRaisesRegex(ValueError, "optimizer shard identity"):
            bad.descriptor()
        with self.assertRaisesRegex(ValueError, "unknown store key"):
            ParameterStoreState(store, parameter_shards={"absent": ParameterShard("w", (4, 4))})

    def test_collective_validation_checks_task_epochs_before_any_state_write(self):
        import torch
        from tests.optimizer_task_fixtures import fixture, plan
        parameters, groups, bindings = fixture()
        parameters = [replace(value, dtype="float32") for value in parameters]
        layout = plan(parameters, groups, bindings,
                      optimizer_unit_layouts={"w": OptimizerUnitLayout(0, 2)})
        initial = {binding.store_key: torch.ones(binding.shard.local_shape) for binding in bindings}
        specs = {key: ParameterSpec(key, dtype="float32") for key in initial}
        stores, checkpoints, packets = [], [], []
        for rank in range(2):
            store = ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank)
            self.addCleanup(store.close)
            self.addCleanup(setattr, store, "_communicator", None)
            snapshot = store.state_dict()
            stores.append(store)
            checkpoints.append(snapshot)
            packets.append((None,
                {key: value["version"] for key, value in snapshot["parameters"].items()}, {},
                {key: (value["version"], value["optimizer_step"], tuple(
                    (name, _tensor_fingerprint(tensor)) for name, tensor in sorted(value["states"].items())))
                 for key, value in snapshot["optimizer_tasks"].items()},
                {key: value["optimizer_step"] for key, value in snapshot["parameters"].items()},
                snapshot["optimizer_task_plan"], "exact"))
        for store, snapshot in zip(stores, checkpoints):
            with self.subTest(rank=store.rank):
                exchange, barrier = Mock(return_value=packets), Mock()
                store._communicator = SimpleNamespace(groups=SimpleNamespace(
                    exchange_cpu_metadata=exchange, cpu_world_barrier=barrier))
                provider = ParameterStoreState(store)
                for state in store.optimizer_unit_states.values():
                    state.states["momentum"].fill_(9)
                provider.validate_state_dict(snapshot)
                exchange.assert_not_called()
                provider.validate_distributed_state_dict(snapshot)
                exchange.assert_called_once()
                barrier.assert_not_called()
                divergent = deepcopy(packets)
                divergent[1][1][next(iter(divergent[1][1]))] = 1
                exchange.return_value = divergent
                with self.assertRaisesRegex(ValueError, "epochs disagree"):
                    provider.validate_distributed_state_dict(snapshot)
                for state in store.optimizer_unit_states.values():
                    torch.testing.assert_close(state.states["momentum"],
                                               torch.full_like(state.states["momentum"], 9), rtol=0, atol=0)
                    self.assertEqual((state.version, state.optimizer_step), (0, 0))


if __name__ == "__main__":
    unittest.main()
