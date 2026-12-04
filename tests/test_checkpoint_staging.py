"""Snapshot tensor-byte admission without allocating model-sized CPU copies."""
from dataclasses import replace
import importlib.util
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.training.checkpointing.contracts import state_tensor_bytes
from tierweave.training.checkpointing.states import MappingState, RNGState, StatefulState
from tierweave.training.checkpointing.store import ParameterStoreState


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
class CheckpointStagingTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch

    def test_tensor_bytes_count_occurrences_shapes_and_dtypes_without_copying(self):
        torch = self.torch
        tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4).T
        self.assertFalse(tensor.is_contiguous())
        shared = [tensor, torch.ones(5, dtype=torch.int16)]
        tree = {"first": tensor, "nested": (shared, []), "empty": torch.empty(0, 3),
                "scalar": torch.tensor(2., dtype=torch.float64), "counter": 9, "metadata": {"labels": ["x"]}}
        with patch.object(torch.Tensor, "to", side_effect=AssertionError("copied tensor")), \
             patch.object(torch.Tensor, "clone", side_effect=AssertionError("cloned tensor")):
            self.assertEqual(state_tensor_bytes(tree), 2 * 48 + 10 + 8)
            self.assertEqual(state_tensor_bytes({"a": shared, "b": shared}), 2 * (48 + 10))
        self.assertEqual(state_tensor_bytes({"empty": {}, "scalars": [True, 4, .5, None, "data"]}), 0)

    def test_tensor_bytes_reject_cycles_invalid_keys_and_unsupported_values(self):
        cycle = {"nested": []}
        cycle["nested"].append(cycle)
        with self.assertRaisesRegex(ValueError, "cycles"):
            state_tensor_bytes(cycle)
        for tree in ({1: "key"}, {"value": object()}, {"value": float("nan")}, {"value": float("inf")}):
            with self.subTest(tree=tree), self.assertRaises((ValueError, TypeError)):
                state_tensor_bytes(tree)

    def test_mapping_estimates_live_payload_without_snapshot_creation(self):
        torch = self.torch
        mapping = {"position": 3, "values": torch.arange(6.).reshape(2, 3).T}
        provider = MappingState(mapping)
        with patch.object(provider, "state_dict", side_effect=AssertionError("captured snapshot")), \
             patch.object(torch.Tensor, "to", side_effect=AssertionError("copied tensor")):
            self.assertEqual(provider.estimate_snapshot_bytes(), 24)
        self.assertEqual(provider.estimate_snapshot_bytes(), state_tensor_bytes(provider.state_dict()))
        mapping["values"] = torch.zeros(7, dtype=torch.float64)
        self.assertEqual(provider.estimate_snapshot_bytes(), 56)
        mapping["new_key"] = 1
        with self.assertRaisesRegex(ValueError, "keys changed"):
            provider.estimate_snapshot_bytes()

    def test_stateful_estimation_is_explicit_and_does_not_invoke_state_dict(self):
        value = SimpleNamespace(state_dict=lambda: {"counter": 3}, load_state_dict=lambda _: None)
        unbudgeted = StatefulState(value, kind="application", validator=lambda _: None)
        self.assertEqual(unbudgeted.state_dict(), {"counter": 3})
        with self.assertRaisesRegex(ValueError, "snapshot_bytes callback"):
            unbudgeted.estimate_snapshot_bytes()
        provider = StatefulState(value, kind="application", validator=lambda _: None, snapshot_bytes=lambda: 123)
        with patch.object(value, "state_dict", side_effect=AssertionError("captured snapshot")):
            self.assertEqual(provider.estimate_snapshot_bytes(), 123)
        with self.assertRaisesRegex(TypeError, "snapshot_bytes"):
            StatefulState(value, kind="application", validator=lambda _: None, snapshot_bytes=3)
        for estimate in (True, -1, 2.5, "3", None):
            provider = StatefulState(value, kind="application", validator=lambda _: None,
                                     snapshot_bytes=lambda: estimate)
            with self.subTest(estimate=estimate), self.assertRaisesRegex(ValueError, "nonnegative integer"):
                provider.estimate_snapshot_bytes()

    def test_rng_estimation_matches_payload_and_preserves_every_stream(self):
        torch = self.torch
        generator = torch.Generator().manual_seed(1729)
        provider = RNGState({"data": generator})
        cpu, python, named = torch.get_rng_state(), random.getstate(), generator.get_state()
        self.assertEqual(provider.estimate_snapshot_bytes(), state_tensor_bytes(provider.state_dict()))
        torch.testing.assert_close(torch.get_rng_state(), cpu, rtol=0, atol=0)
        torch.testing.assert_close(generator.get_state(), named, rtol=0, atol=0)
        self.assertEqual(random.getstate(), python)

    def test_store_estimation_counts_owner_components_without_copying_or_gradients(self):
        from tierweave.training.state.records import ParameterSpec
        from tierweave.training.state.store import ParameterStore

        torch = self.torch
        for rank, expected in ((0, 72), (1, 24)):
            with self.subTest(rank=rank):
                store = ParameterStore("cpu", rank=rank, max_pinned_bytes=1 << 20)
                self.addCleanup(store.close)
                store.register(ParameterSpec("w", owner_rank=0, dtype="float32"), torch.arange(6.).reshape(2, 3))
                provider = ParameterStoreState(store)
                with patch.object(store, "state_dict", side_effect=AssertionError("captured snapshot")), \
                     patch.object(torch.Tensor, "to", side_effect=AssertionError("copied tensor")):
                    self.assertEqual(provider.estimate_snapshot_bytes(), expected)
                self.assertEqual(provider.estimate_snapshot_bytes(), state_tensor_bytes(provider.state_dict()))

    def test_store_estimation_includes_complete_task_states_and_scalar_counters(self):
        from tests.optimizer_task_fixtures import fixture, plan
        from tierweave.training.optimizers.config import OptimizerConfig
        from tierweave.training.state.records import ParameterSpec
        from tierweave.training.state.store import ParameterStore

        torch = self.torch
        parameters, groups, bindings = fixture()
        parameters = [replace(value, dtype="float32") for value in parameters]
        config = OptimizerConfig(kind="test.distributed_planning.factored")
        layout = plan(parameters, groups, bindings, optimizer_configs={"w": config})
        initial = {binding.store_key: torch.ones(binding.shard.local_shape) for binding in bindings}
        specs = {key: ParameterSpec(key, dtype="float32", optimizer=config) for key in initial}
        host = layout.optimizer_plan.tasks[0].host_rank
        store = ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=host)
        self.addCleanup(store.close)
        provider = ParameterStoreState(store)
        task = next(iter(store.optimizer_unit_states.values()))
        self.assertEqual(tuple(task.states["step"].shape), ())
        expected = state_tensor_bytes(provider.state_dict())
        with patch.object(store, "state_dict", side_effect=AssertionError("captured snapshot")), \
             patch.object(torch.Tensor, "to", side_effect=AssertionError("copied tensor")):
            self.assertEqual(provider.estimate_snapshot_bytes(), expected)
        self.assertGreater(expected, sum(entry.backing.numel() * 4 for entry in store.entries.values()))

    def test_live_device_tensors_can_be_measured_without_cpu_staging(self):
        torch = self.torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        value = torch.ones(17, device="cuda", dtype=torch.bfloat16)
        provider = MappingState({"value": value})
        with patch.object(torch.Tensor, "to", side_effect=AssertionError("staged tensor")):
            self.assertEqual(provider.estimate_snapshot_bytes(), 34)


if __name__ == "__main__":
    unittest.main()
