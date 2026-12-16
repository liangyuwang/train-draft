"""Check the benchmark's field observer against explicit dense coordinates."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from examples.benchmarking.workloads.parallel_training import _compare, _published
from tierweave.core.communication import GroupSpec
from tierweave.core.parameter_sharding import ParameterShard
from tierweave.runtime import Residency
from tierweave.training import OptimizerConfig, ParameterLayoutSpec, ParameterSpec, ParameterStore
from tierweave.training.planning import plan_bucket_layout


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class ParallelTrainingObserverTests(unittest.TestCase):
    def session(self, rank, *, tiny=False):
        import torch

        # The first six wire elements are the middle two rows of the dense
        # matrix. The second key spans non-adjacent rows and both owners.
        shards = ({"one": ParameterShard("w", (1, 1))} if tiny else {
            "middle": ParameterShard("w", (5, 3), 0, ((1, 3),)),
            "outside": ParameterShard("w", (5, 3), 0, ((0, 1), (3, 5))),
        })
        dense = torch.arange(1 if tiny else 15, dtype=torch.float32)
        initial = ({"one": dense.view(1, 1)} if tiny else {
            "middle": dense[3:9].view(2, 3), "outside": torch.cat((dense[:3], dense[9:])).view(3, 3),
        })
        group = GroupSpec("copies", "replica", (0, 1))
        fields = dict(dtype="float32", master_weight_residency="device", optimizer_state_residency="device")
        params = [ParameterLayoutSpec(key, shard.local_shape, 0, group.name, owner_rank=1,
                                      state_names=("first_moment", "second_moment"), **fields)
                  for key, shard in shards.items()]
        layout = plan_bucket_layout(params, (group,), rank_stages={0: 0, 1: 0})
        specs = {key: ParameterSpec(key, residency=Residency.RESIDENT, optimizer=OptimizerConfig(kind="adamw"),
                                    **fields) for key in shards}
        store = ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank, optimizer_partition="sliced")
        self.addCleanup(store.close)
        # Seed a drained second publication with distinct fields. Arithmetic
        # and actual publication are tested separately in the Gloo run.
        for entry in store.entries.values():
            entry.version = entry.gpu_version = 2
            if entry.master is not None:
                entry.master_version = entry.optimizer_step = 2
                entry.optimizer_state["first_moment"].copy_(entry.master + 100)
                entry.optimizer_state["second_moment"].copy_(entry.master + 200)
        expected = {"loss": torch.tensor(1.), "weight": dense, "master": dense,
                    "first_moment": dense + 100, "second_moment": dense + 200}
        session = SimpleNamespace(store=store, engine=SimpleNamespace(version=2), parameter_shards=shards)

        def observe():
            return _published(torch, session, {"w": (0, dense.numel())}, "cpu", rank, (expected["loss"], 2))

        return store, expected, observe

    def test_distinct_fields_and_empty_owner(self):
        for rank, indices in enumerate(([3, 4, 5, 6, 7, 8, 0, 1], [2, 9, 10, 11, 12, 13, 14])):
            _, expected, observe = self.session(rank)
            values = observe()
            self.assertTrue(all(c.passed for c in _compare(expected, values)))
            for name in ("master", "first_moment", "second_moment"):
                self.assertEqual(values[f"{name}_indices"].tolist(), indices)
            # One field can be presented in a different order.
            for key in ("second_moment", "second_moment_indices"):
                values[key] = values[key].flip(0)
            self.assertTrue(all(c.passed for c in _compare(expected, values)))
            values["second_moment"][0] += 1
            self.assertEqual([c.name for c in _compare(expected, values) if not c.passed], ["second_moment"])
        _, expected, observe = self.session(1, tiny=True)
        values = observe()
        self.assertEqual(values["coverage"].tolist(), [1, 0])
        self.assertTrue(all(c.passed for c in _compare(expected, values)))

    def test_missing_slice_or_coordinate_cannot_shrink_the_reference(self):
        store, expected, observe = self.session(0)
        plan = store.sliced_plan
        with patch.object(type(plan), "slices", return_value=plan.slices(0)[:-1]):
            with self.assertRaisesRegex(ValueError, "slice coverage"):
                observe()
        for missing in (True, False):
            values = observe()
            for key in ("first_moment", "first_moment_indices"):
                if missing:
                    values[key] = values[key][:-1]
                else:
                    values[key][-1] = values[key][0]
            self.assertEqual([c.name for c in _compare(expected, values) if not c.passed], ["first_moment"])
