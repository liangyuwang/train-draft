"""Whole-matrix arithmetic and tentative owner state without a process group."""
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.core import GroupSpec, TaskContext
from tierweave.training import OptimizerConfig, ParameterLayoutSpec, ParameterSpec, ParameterStore
from tierweave.training.optimizers import get_optimizer
from tierweave.training.planning import plan_bucket_layout


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class SlicedMuonStateTests(unittest.TestCase):
    def setUp(self):
        import torch

        fields = dict(dtype="float32", master_weight_residency="device", optimizer_state_residency="device")
        param = ParameterLayoutSpec("w", (4, 2), 0, "copies", owner_rank=1, state_names=("momentum",), **fields)
        plan = plan_bucket_layout((param,), (GroupSpec("copies", "replica", (0, 1)),), rank_stages={0: 0, 1: 0})
        self.config = OptimizerConfig(kind="muon", orthogonal_dtype="bfloat16", nesterov=False)
        spec = ParameterSpec("w", optimizer=self.config, **fields)
        self.store = ParameterStore.from_plan(plan, {"w": spec}, {"w": torch.ones(4, 2)},
                                              device="cpu", rank=0, optimizer_partition="sliced")
        self.addCleanup(self.store.close)
        self.store.begin_step(0)
        self.gradient = torch.arange(8, dtype=torch.float32).view(4, 2)
        self.store.gradient("w").copy_(self.gradient)
        self.ctx = TaskContext("optimizer", {}, None)
        self.entry = self.store.entries["w"]

    def test_whole_matrix_preserves_2d_bfloat16_math_and_requires_every_direction_element(self):
        import torch

        algorithm = get_optimizer(self.config)
        expected, states = algorithm.update_direction(self.gradient * .75,
            {"momentum": torch.zeros_like(self.gradient)}, self.config, 1)
        packet = self.store.begin_sliced_muon(.75, 0, self.ctx)
        # Without Nesterov, the complete input equals the next momentum.
        local = packet.inputs["w"]
        torch.testing.assert_close(local, states["momentum"].flatten()[:4], atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "complete FP32 units"):
            self.store.compute_sliced_muon(packet, "w", local.view(1, 2, 2), self.ctx)
        with patch.object(algorithm, "execute_phase", wraps=algorithm.execute_phase) as phase:
            result = self.store.compute_sliced_muon(packet, "w", states["momentum"].unsqueeze(0), self.ctx)
        self.assertEqual([(call.args[0], tuple(call.args[1].shape)) for call in phase.call_args_list],
                         [(name, (4, 2)) for name in ("normalize", "orthogonalize", "shape_scale")])
        torch.testing.assert_close(result, expected.unsqueeze(0), atol=0, rtol=0)
        packet.directions["w"].copy_(result.flatten()[:4])
        packet.record_direction("w", 3)
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            self.store.commit_sliced_muon(packet, self.ctx)
        self.assertEqual(self.entry.optimizer_step, 0)
        torch.testing.assert_close(self.entry.master, torch.ones(4))
        torch.testing.assert_close(self.entry.optimizer_state["momentum"], torch.zeros(4))
        packet.record_direction("w", 1)
        master = self.store.commit_sliced_muon(packet, self.ctx)
        torch.testing.assert_close(master, 1 - self.config.lr * expected.flatten()[:4])
        torch.testing.assert_close(self.entry.optimizer_state["momentum"], local)

    def test_stale_and_already_consumed_candidates_cannot_commit_again(self):
        import torch

        first, stale = (self.store.begin_sliced_muon(1., 0, self.ctx) for _ in range(2))
        for packet in (first, stale):
            packet.directions["w"].fill_(1)
            packet.record_direction("w", 4)
        master = self.store.commit_sliced_muon(first, self.ctx).clone()
        for packet in (first, stale):
            with self.assertRaisesRegex(RuntimeError, "Stale or consumed"):
                self.store.commit_sliced_muon(packet, self.ctx)
        self.assertEqual(self.entry.optimizer_step, 1)
        torch.testing.assert_close(self.entry.master, master, atol=0, rtol=0)
