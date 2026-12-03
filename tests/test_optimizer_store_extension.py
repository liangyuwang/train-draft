"""Registered optimizer initialization/commit contracts in an existing torch runtime."""
import importlib.util
import unittest

from tierweave.core import GroupSpec, TaskContext
from tierweave.training.optimizers.contracts import OptimizerPhaseSpec, OptimizerStateSpec
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.planning.buckets import plan_bucket_layout
from tierweave.runtime import Residency
from tierweave.training import Optimizer, OptimizerConfig, ParameterSpec, ParameterStore, register_optimizer


class _InitializedOptimizer(Optimizer):
    kind = "test.initialized_optimizer"
    recipe = "test.initialized_optimizer.v1"

    def state_specs(self, shape, config):
        return (OptimizerStateSpec("history", shape),)

    def phases(self, config):
        return (OptimizerPhaseSpec("direction", "elementwise", reads_state=True, writes_state=True),)

    def initialize_state_(self, master, state, config):
        super().initialize_state_(master, state, config)
        state["history"].fill_(3.0)

    def execute_phase(self, name, value, state, config, step):
        return value + state["history"], {"history": state["history"] + 1.0}


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed; no environment downloaded")
class OptimizerStoreExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        register_optimizer(_InitializedOptimizer())

    def make_stores(self):
        import torch

        spec = ParameterSpec("weight", dtype="float32", residency=Residency.STREAMED,
                             optimizer=OptimizerConfig(kind=_InitializedOptimizer.kind, lr=0.1))
        value = torch.ones((2, 3))
        standalone = ParameterStore("cpu", max_pinned_bytes=1 << 16)
        standalone.register(spec, value)
        layout = plan_bucket_layout((ParameterLayoutSpec("weight", (2, 3), 0, "replicas",
            dtype="float32", residency="streamed", owner_rank=0, state_names=("history",)),),
            (GroupSpec("replicas", "replica", (0,)),), rank_stages={0: 0}, bucket_target_bytes=4096)
        packed = ParameterStore.from_plan(layout, {"weight": spec}, {"weight": value},
                                           device="cpu", rank=0, max_pinned_bytes=1 << 16)
        return standalone, packed

    def test_arena_and_incremental_registration_share_initialization_and_update(self):
        import torch

        for store in self.make_stores():
            with self.subTest(planned=store.layout_plan is not None):
                entry = store.entries["weight"]
                torch.testing.assert_close(entry.optimizer_state["history"], torch.full((2, 3), 3.0))
                state_pointer = entry.optimizer_state["history"].data_ptr()
                store.configure_slots(1, 1, invocation_keys=(("weight",),))
                store.begin_step(0)
                entry.gradient.fill_(2.0)
                bucket = next(iter(store.buckets))
                ctx = TaskContext("test", {}, None)
                staging = store.stage_optimizer_bucket(bucket)
                loaded = store.load_optimizer_bucket(staging, ctx)
                staging.release()
                result = store.compute_bucket_update(bucket, loaded, ctx)
                host = store.copy_bucket_update_to_cpu(result, ctx)
                store.release_bucket_update(result, loaded)
                store.apply_bucket_update(host)
                store.commit_local_bucket_publication(bucket, 1)
                torch.testing.assert_close(entry.master, torch.full((2, 3), 0.5))
                torch.testing.assert_close(entry.optimizer_state["history"], torch.full((2, 3), 4.0))
                self.assertEqual(entry.optimizer_state["history"].data_ptr(), state_pointer)

    def test_checkpoint_checks_recipe_and_accepts_legacy_missing_signature(self):
        for store in self.make_stores():
            checkpoint = store.state_dict()
            entry = checkpoint["parameters"]["weight"]
            signature = entry.pop("optimizer_plan_signature")
            store.load_state_dict(checkpoint)
            entry["optimizer_plan_signature"] = (*signature, "changed")
            with self.assertRaisesRegex(ValueError, "implementation plan"):
                store.load_state_dict(checkpoint)


if __name__ == "__main__":
    unittest.main()
