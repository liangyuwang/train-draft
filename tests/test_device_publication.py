"""Device publication follows each block's placement and preserves CPU consumers."""
import copy
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.training import compile_training_preview

from test_optimizer_shard_integration import description


class DevicePublicationGraphTests(unittest.TestCase):
    def test_ddp_and_zero_keep_communication_without_weight_host_roundtrips(self):
        for subgroups in (1, 4):
            with self.subTest(subgroups=subgroups):
                model = description(stages=1, subgroups=subgroups, master="device", state="device")
                preview = compile_training_preview(model).to_dict()
                self.assertEqual(preview["validation"]["joint_graphs"], "passed")
                for rank in preview["ranks"]:
                    tasks = {task["id"]: task for task in rank["tasks"]}
                    for bucket in model.layout_plan.buckets:
                        prefix = f"step0/publish/{bucket.id}"
                        self.assertIn(prefix + "/device", tasks)
                        self.assertEqual(tasks[prefix + "/device"]["lane"], "aux_compute")
                        for suffix in ("stage", "load", "copy", "input_release"):
                            self.assertNotIn(f"{prefix}/{suffix}", tasks)
                        self.assertNotIn(f"step0/optimizer/{bucket.id}/component_copy", tasks)
                        broadcast = prefix + "/broadcast"
                        if subgroups == 1:
                            self.assertIn(broadcast, tasks)
                            self.assertIn(broadcast, tasks[prefix + "/commit"]["effective_dependencies"])
                        else:
                            self.assertNotIn(broadcast, tasks)
                            self.assertIn(prefix + "/device", tasks[prefix + "/commit"]["effective_dependencies"])
                    publications = [call for call in rank["manifest"] if call["operation"] == "broadcast"]
                    self.assertEqual(len(publications), 0 if subgroups == 4 else 1)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class DevicePublicationEngineTests(unittest.TestCase):
    def make_engine(self, backend, *, policy, checkpoint=None, device="cpu"):
        import torch
        from tierweave.core import GroupSpec
        from tierweave.runtime import Executor, Residency
        from tierweave.training import EngineConfig, Invocation, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine
        from tierweave.training.adapters.functional import FunctionalBlock
        from tierweave.training.planning import plan_bucket_layout
        from tierweave.training.state.layout import ParameterLayoutSpec

        torch.manual_seed(812)
        modules = [torch.nn.Sequential(torch.nn.Linear(3, 3, bias=False), torch.nn.Tanh()) for _ in range(4)]
        reference_modules = copy.deepcopy(modules)
        reference = torch.nn.Sequential(*reference_modules, reference_modules[0])
        placements = (("device", "device", Residency.RESIDENT),
                      ("device", "cpu", Residency.RESIDENT),
                      ("cpu", "device", Residency.RESIDENT),
                      ("cpu", "cpu", Residency.STREAMED))
        config = OptimizerConfig(kind="adamw", lr=0.01, weight_decay=0.02)
        declarations, specs, values, calls = [], {}, {}, []
        for index, (module, (master, state, residency)) in enumerate(zip(modules, placements)):
            key = f"{index}.0.weight"
            values[key] = module[0].weight.detach().clone()
            specs[key] = ParameterSpec(key, dtype="float32", optimizer=config, residency=residency,
                master_weight_residency=master, optimizer_state_residency=state)
            declarations.append(ParameterLayoutSpec(key, (3, 3), 0, "world", dtype="float32",
                residency=residency.value, master_weight_residency=master, optimizer_state_residency=state,
                state_names=("first_moment", "second_moment")))
            module.to("meta")
            block = FunctionalBlock(module, {"0.weight": key}, activation_policy=policy)
            calls.append(Invocation(f"block{index}", block, activation_bytes=512))
        # A repeated use shares the same weight and publication, even across
        # other blocks with different offload placement.
        calls.append(Invocation("shared_again", calls[0].block, activation_bytes=512))
        layout = plan_bucket_layout(declarations, (GroupSpec("world", "world", (0,)),),
                                    rank_stages={0: 0}, bucket_target_bytes=36)
        store = ParameterStore.from_plan(layout, specs, values, device=device, max_pinned_bytes=1 << 20)
        self.addCleanup(store.close)
        if checkpoint is not None:
            store.load_state_dict(checkpoint)
        engine = TrainingEngine(store, calls, Executor(backend),
            config=EngineConfig(prefetch_depth=2, optimizer_window=2))
        return engine, reference

    def test_native_device_execution_keeps_mixed_publication_lifetimes(self):
        import torch
        from tierweave.runtime import TorchBackend
        from tierweave.training import Microbatch

        if not torch.cuda.is_available():
            self.skipTest("Requires an NVIDIA GPU")
        with TorchBackend("cuda", cpu_workers=2) as backend:
            engine, reference = self.make_engine(backend, policy="retain", device="cuda")
            store = engine.store
            direct = ("0.0.weight", "1.0.weight")
            initial = {key: store.entries[key].backing.clone() for key in direct}
            addresses = {key: store.entries[key].gpu_weight.data_ptr() for key in direct}
            optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01, weight_decay=0.02, foreach=False)
            loss_fn = lambda output, target: (output - target).square().sum()
            for version in (1, 2):
                batch = Microbatch(torch.randn(2, 3), torch.randn(2, 3))
                optimizer.zero_grad(set_to_none=True)
                expected_loss = loss_fn(reference(batch.input), batch.target)
                expected_loss.backward()
                optimizer.step()
                with patch.object(store.weights, "materialize_backing", side_effect=AssertionError("hot host refresh")):
                    result = engine.train_step((batch,), loss_fn)
                self.assertAlmostEqual(result.local_loss, expected_loss.item(), places=4)
                for key in direct:
                    entry = store.entries[key]
                    self.assertEqual((entry.version, entry.gpu_version, entry.weight.backing_version),
                                     (version, version, 0))
                    self.assertEqual(entry.gpu_weight.data_ptr(), addresses[key])
                    torch.testing.assert_close(entry.backing, initial[key], rtol=0, atol=0)
                store.weights.require_drained()
            snapshot = store.state_dict()
            for key, expected in reference.named_parameters():
                torch.testing.assert_close(snapshot["parameters"][key]["backing"], expected,
                                           rtol=1e-4, atol=1e-5)

    def test_mixed_blocks_match_updates_and_snapshot_resume_without_hot_host_refresh(self):
        import torch
        from tierweave.runtime import TorchBackend
        from tierweave.training import Microbatch
        from tierweave.training.policy.step_behavior import StepBehavior

        loss_fn = lambda output, target: (output - target).square().sum()
        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy), TorchBackend("cpu", cpu_workers=2) as backend:
                engine, reference = self.make_engine(backend, policy=policy)
                store = engine.store
                initial = {key: entry.backing.clone() for key, entry in store.entries.items()}
                addresses = {key: entry.gpu_weight.data_ptr() for key, entry in store.entries.items()
                             if entry.gpu_weight is not None}
                optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01, weight_decay=0.02, foreach=False)
                engine.register_phase("skip", behavior=StepBehavior(update_parameters=False))
                for version in (1, 2):
                    batches = [Microbatch(torch.randn(2, 3), torch.randn(2, 3)) for _ in range(2)]
                    optimizer.zero_grad(set_to_none=True)
                    expected_loss = 0.0
                    for batch in batches:
                        loss = loss_fn(reference(batch.input), batch.target) / 12
                        expected_loss += loss.item()
                        loss.backward()
                    optimizer.step()
                    with patch.object(store.weights, "materialize_backing", side_effect=AssertionError("hot host refresh")):
                        result = engine.train_step(batches, loss_fn, loss_scale=1 / 12)
                    self.assertEqual(result.version, version)
                    self.assertAlmostEqual(result.local_loss, expected_loss, places=5)
                    for key, expected in reference.named_parameters():
                        entry = store.entries[key]
                        torch.testing.assert_close(entry.master, expected)
                        if key.startswith(("0.", "1.")):
                            self.assertEqual(entry.weight.backing_version, 0)
                            torch.testing.assert_close(entry.backing, initial[key], rtol=0, atol=0)
                        else:
                            self.assertEqual(entry.weight.backing_version, version)
                            torch.testing.assert_close(entry.backing, expected)
                        if entry.gpu_weight is not None:
                            torch.testing.assert_close(entry.gpu_weight, expected)
                            self.assertEqual(entry.gpu_weight.data_ptr(), addresses[key])
                    store.weights.require_drained()
                with patch.object(store.weights, "materialize_backing", side_effect=AssertionError("skip host refresh")):
                    engine.train_step(batches, loss_fn, loss_scale=1 / 12, phase="skip")
                for entry in store.entries.values():
                    self.assertEqual((entry.version, entry.optimizer_step), (3, 2))
                snapshot = store.state_dict()
                for key, saved in snapshot["parameters"].items():
                    self.assertEqual(store.entries[key].weight.backing_version, 3)
                    torch.testing.assert_close(saved["backing"], store.entries[key].master)
                restored, _ = self.make_engine(backend, policy=policy, checkpoint=snapshot)
                self.assertEqual(restored.version, 3)
                batches = [Microbatch(torch.randn(2, 3), torch.randn(2, 3))]
                original = engine.train_step(batches, loss_fn)
                resumed = restored.train_step(batches, loss_fn)
                self.assertEqual(original.version, resumed.version)
                self.assertEqual(original.local_loss, resumed.local_loss)
                for key, entry in store.entries.items():
                    other = restored.store.entries[key]
                    torch.testing.assert_close(other.master, entry.master, rtol=0, atol=0)
                    for name, value in entry.optimizer_state.items():
                        torch.testing.assert_close(other.optimizer_state[name], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
