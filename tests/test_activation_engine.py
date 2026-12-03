"""End-to-end numerical definitions for an existing PyTorch environment.

These definitions are not executed as part of source-only development.
"""
import copy
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch installation")
class ActivationEngineTests(unittest.TestCase):
    def test_mixed_activation_policies_match_two_serial_adamw_steps(self):
        import torch
        from tierweave.core import GroupSpec
        from tierweave.training.adapters.contracts import Invocation
        from tierweave.training.state.layout import ParameterLayoutSpec
        from tierweave.training.adapters.functional import FunctionalBlock
        from tierweave.training.planning.buckets import plan_bucket_layout
        from tierweave.runtime import Executor, Residency, TorchBackend
        from tierweave.training import EngineConfig, Microbatch, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine

        for residency in ("resident", "streamed", "mixed"):
            for policies in (("retain", "recompute"), ("recompute", "retain"), ("retain", "retain")):
                for window in (1, 2):
                    with self.subTest(residency=residency, policies=policies, window=window):
                        torch.manual_seed(135)
                        modules = [torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Tanh()) for _ in policies]
                        reference = torch.nn.Sequential(*copy.deepcopy(modules))
                        optimizer_config = OptimizerConfig(kind="adamw", lr=0.01, weight_decay=0.02)
                        metadata, specs, values, calls = [], {}, {}, []
                        for index, module in enumerate(modules):
                            where = Residency.STREAMED if residency == "streamed" or (
                                residency == "mixed" and index == 0) else Residency.RESIDENT
                            names = {}
                            for name, parameter in module.named_parameters():
                                key = f"{index}.{name}"
                                names[name] = key
                                specs[key] = ParameterSpec(key, residency=where, dtype="float32", optimizer=optimizer_config)
                                values[key] = parameter.detach().clone()
                                metadata.append(ParameterLayoutSpec(
                                    key, tuple(parameter.shape), 0, "world", dtype="float32", residency=where.value,
                                    state_names=("first_moment", "second_moment"), ready_order=len(policies) - index,
                                ))
                            module.to("meta")
                            calls.append(Invocation(f"block{index}", FunctionalBlock(
                                module, names, activation_policy=policies[index]), activation_bytes=8192))
                        layout = plan_bucket_layout(metadata, (GroupSpec("world", "world", (0,)),),
                                                    rank_stages={0: 0}, bucket_target_bytes=36)
                        store = ParameterStore.from_plan(layout, specs, values, device="cpu", max_pinned_bytes=1 << 20)
                        optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01, weight_decay=0.02, foreach=False)
                        with TorchBackend("cpu", cpu_workers=2) as backend:
                            engine = TrainingEngine(store, calls, Executor(backend), config=EngineConfig(
                                prefetch_depth=window, optimizer_window=window, max_retained_bytes=1 << 16))
                            addresses = {name: tensor.data_ptr() for name, tensor in store.arenas.items()}
                            for step in (1, 2):
                                batches = [Microbatch(torch.randn(2, 3), torch.randn(2, 3)) for _ in range(2)]
                                optimizer.zero_grad(set_to_none=True)
                                expected_loss = 0.0
                                for batch in batches:
                                    loss = (reference(batch.input) - batch.target).square().sum() / 12
                                    expected_loss += loss.detach().item()
                                    loss.backward()
                                optimizer.step()
                                result = engine.train_step(batches, lambda output, target: (output - target).square().sum(),
                                                           loss_scale=1 / 12)
                                self.assertEqual(result.version, step)
                                self.assertAlmostEqual(result.local_loss, expected_loss, places=5)
                                for key, parameter in reference.named_parameters():
                                    torch.testing.assert_close(store.entries[key].master, parameter)
                                store.weights.require_drained()
                                self.assertEqual(addresses, {name: tensor.data_ptr() for name, tensor in store.arenas.items()})
                                self.assertEqual(store.pool.active_leases, 0)
                                self.assertEqual(store.weights.device_pool.active_leases, 0)
