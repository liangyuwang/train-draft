"""Warm engine admission must preserve guards without rebuilding static plans."""
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
import importlib.util
import unittest
from unittest.mock import Mock, patch

from tierweave.training import Microbatch
from tierweave.training.pipeline.schedules import make_1f1b_schedule, make_interleaved_1f1b_schedule
from test_training_plan_cache import TensorMetadata, metadata_engine


class PreparedAdmissionTests(unittest.TestCase):
    def test_warm_admission_does_not_rebuild_precision_layout_slots_or_optimizer_plans(self):
        engine, _, calls = metadata_engine(keys=("a", "b", "c"))
        batch = (Microbatch(TensorMetadata()),)
        cold = engine._cached_step(batch, lambda *_: None, 1.0, "default")
        guard = calls[0].block.check_execution_contracts = Mock()
        forbidden = (
            "tierweave.training.engine.phases.resolve_invocation_precision",
            "tierweave.training.engine.admission.validate_invocation_layouts",
            "tierweave.training.engine.phases.buffer_slot_layouts",
            "tierweave.training.engine.phases.make_interleaved_1f1b_schedule",
            "tierweave.training.optimizers.base.Optimizer.plan",
            "tierweave.training.adapters.contracts.BlockPlan.__post_init__",
        )
        with ExitStack() as stack:
            for name in forbidden:
                stack.enter_context(patch(name, side_effect=AssertionError(f"Warm call rebuilt {name}")))
            for _ in range(3):
                self.assertIs(engine._cached_step(batch, lambda *_: None, 0.5, "default"), cold)
        self.assertEqual(guard.call_count, 3)

    def test_runtime_lr_reuses_signature_but_optimizer_generation_is_revalidated(self):
        from tierweave.training.optimizers import get_optimizer

        engine, store, _ = metadata_engine()
        signature = engine._current_storage_signature()
        entry = store.entries["weight"]
        entry.spec = replace(entry.spec, optimizer=replace(entry.spec.optimizer, lr=0.002))
        self.assertIs(engine._current_storage_signature(), signature)
        algorithm = get_optimizer(entry.spec.optimizer)
        with patch.object(algorithm, "plan_generation", algorithm.plan_generation + 1):
            with patch.object(algorithm, "plan", wraps=algorithm.plan) as plan:
                self.assertEqual(engine._current_storage_signature(), signature)
                self.assertEqual(plan.call_count, 1)
                engine._current_storage_signature()
                self.assertEqual(plan.call_count, 1)

    def test_unprepared_optimizer_and_mutable_storage_keep_dynamic_checks(self):
        from tierweave.training.optimizers import get_optimizer

        engine, store, _ = metadata_engine()
        algorithm = get_optimizer(store.entries["weight"].spec.optimizer)
        with patch.object(algorithm, "plan_cache_key", return_value=None):
            with patch.object(algorithm, "plan", wraps=algorithm.plan) as plan:
                engine._current_storage_signature()
                engine._current_storage_signature()
                self.assertEqual(plan.call_count, 2)
        store.entries["weight"].optimizer_state["new_state"] = TensorMetadata()
        with self.assertRaisesRegex(ValueError, "optimizer state schema changed"):
            engine._cached_step((Microbatch(TensorMetadata()),), lambda *_: None, 1.0, "default")

    def test_replaced_mutable_setup_mapping_cannot_hide_later_mutation(self):
        engine, _, _ = metadata_engine()
        engine.parameter_groups = {}
        batches = (Microbatch(TensorMetadata()),)
        engine._cached_step(batches, lambda *_: None, 1.0, "default")
        engine.parameter_groups["weight"] = "changed"
        with self.assertRaisesRegex(ValueError, "Engine setup changed"):
            engine._cached_step(batches, lambda *_: None, 1.0, "default")

    def test_cached_capacity_and_retained_descriptions_cannot_be_poisoned_by_callers(self):
        engine, _, _ = metadata_engine()
        slots = engine.slot_layouts()
        expected = engine.slot_layouts()
        slots[0]["weights"][0].clear()
        slots[1].clear()
        self.assertEqual(engine.slot_layouts(), expected)
        expected_memory = engine.retained_memory(2)
        memory = engine.retained_memory(2)
        memory["required_retained_bytes"] = -1
        self.assertEqual(engine.retained_memory(2), expected_memory)

    def test_schedule_cache_validates_before_lookup_and_preserves_vpp_legality(self):
        self.assertIs(make_1f1b_schedule(2, 4), make_1f1b_schedule(2, 4))
        self.assertIs(make_interleaved_1f1b_schedule(2, 4, 2), make_interleaved_1f1b_schedule(2, 4, 2))
        for stages, batches in ((True, 4), (2, 4.0), (2, 0)):
            with self.subTest(stages=stages, batches=batches), self.assertRaises(ValueError):
                make_1f1b_schedule(stages, batches)
        with self.assertRaises(ValueError):
            make_interleaved_1f1b_schedule(2, 3, 2)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch installation")
class PreparedReaderTests(unittest.TestCase):
    def test_cpu_loss_scalar_needs_no_host_allocation(self):
        import torch
        from tierweave.core import TaskContext

        engine, _, _ = metadata_engine()
        plan = engine.compile_step((Microbatch(TensorMetadata()),), lambda *_: None)
        task = next(task for task in plan.graph.tasks.values() if task.id.endswith("/loss_host"))
        scalar = torch.tensor([3.0])
        context = TaskContext(task.id, {task.dependencies[0]: (None, scalar)}, None)
        with patch.object(torch, "empty", side_effect=AssertionError("CPU loss host allocation")):
            result = task.action(context)
        self.assertEqual(result.shape, ())
        self.assertEqual(result.data_ptr(), scalar.data_ptr())

    def test_no_transfer_invocations_acquire_readers_and_preserve_updates(self):
        import copy
        import torch
        from tierweave.runtime import Executor, Residency, TorchBackend
        from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine
        from tierweave.training.adapters.contracts import Invocation
        from tierweave.training.adapters.functional import FunctionalBlock

        torch.manual_seed(145)
        for residency, policy in ((Residency.RESIDENT, "retain"), (Residency.RESIDENT, "recompute"),
                                  (Residency.STREAMED, "retain")):
            with self.subTest(residency=residency, policy=policy):
                module = torch.nn.Linear(3, 3)
                reference = copy.deepcopy(module)
                store = ParameterStore("cpu", max_pinned_bytes=1 << 16)
                config = OptimizerConfig(kind="adamw", lr=0.01, weight_decay=0.02)
                for name, parameter in module.named_parameters():
                    store.register(ParameterSpec(name, dtype="float32", residency=residency, optimizer=config),
                                   parameter.detach().clone())
                block = FunctionalBlock(module, {name: name for name, _ in module.named_parameters()},
                                        activation_policy=policy)
                backend = TorchBackend("cpu", cpu_workers=2)
                try:
                    engine = TrainingEngine(store, (Invocation("first", block), Invocation("again", block)),
                                            Executor(backend))
                    optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01, weight_decay=0.02)
                    with patch.object(store, "stage_weights", side_effect=AssertionError("Empty weight staging")), \
                            patch.object(store, "acquire_weights", wraps=store.acquire_weights) as acquire:
                        for step in range(2):
                            batches = tuple(Microbatch(torch.randn(2, 3), torch.randn(2, 3)) for _ in range(2))
                            optimizer.zero_grad()
                            losses = [((reference(reference(batch.input)) - batch.target).square().sum() / 12)
                                      for batch in batches]
                            sum(losses).backward()
                            expected_loss = sum(float(loss.detach()) for loss in losses)
                            optimizer.step()
                            result = engine.train_step(batches, lambda output, target: (output-target).square().sum(),
                                                       loss_scale=1 / 12)
                            self.assertAlmostEqual(result.local_loss, expected_loss, places=6)
                            for name, parameter in reference.named_parameters():
                                torch.testing.assert_close(store.entries[name].backing, parameter.detach())
                                self.assertEqual(store.entries[name].active_leases, 0)
                            self.assertEqual(store.pool.used_bytes, 0)
                    self.assertEqual(acquire.call_count, 8 if policy == "retain" else 16)
                finally:
                    backend.close()

    def test_offloaded_gradient_packet_clones_weight_alias_only(self):
        import torch
        from tierweave.training.compilation.blocks import _GradientPacket

        weight = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        lease = SimpleNamespace(tensors={"a": weight, "b": weight[:, :2]}, released=False)
        packet = _GradientPacket(SimpleNamespace(), ("a", "b"), ("a", "b"), lease)
        independent = torch.full((3, 2), 7.0)
        packet.accumulate("a", weight)
        packet.accumulate("b", independent)
        weight.fill_(-10)
        torch.testing.assert_close(packet.gradients["a"], torch.arange(12, dtype=torch.float32).reshape(3, 4))
        self.assertEqual(packet.gradients["b"].data_ptr(), independent.data_ptr())


if __name__ == "__main__":
    unittest.main()
