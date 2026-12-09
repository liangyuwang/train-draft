"""Logical result nodes preserve training, publication and pipeline lifetimes."""
import copy
import importlib.util
import unittest

from tierweave.core.task_values import TaskValue
from tierweave.core.graph import Lane, Task, TaskGraph
from tierweave.runtime import Executor, Residency, ThreadBackend

from test_activation_schedule import ancestors, build_engine, compile_engine
from test_vpp_engine import compile_engines, description


class TrainingTaskValueGraphTests(unittest.TestCase):
    def test_projections_are_shared_across_placement_and_activation_policies(self):
        for residency in Residency:
            for policies in (("retain",) * 3, ("recompute",) * 3,
                             ("retain", "recompute", "retain")):
                with self.subTest(residency=residency, policies=policies):
                    graph = compile_engine(build_engine(residency=residency, policies=policies), 2).graph
                    values = graph.execution_plan().task_values
                    for microbatch in range(2):
                        prefix = f"step0/mb{microbatch}"
                        # ForwardState.output is a protocol property, not a
                        # guaranteed stored field for arbitrary adapters.
                        self.assertNotIn(f"{prefix}/forward", values)
                        self.assertEqual(values[f"{prefix}/output_gradient"],
                                         TaskValue(f"{prefix}/loss", item=0))
                        self.assertEqual(values[f"{prefix}/retired"], TaskValue())
                        for index in range(3):
                            release = f"{prefix}/b{index}/release"
                            self.assertNotIn(release, values)
                            self.assertIn(release, ancestors(graph, f"{prefix}/retired"))
                    # Publication and epoch changes are never declared as
                    # value-only operations, even when parameter values stay put.
                    for key in values:
                        self.assertFalse(key.endswith(("/commit", "/prepare_unchanged")))

    def test_custom_forward_state_output_property_keeps_normal_execution(self):
        class State:
            def __init__(self):
                self.result = object()
                self.reads = 0

            @property
            def output(self):
                self.reads += 1
                return self.result

        compiled = compile_engine(build_engine(), 1).graph
        projection = compiled.execution_tasks["step0/mb0/forward"]
        state = State()
        graph = TaskGraph()
        graph.add(Task("step0/mb0/f2", Lane.COMPUTE, lambda ctx: state))
        graph.add(projection)
        self.assertNotIn(projection.id, graph.execution_plan().task_values)
        with ThreadBackend() as backend:
            result = Executor(backend).run(graph, outputs=(projection.id,))
        self.assertIs(result.outputs[projection.id], state.result)
        self.assertEqual(state.reads, 1)

    def test_vpp_cpu_gradient_projections_keep_dma_and_communication_boundaries(self):
        _, plans = compile_engines(description(physical=2, chunks=2, microbatches=2,
                                               cpu_grad=True, components=True, retain=True))
        projections = 0
        for plan in plans.values():
            graph = plan.graph
            values = graph.execution_plan().task_values
            for key, value in values.items():
                copy_id = f"{value.source}/gradient_copy"
                if copy_id not in graph.tasks:
                    continue
                projections += 1
                self.assertEqual(value.item, 0)
                self.assertEqual(graph.tasks[key].dependencies, (value.source,))
                self.assertNotIn(copy_id, values)
                self.assertIn(copy_id, ancestors(graph, plan.result_id))
            for task in graph.execution_tasks.values():
                if task.communication_order is not None:
                    self.assertNotIn(task.id, values)
            for key in values:
                if "communication_complete" in key:
                    self.assertEqual(values[key], TaskValue())
                    self.assertTrue(graph.tasks[key].dependencies)
        self.assertGreater(projections, 0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch installation")
class TrainingTaskValueNumericalTests(unittest.TestCase):
    def test_current_inputs_and_phase_variants_match_reference_with_mixed_lifetimes(self):
        import torch

        from tierweave.runtime import Executor, TorchBackend
        from tierweave.training import EngineConfig, Microbatch, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine
        from tierweave.training.adapters.contracts import Invocation
        from tierweave.training.adapters.functional import FunctionalBlock
        from tierweave.training.policy.step_behavior import StepBehavior

        for resident_first in (False, True):
            for gradient_residency in ("cpu", "device"):
                with self.subTest(resident_first=resident_first, gradients=gradient_residency):
                    torch.manual_seed(427)
                    modules = [torch.nn.Linear(3, 3, bias=False) for _ in range(2)]
                    reference = torch.nn.Sequential(*copy.deepcopy(modules))
                    config = OptimizerConfig(kind="adamw", lr=0.01, weight_decay=0.02)
                    optimizer = torch.optim.AdamW(reference.parameters(), lr=config.lr,
                        weight_decay=config.weight_decay, betas=(config.beta1, config.beta2),
                        eps=config.eps, foreach=False)
                    store = ParameterStore("cpu", max_pinned_bytes=1 << 20)
                    calls = []
                    for index, (module, policy) in enumerate(zip(modules, ("retain", "recompute"))):
                        key = f"block{index}.weight"
                        residency = Residency.RESIDENT if (index == 0) == resident_first else Residency.STREAMED
                        store.register(ParameterSpec(key, residency=residency, dtype="float32",
                            optimizer=config, gradient_residency=gradient_residency),
                            module.weight.detach().clone())
                        calls.append(Invocation(f"block{index}", FunctionalBlock(
                            module, {"weight": key}, activation_policy=policy), activation_bytes=128))
                    with TorchBackend("cpu", cpu_workers=2) as backend:
                        engine = TrainingEngine(store, calls, Executor(backend), config=EngineConfig(
                            prefetch_depth=1, optimizer_window=1, grad_transfer_window=1,
                            max_retained_bytes=1 << 16))
                        engine.register_phase("no_update", behavior=StepBehavior(update_parameters=False))
                        loss = lambda output, target: (output - target).square().sum()
                        for step, phase in enumerate(("default", "no_update", "default"), start=1):
                            scale = step / 36
                            batches = tuple(Microbatch(torch.randn(2, 3), torch.randn(2, 3)) for _ in range(2))
                            optimizer.zero_grad(set_to_none=True)
                            expected_loss = 0.0
                            for batch in batches:
                                value = loss(reference(batch.input), batch.target) * scale
                                expected_loss += value.detach().item()
                                value.backward()
                            if phase != "no_update":
                                optimizer.step()
                            result = engine.train_step(batches, loss, loss_scale=scale, phase=phase)
                            self.assertEqual(result.version, step)
                            self.assertAlmostEqual(result.local_loss, expected_loss, places=6)
                            self.assertEqual(store.pool.used_bytes, 0)
                            for index, parameter in enumerate(reference.parameters()):
                                entry = store.entries[f"block{index}.weight"]
                                torch.testing.assert_close(entry.master, parameter)
                                self.assertEqual(entry.active_leases, 0)
                                self.assertEqual(entry.version, step)
                                self.assertEqual(entry.optimizer_step, 1 if step < 3 else 2)
                        self.assertEqual(len(engine._plan_cache), 2)
                        for cached in engine._plan_cache.values():
                            self.assertTrue(cached.template.graph.execution_plan().task_values)


if __name__ == "__main__":
    unittest.main()
