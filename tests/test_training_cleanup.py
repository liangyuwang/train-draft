"""Backward boundaries and cleanup avoid redundant independently scheduled tasks."""
import importlib.util
from types import SimpleNamespace
import unittest

from tierweave.core import Lane, Task, TaskContext, TaskGraph
from tierweave.runtime import Executor, ThreadBackend
from tierweave.runtime.backends.torch import _CudaCompletion

from test_activation_schedule import ancestors, build_engine, compile_engine
from test_fused_runtime import _Event, backend_fixture
from test_vpp_engine import compile_engines, description


class TrainingCleanupTests(unittest.TestCase):
    def test_retained_cleanup_removes_one_task_per_invocation_and_microbatch(self):
        for policies in (("retain",) * 3, ("recompute",) * 3,
                         ("retain", "recompute", "retain")):
            for microbatches in (1, 3):
                with self.subTest(policies=policies, microbatches=microbatches):
                    graph = compile_engine(build_engine(policies=policies), microbatches).graph
                    cleanup = [task for task in graph.tasks.values()
                               if task.lane == Lane.CPU and "/mb" in task.id
                               and task.id.rsplit("/", 2)[-2].startswith("b")
                               and task.id.endswith(("/release", "/record_release"))]
                    for microbatch in range(microbatches):
                        backward_tasks = {f"step0/mb{microbatch}/b{index}" for index in range(len(policies))}
                        backward_tasks.add(f"step0/mb{microbatch}/backward")
                        self.assertEqual(len(backward_tasks & graph.tasks.keys()), len(policies))
                        for index, policy in enumerate(policies):
                            name = f"step0/mb{microbatch}/b{index}"
                            computed = f"step0/mb{microbatch}/backward" if index == 0 else name
                            self.assertIn(computed, graph.tasks)
                            if index == 0:
                                self.assertNotIn(name, graph.tasks)
                            release = graph.tasks[f"{name}/release"]
                            self.assertEqual(release.lane, Lane.CPU)
                            self.assertIn(computed, release.dependencies)
                            self.assertIn(release.id, ancestors(graph, f"step0/mb{microbatch}/retired"))
                            record_release = f"{name}/record_release"
                            if policy == "retain":
                                self.assertNotIn(record_release, graph.tasks)
                            else:
                                self.assertIn(record_release, graph.tasks)
                    self.assertEqual(len(cleanup), microbatches * (2 * len(policies) - policies.count("retain")))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch installation")
    def test_public_backward_returns_the_last_block_tensor_directly(self):
        import torch

        for policy in ("recompute", "retain"):
            with self.subTest(policy=policy):
                engine = build_engine(policies=(policy,) * 3)
                seen = []

                def backward(record, gradient, lease, store):
                    result = gradient * 2
                    seen.append(result)
                    return result

                engine.invocations[0].block.backward = backward
                graph = compile_engine(engine, 1).graph
                task = graph.tasks["step0/mb0/backward"]
                gradient = torch.tensor([[1.0, -2.0], [3.0, 0.0]])
                values = {key: object() for key in task.dependencies}
                values["step0/mb0/b1"] = gradient
                result = task.action(TaskContext(task.id, values, None, lane=task.lane))
                self.assertEqual(len(seen), 1)
                self.assertIs(result, seen[0])
                torch.testing.assert_close(result, 2 * gradient)
                self.assertNotIn("step0/mb0/b0", graph.tasks)

    def test_cleanup_waits_for_actual_backward_completion_and_releases_in_order(self):
        engine = build_engine(policies=("retain",) * 3)
        release = compile_engine(engine, 1).graph.tasks["step0/mb0/b0/release"]
        seen, lease = [], object()
        engine.store.release_weights = lambda value: seen.append(("reader", value))
        record = SimpleNamespace(release=lambda: seen.append(("record", None)))
        values = {"step0/mb0/f0": record, "step0/mb0/f0/load": lease, "step0/mb0/backward": None}
        with backend_fixture()[0] as backend:
            event = _Event([], remaining=None)
            retained = [object()]
            dependencies = {key: _CudaCompletion(
                event if key == "step0/mb0/backward" else _Event([]), backend.device, value,
                retained if key == "step0/mb0/backward" else [],
            ) for key, value in values.items()}
            self.assertFalse(backend.can_submit(release, tuple(dependencies.values())))
            with self.assertRaisesRegex(RuntimeError, "unavailable CPU dependencies"):
                backend.submit(release, dependencies)
            self.assertEqual(seen, [])
            self.assertEqual(len(retained), 1)
            event.ready = True
            backend.submit(release, dependencies).wait()
            self.assertEqual(retained, [])
        self.assertEqual(seen, [("record", None), ("reader", lease)])

    def test_cleanup_failure_blocks_reader_release_or_publication(self):
        for failing in ("record", "reader"):
            with self.subTest(failing=failing):
                engine = build_engine(policies=("retain",) * 3)
                release = compile_engine(engine, 1).graph.tasks["step0/mb0/b0/release"]
                seen = []

                def retire(name):
                    seen.append(name)
                    if name == failing:
                        raise ArithmeticError(f"failed {name} retirement")

                engine.store.release_weights = lambda _: retire("reader")
                values = {"step0/mb0/f0": SimpleNamespace(release=lambda: retire("record")),
                          "step0/mb0/f0/load": object(), "step0/mb0/backward": None}
                graph = TaskGraph()
                for key, value in values.items():
                    graph.add(Task(key, Lane.CPU, lambda ctx, value=value: value))
                graph.add(release)
                graph.add(Task("publish", Lane.CPU, lambda _: seen.append("publish"), (release.id,)))
                with ThreadBackend() as backend:
                    with self.assertRaisesRegex(ArithmeticError, f"failed {failing} retirement"):
                        Executor(backend).run(graph)
                self.assertEqual(seen, ["record"] if failing == "record" else ["record", "reader"])

    def test_vpp_cpu_gradient_transfer_keeps_its_independent_completion_fence(self):
        model = description(physical=2, chunks=2, microbatches=2, cpu_grad=True, retain=True)
        _, plans = compile_engines(model)
        checked = 0
        for plan in plans.values():
            graph = plan.graph
            for copy in (task for task in graph.tasks.values() if task.id.endswith("/gradient_copy")):
                backward = copy.id.removesuffix("/gradient_copy")
                release, accumulated = f"{backward}/release", f"{backward}/gradient_accumulate"
                self.assertNotIn(f"{backward}/record_release", graph.tasks)
                self.assertIn(backward, graph.tasks[release].dependencies)
                self.assertIn(backward, copy.dependencies)
                self.assertNotIn(accumulated, graph.tasks[release].dependencies)
                self.assertIn(copy.id, graph.tasks[accumulated].dependencies)
                self.assertNotIn(release, graph.tasks[accumulated].dependencies)
                self.assertEqual(copy.lane, Lane.D2H)
                # Both fences must reach the step result: cleanup cannot replace
                # D2H completion or CPU accumulation in the update path.
                self.assertIn(release, ancestors(graph, plan.result_id))
                self.assertIn(accumulated, ancestors(graph, plan.result_id))
                _, chunk, microbatch, _ = backward.split("/")
                boundary = graph.tasks[f"pipeline.stage{chunk.removeprefix('chunk')}.{microbatch}.backward"]
                self.assertEqual(boundary.dependencies, (backward,))
                self.assertNotIn(f"{backward}/input_gradient", graph.tasks)
                packet = SimpleNamespace(input_gradient=object(), gradients={"still_live": object()})
                result = boundary.action(TaskContext(boundary.id, {backward: packet}, None))
                self.assertIs(result, packet.input_gradient)
                self.assertIn("still_live", packet.gradients)
                checked += 1
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
