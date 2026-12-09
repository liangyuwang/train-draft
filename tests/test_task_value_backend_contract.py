"""Backend opt-in must cover the whole submission, not selected methods."""
import unittest
from unittest.mock import patch

from tierweave.core import Lane, SchedulingPolicy, Task, TaskGraph
from tierweave.core.task_values import TaskValue
from tierweave.runtime import Executor, FusedImplementation, ThreadBackend, TorchBackend
from tests.test_fused_runtime import backend_fixture


def alias_graph(*, scheduling=None):
    graph = TaskGraph(scheduling=scheduling)
    graph.add(Task("source", Lane.COMPUTE, lambda context: 7))
    graph.add(Task("value", Lane.COMPUTE, TaskValue("source"), ("source",)))
    graph.add(Task("consumer", Lane.COMPUTE,
                   lambda context: context.get("value") + 2, ("value",)))
    return graph


class TaskValueBackendContractTests(unittest.TestCase):
    def test_thread_subclass_does_not_inherit_submission_elision(self):
        class CustomBackend(ThreadBackend):
            pass

        with CustomBackend() as backend, \
                patch.object(backend._pool, "submit", wraps=backend._pool.submit) as submit:
            result = Executor(backend).run(alias_graph(), outputs=("consumer",))
            self.assertFalse(backend.supports_task_values)
            self.assertEqual(submit.call_count, 3)
        self.assertEqual(result.outputs["consumer"], 9)

    def test_torch_subclass_does_not_inherit_submission_elision(self):
        class CustomBackend(TorchBackend):
            pass

        for device in ("cpu", "cuda"):
            with self.subTest(device=device):
                backend, cuda, _ = backend_fixture(device=device)
                backend.__class__ = CustomBackend
                with backend, patch.object(backend._pool, "submit", wraps=backend._pool.submit) as submit:
                    result = Executor(backend).run(alias_graph(scheduling=SchedulingPolicy()),
                                                   outputs=("consumer",))
                    self.assertFalse(backend.supports_task_values)
                    self.assertEqual(submit.call_count if device == "cpu" else len(cuda.events), 3)
                self.assertEqual(result.outputs["consumer"], 9)

    def test_unrecognized_finalizer_and_its_tracked_work_still_execute(self):
        completed = []

        class Work:
            def __init__(self, task_id):
                self.task_id = task_id

            def wait(self):
                completed.append(self.task_id)

        implementation = FusedImplementation(
            "test.extra-finalizer.v1", lambda context: context.track_work(Work(context.task_id)),
        )

        class FinalizingBackend(TorchBackend):
            def _implementation(self, task):
                return implementation

        backend, _, _ = backend_fixture(device="cpu")
        backend.__class__ = FinalizingBackend
        with backend:
            result = Executor(backend).run(alias_graph(), outputs=("consumer",))
        self.assertEqual(result.outputs["consumer"], 9)
        self.assertEqual(completed, ["source", "value", "consumer"])

    def test_compliant_thread_subclass_can_explicitly_opt_in_once_per_graph(self):
        class DeclaredBackend(ThreadBackend):
            capability_reads = 0

            @property
            def supports_task_values(self):
                self.capability_reads += 1
                return type(self) is DeclaredBackend and self.supports_execution_bindings

        class UnknownDescendant(DeclaredBackend):
            pass

        with UnknownDescendant() as backend:
            self.assertFalse(backend.supports_task_values)

        with DeclaredBackend() as backend, \
                patch.object(backend._pool, "submit", wraps=backend._pool.submit) as submit:
            executor = Executor(backend)
            graph = alias_graph()
            for _ in range(2):
                self.assertEqual(executor.run(graph, outputs=("consumer",)).outputs["consumer"], 9)
            self.assertEqual(submit.call_count, 4)
            self.assertEqual(backend.capability_reads, 2)

    def test_explicit_torch_opt_in_preserves_per_graph_device_eligibility(self):
        class DeclaredBackend(TorchBackend):
            @property
            def supports_task_values(self):
                # This unchanged implementation explicitly accepts omission
                # of pure submissions and retains the native lane-policy gate.
                return (type(self) is DeclaredBackend and self._task_values_enabled
                        and self.supports_execution_bindings)

        backend, cuda, _ = backend_fixture()
        backend.__class__ = DeclaredBackend
        with backend:
            executor = Executor(backend)
            for scheduling, expected_events in ((SchedulingPolicy(), 2), (None, 3)):
                with self.subTest(scheduling=scheduling):
                    before = len(cuda.events)
                    result = executor.run(alias_graph(scheduling=scheduling), outputs=("consumer",))
                    self.assertEqual(result.outputs["consumer"], 9)
                    self.assertEqual(len(cuda.events) - before, expected_events)


if __name__ == "__main__":
    unittest.main()
