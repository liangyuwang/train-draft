"""Warmed execution reuses metadata, while mutations and fresh run state remain visible."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core.cache import VersionedDict
from tierweave.core.graph import Lane, Task, TaskContext, TaskGraph
from tierweave.runtime import Executor
from tierweave.runtime.executor import ThreadBackend
from tierweave.runtime.backends.torch import _CudaCompletion, _run_action
from tierweave.training.compilation.bindings import StepBindings, bind_step_graph


class PreparedMetadataTests(unittest.TestCase):
    def test_owned_mapping_tracks_writes_and_keeps_snapshots_isolated(self):
        original = {"a": object()}
        values = VersionedDict(original)
        keys = values.keys()
        snapshot, copied = values.snapshot(), values.copy()
        self.assertIs(copied._values, values._values)
        values["b"] = object()
        self.assertEqual(set(keys), {"a", "b"})
        self.assertEqual(set(snapshot), {"a"})
        self.assertEqual(set(copied), {"a"})
        original["external"] = object()
        self.assertNotIn("external", values)
        mutations = (
            lambda: values.update(c=object()), lambda: values.setdefault("d", object()),
            lambda: values.pop("c"), lambda: values.popitem(), lambda: values.clear(),
        )
        for mutate in mutations:
            before = values.revision
            mutate()
            self.assertGreater(values.revision, before)
        with self.assertRaises(TypeError):
            snapshot["a"] = object()

    def graph(self):
        graph = TaskGraph()
        graph.add(Task("a", Lane.CPU, lambda ctx: ctx.bindings.version))
        graph.add(Task("b", Lane.CPU, lambda ctx: ctx.get("a") + ctx.bindings.loss_scale, ("a",)))
        return graph

    def test_warm_graph_binding_does_not_sort_scan_or_revalidate_tasks(self):
        graph = self.graph()
        plan = graph.execution_plan()
        graph.execution_features()
        bindings = StepBindings(3, (), None, 0.5)
        with patch("tierweave.core.graph.sorted", side_effect=AssertionError("warm sorting"), create=True), \
                patch.object(Task, "__post_init__", side_effect=AssertionError("task reconstruction")), \
                patch.object(graph._tasks, "items", side_effect=AssertionError("task scan")):
            bound = bind_step_graph(graph, bindings)
            self.assertIs(bound.execution_plan(), plan)
            self.assertIs(graph.execution_signature(), plan.signature)
            self.assertEqual(bound.execution_features(), graph.execution_features())
            context = TaskContext("a", {}, None)
            self.assertEqual(bound.tasks["a"].action(context), 3)
            self.assertIs(context.bindings, bindings)
        with self.assertRaisesRegex(ValueError, "already bound"):
            bind_step_graph(bound, bindings)

    def test_all_public_graph_mutations_invalidate_warm_metadata(self):
        graph = self.graph()
        first = graph.execution_plan()
        graph.tasks.update(b=replace(graph.tasks["b"], priority=7))
        second = graph.execution_plan()
        self.assertNotEqual(first.signature, second.signature)
        snapshot = graph.copy()
        graph.tasks["new"] = Task("new", Lane.CPU, lambda _: None)
        self.assertNotIn("new", snapshot.tasks)
        graph.tasks = {"a": graph.tasks["a"]}
        self.assertEqual(graph.execution_plan().order, ("a",))
        graph.communication_concurrency = 1  # bool equality must not hide invalid mutation.
        with self.assertRaises(TypeError):
            graph.execution_plan()

    def test_native_execution_uses_fresh_bindings_without_materializing_bound_tasks(self):
        graph = self.graph()
        with ThreadBackend() as backend:
            executor = Executor(backend, trace=False)
            for version in (2, 8):
                bound = bind_step_graph(graph, StepBindings(version, (), None, 0.25))
                with patch("tierweave.core.execution_bindings.BoundTasks.__getitem__",
                           side_effect=AssertionError("native execution wrapped every Task")):
                    result = executor.run(bound, outputs=("b",))
                self.assertEqual(result.outputs["b"], version + 0.25)
                self.assertEqual(result.spans, ())
                self.assertIsNone(backend._execution_bindings)
                self.assertFalse(backend._pending)

    def test_completed_cuda_event_is_queried_only_until_completion(self):
        event = SimpleNamespace(query=unittest.mock.Mock(return_value=True),
                                synchronize=unittest.mock.Mock())
        completion = _CudaCompletion(event, "cuda:0", 7, [object()])
        for _ in range(10):
            self.assertTrue(completion.done())
        self.assertEqual(completion.wait(), 7)
        event.query.assert_called_once()
        event.synchronize.assert_not_called()

    def test_custom_submit_keeps_bound_action_compatibility(self):
        from concurrent.futures import Future
        from tierweave.runtime.backends.torch import _FutureCompletion

        class CustomSubmit(ThreadBackend):
            def submit(self, task, dependencies):
                context = TaskContext(task.id, {key: item.value() for key, item in dependencies.items()}, self)
                future = Future()
                future.set_result(task.action(context))
                return _FutureCompletion(future)

        class CustomPrivateSubmit(ThreadBackend):
            _submit = CustomSubmit.submit

        for backend_type in (CustomSubmit, CustomPrivateSubmit):
            with self.subTest(backend=backend_type), backend_type() as backend:
                result = Executor(backend).run(
                    self.graph().bind(StepBindings(5, (), None, 0.25)), outputs=("b",),
                )
                self.assertEqual(result.outputs["b"], 5.25)

    def test_join_cursor_keeps_new_finalizer_work_and_first_failure(self):
        log = []
        class Work:
            def __init__(self, name, fail=False):
                self.name, self.fail = name, fail
            def wait(self):
                log.append(self.name)
                if self.fail:
                    raise RuntimeError(self.name)

        context = TaskContext("task", {}, None)
        def action(ctx):
            ctx.track_work(Work("first"))
            ctx.join_works()
            ctx.track_work(Work("failure", True))
            ctx.track_work(Work("last"))
            return 4
        finalizer = SimpleNamespace(finalize=lambda ctx: ctx.track_work(Work("finalizer")))
        value, error = _run_action(Task("task", Lane.CPU, action), context, finalizer)
        self.assertEqual(value, 4)
        self.assertEqual(str(error), "failure")
        self.assertEqual(log, ["first", "failure", "last", "finalizer"])
        with self.assertRaises(RuntimeError) as raised:
            context.join_works()
        self.assertIs(raised.exception, error)
        self.assertEqual(len(log), 4)

    def test_nested_join_only_attempts_each_record_once(self):
        context, log = TaskContext("task", {}, None), []

        def wait():
            log.append("outer")
            if len(log) == 1:
                context.track_work(SimpleNamespace(wait=lambda: log.append("nested")))
                context.join_works()

        context.track_work(SimpleNamespace(wait=wait))
        context.join_works()
        self.assertEqual(log, ["outer", "nested"])


class PreparedCollectiveTests(unittest.TestCase):
    def test_capability_index_is_readonly_and_pickle_keeps_original_evidence(self):
        import pickle
        from tierweave.runtime.coalescing import CoalescingCapability

        original = CoalescingCapability(True, "test", ("2.5", "cuda:0", (), 1, 0, (("g", (0,), "nccl", 2),)))
        with self.assertRaises(TypeError):
            original.routes["g"] = None
        restored = pickle.loads(pickle.dumps(original))
        self.assertEqual(restored, original)
        self.assertEqual(restored.routes, original.routes)

    def fixture(self):
        from test_collective_batch_runtime import CollectiveBatchRuntimeTests
        fixture = CollectiveBatchRuntimeTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        return fixture

    def test_batch_descriptor_reused_but_current_storage_overlap_rejected(self):
        fixture = self.fixture()
        context, tensors, calls = fixture.fixture()
        fixture.communicator.collective_batch(context, tensors, calls=calls)
        with patch("tierweave.runtime.coalescing._prepare_batch",
                   side_effect=AssertionError("warm batch reconstruction")):
            fixture.communicator.collective_batch(context, tensors, calls=calls)
            tensors[1].pointer = tensors[0].pointer
            with self.assertRaisesRegex(ValueError, "overlap"):
                fixture.communicator.collective_batch(context, tensors, calls=calls)

    def test_owned_route_revision_invalidates_capability_probe(self):
        fixture = self.fixture()
        from test_collective_batch_runtime import _Handle
        from tierweave.core import ParallelMesh
        from tierweave.runtime import ProcessGroups
        from tierweave.runtime.coalescing import probe_coalescing_capability
        import inspect

        mesh = ParallelMesh(1, 1)
        groups = ProcessGroups(mesh, 0, {spec.name: _Handle() for spec in mesh.groups()}, "nccl")
        with patch("tierweave.communication.backends.nccl.inspect.signature", wraps=inspect.signature) as inspected:
            first = probe_coalescing_capability(groups, "cuda:0")
            self.assertTrue(first.supported)
            self.assertIs(probe_coalescing_capability(groups, "cuda:0"), first)
            self.assertEqual(inspected.call_count, 1)
            groups.handles["world"] = _Handle()
            second = probe_coalescing_capability(groups, "cuda:0")
            self.assertTrue(second.supported)
            self.assertNotEqual(first.signature, second.signature)
            self.assertEqual(inspected.call_count, 2)


if __name__ == "__main__":
    unittest.main()
