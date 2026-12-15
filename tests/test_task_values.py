"""Declared task values preserve dependencies without native submission work."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
import subprocess
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.core import Lane, Task, TaskContext, TaskGraph
from tierweave.core.task_values import TaskValue
from tierweave.runtime import Executor, ThreadBackend


class _Payload:
    pass


class TaskValueDeclarationTests(unittest.TestCase):
    def test_identity_join_and_builtin_sequence_projections(self):
        marker = object()
        context = TaskContext("value", {
            "record": SimpleNamespace(output=marker),
            "tuple": (marker,), "list": [marker],
        }, None)
        self.assertIsNone(TaskValue()(context))
        self.assertIs(TaskValue("record")(context), context.get("record"))
        for source, item in (("tuple", 0), ("list", -1)):
            with self.subTest(source=source):
                self.assertIs(TaskValue(source, item=item)(context), marker)

    def test_alias_does_not_inspect_its_result(self):
        class Opaque:
            def __getattribute__(self, name):
                raise AssertionError("alias inspected its result")

        marker = Opaque()
        context = TaskContext("alias", {"source": marker}, None)
        self.assertIs(TaskValue("source")(context), marker)

    def test_invalid_declarations_are_rejected(self):
        for arguments in (
            {"source": ""}, {"source": 1}, {"attribute": "output"}, {"item": 0},
            {"source": "source", "attribute": ""},
            {"source": "source", "attribute": 2},
            {"source": "source", "item": True}, {"source": "source", "item": "field"},
            {"source": "source", "item": object()},
            {"source": "source", "attribute": "output", "item": 0},
        ):
            with self.subTest(arguments=arguments), self.assertRaises((TypeError, ValueError)):
                TaskValue(**arguments)

    def test_source_must_be_an_explicit_dependency(self):
        with self.assertRaises((TypeError, ValueError)):
            Task("projection", Lane.CPU, TaskValue("source"), ("different",))
        opaque = Task("projection", Lane.CPU, lambda context: None, ("different",))
        with self.assertRaises((TypeError, ValueError)):
            opaque.with_action(TaskValue("source"))

    def test_projection_rejection_does_not_invoke_user_code(self):
        observed = []

        class PropertyRecord:
            @property
            def output(self):
                observed.append("property")
                return 7

        class Indexed:
            @property
            def __class__(self):
                observed.append("class_property")
                return list

            def __getitem__(self, key):
                observed.append("getitem")
                return 7

        class Key:
            def __hash__(self):
                return 0

            def __eq__(self, other):
                observed.append("key_equality")
                return True

        class Meta(type):
            def __eq__(self, other):
                observed.append("metaclass_equality")
                return False

            def __getattribute__(self, name):
                observed.append("metaclass_attribute")
                return super().__getattribute__(name)

        class Custom(metaclass=Meta):
            pass

        class TupleSubclass(tuple):
            def __getitem__(self, key):
                observed.append("tuple_getitem")
                return super().__getitem__(key)

        class ListSubclass(list):
            def __getitem__(self, key):
                observed.append("list_getitem")
                return super().__getitem__(key)

        class DictSubclass(dict):
            def __getitem__(self, key):
                observed.append("dict_getitem")
                return super().__getitem__(key)

        sources = (PropertyRecord(), Indexed(), {Key(): 7}, Custom(),
                   TupleSubclass((7,)), ListSubclass((7,)), DictSubclass({0: 7}))
        observed.clear()
        for index, source in enumerate(sources):
            with self.subTest(index=index), self.assertRaises(TypeError):
                TaskValue("source", item=0)(TaskContext("projection", {"source": source}, None))
        self.assertEqual(observed, [])

    def test_selector_rejection_does_not_invoke_index_conversion(self):
        class Index(int):
            def __index__(self):
                raise AssertionError("custom index conversion")

        with self.assertRaises(TypeError):
            TaskValue("source", item=Index(0))

    def test_metadata_import_and_execution_do_not_load_torch(self):
        code = """
import sys
from tierweave.core import Lane, Task, TaskGraph
from tierweave.core.task_values import TaskValue
from tierweave.runtime import Executor, ThreadBackend
graph = TaskGraph()
graph.add(Task('source', Lane.CPU, lambda context: 11))
graph.add(Task('value', Lane.CPU, TaskValue('source'), ('source',)))
with ThreadBackend() as backend:
    assert Executor(backend).run(graph, outputs=('value',)).outputs['value'] == 11
assert 'torch' not in sys.modules
"""
        subprocess.run([sys.executable, "-B", "-c", code], check=True, capture_output=True, text=True)


class TaskValueExecutionTests(unittest.TestCase):
    def test_field_and_mapping_callbacks_keep_worker_execution(self):
        observed = []

        class Key:
            def __hash__(self):
                return 0

            def __eq__(self, other):
                observed.append(("key", threading.current_thread().name))
                return other == 0

        class Record:
            @property
            def output(self):
                observed.append(("property", threading.current_thread().name))
                return self.mapping[0]

        record = Record()
        record.mapping = {Key(): 7}
        graph = TaskGraph()
        graph.add(Task("source", Lane.CPU, lambda context: record))
        graph.add(Task("value", Lane.CPU, lambda context: context.get("source").output, ("source",)))
        self.assertNotIn("value", graph.execution_plan().task_values)
        with ThreadBackend() as backend:
            result = Executor(backend).run(graph, outputs=("value",))
        self.assertEqual(result.outputs["value"], 7)
        self.assertEqual([kind for kind, _ in observed], ["property", "key"])
        self.assertTrue(all(thread.startswith("tierweave-cpu") for _, thread in observed))

    def test_chain_and_join_skip_native_submissions_and_keep_logical_outputs(self):
        marker = object()
        graph = TaskGraph()
        graph.add(Task("source", Lane.CPU, lambda context: [(marker,)]))
        graph.add(Task("pair", Lane.CPU, TaskValue("source", item=0), ("source",)))
        graph.add(Task("item", Lane.CPU, TaskValue("pair", item=0), ("pair",)))
        graph.add(Task("alias", Lane.CPU, TaskValue("item"), ("item",)))
        graph.add(Task("joined", Lane.CPU, TaskValue(), ("item", "alias")))
        graph.add(Task("consumer", Lane.CPU,
                       lambda context: (context.get("alias"), context.get("joined")),
                       ("alias", "joined")))
        with ThreadBackend() as backend, patch.object(backend._pool, "submit", wraps=backend._pool.submit) as submit:
            result = Executor(backend).run(graph, outputs=("consumer", "item", "joined"))
            self.assertEqual(submit.call_count, 2)
        self.assertEqual(result.outputs["consumer"], (marker, None))
        self.assertIs(result.outputs["item"], marker)
        self.assertIsNone(result.outputs["joined"])
        self.assertEqual({span.task_id for span in result.spans}, set(graph.tasks))

    def test_projected_value_survives_source_cleanup_and_multiple_consumers(self):
        marker = object()
        record = [marker]
        graph = TaskGraph()
        graph.add(Task("record", Lane.CPU, lambda context: record))
        graph.add(Task("output", Lane.CPU, TaskValue("record", item=0), ("record",)))
        graph.add(Task("release", Lane.CPU, lambda context: context.get("record").clear(),
                       ("record", "output"), priority=20))
        for name in ("left", "right"):
            graph.add(Task(name, Lane.CPU, lambda context: context.get("output"), ("output", "release")))
        with ThreadBackend(workers=2) as backend:
            result = Executor(backend).run(graph, outputs=("output", "left", "right"))
        self.assertEqual(record, [])
        for name in ("output", "left", "right"):
            self.assertIs(result.outputs[name], marker)

    def test_warm_bound_runs_use_current_values_without_rebuilding_analysis(self):
        template = TaskGraph()
        template.add(Task("source", Lane.CPU, lambda context: context.bindings))
        template.add(Task("value", Lane.CPU, TaskValue("source", item=0), ("source",)))
        plan = template.execution_plan()
        with ThreadBackend() as backend:
            executor = Executor(backend)
            for marker in (_Payload(), _Payload()):
                bound = template.bind((marker,))
                self.assertIs(bound.execution_plan(), plan)
                self.assertEqual(bound.execution_signature(), template.execution_signature())
                with patch("tierweave.core.graph._topological_order", side_effect=AssertionError("repeated analysis")), \
                     patch.object(backend._pool, "submit", wraps=backend._pool.submit) as submit:
                    result = executor.run(bound, outputs=("value",))
                self.assertIs(result.outputs["value"], marker)
                self.assertEqual(submit.call_count, 1)

    def test_declaration_changes_invalidate_the_cached_plan(self):
        graph = TaskGraph()
        graph.add(Task("source", Lane.CPU, lambda context: (2, 5)))
        graph.add(Task("value", Lane.CPU, TaskValue("source", item=0), ("source",)))
        original_plan = graph.execution_plan()
        original_signature = graph.execution_signature()
        with ThreadBackend() as backend:
            executor = Executor(backend)
            self.assertEqual(executor.run(graph, outputs=("value",)).outputs["value"], 2)
            graph.tasks["value"] = replace(graph.tasks["value"], action=TaskValue("source", item=1))
            self.assertNotEqual(graph.execution_signature(), original_signature)
            self.assertIsNot(graph.execution_plan(), original_plan)
            self.assertEqual(executor.run(graph, outputs=("value",)).outputs["value"], 5)
            value_plan = graph.execution_plan()
            graph.tasks["value"] = replace(graph.tasks["value"], action=lambda context: context.get("source")[0])
            self.assertIsNot(graph.execution_plan(), value_plan)
            self.assertNotIn("value", graph.execution_plan().task_values)
            with patch.object(backend._pool, "submit", wraps=backend._pool.submit) as submit:
                self.assertEqual(executor.run(graph, outputs=("value",)).outputs["value"], 2)
                self.assertEqual(submit.call_count, 2)

    def test_shallow_copy_of_tasks_preserves_warm_graph_and_snapshot(self):
        class OrdinaryBackend(ThreadBackend):
            supports_task_values = False

        graph = TaskGraph()
        graph.add(Task("source", Lane.CPU, lambda context: (7, 11)))
        graph.add(Task("value", Lane.CPU, TaskValue("source", item=0), ("source",)))
        plan = graph.execution_plan()
        draft = copy(graph.tasks)
        snapshot = graph.copy()
        draft["value"] = draft["value"].with_action(TaskValue("source", item=1))
        self.assertEqual(draft["value"].action.item, 1)
        for current in (graph, snapshot):
            self.assertIs(current.execution_plan(), plan)
            for backend in (ThreadBackend, OrdinaryBackend):
                with backend() as worker:
                    self.assertEqual(Executor(worker).run(current, outputs=("value",)).outputs["value"], 7)

    def test_empty_join_needs_no_worker(self):
        graph = TaskGraph()
        graph.add(Task("joined", Lane.CPU, TaskValue()))
        with ThreadBackend() as backend, patch.object(backend._pool, "submit", wraps=backend._pool.submit) as submit:
            result = Executor(backend, max_in_flight=1).run(graph, outputs=("joined",))
            submit.assert_not_called()
        self.assertIsNone(result.outputs["joined"])

    def test_join_waits_for_all_tracked_work_before_host_consumer(self):
        entered = {key: threading.Event() for key in ("a", "b")}
        release = {key: threading.Event() for key in ("a", "b")}
        consumed = threading.Event()

        class Work:
            def __init__(self, key):
                self.key = key

            def wait(self):
                entered[self.key].set()
                if not release[self.key].wait(5):
                    raise RuntimeError("test did not release tracked work")

        def source(context, key):
            context.track_work(Work(key))
            return 3

        graph = TaskGraph()
        for key in ("a", "b"):
            graph.add(Task(key, Lane.CPU, lambda context, key=key: source(context, key)))
        graph.add(Task("joined", Lane.CPU, TaskValue(), ("a", "b")))
        graph.add(Task("consumer", Lane.CPU, lambda context: consumed.set(), ("joined",)))
        with ThreadBackend(workers=2) as backend, ThreadPoolExecutor(max_workers=1) as runner:
            future = runner.submit(Executor(backend).run, graph)
            try:
                self.assertTrue(all(event.wait(5) for event in entered.values()))
                release["a"].set()
                self.assertFalse(consumed.is_set())
                self.assertFalse(future.done())
            finally:
                for event in release.values():
                    event.set()
            future.result(timeout=5)
        self.assertTrue(consumed.is_set())

    def test_source_failure_prevents_join_and_consumer(self):
        consumer = Mock()
        failure = RuntimeError("source failed")

        def fail(context):
            raise failure

        graph = TaskGraph()
        graph.add(Task("source", Lane.CPU, fail))
        graph.add(Task("joined", Lane.CPU, TaskValue(), ("source",)))
        graph.add(Task("consumer", Lane.CPU, consumer, ("joined",)))
        with ThreadBackend() as backend:
            with self.assertRaises(RuntimeError) as caught:
                Executor(backend).run(graph)
            self.assertIs(caught.exception, failure)
        consumer.assert_not_called()

    def test_projection_failure_is_propagated_without_running_consumer(self):
        consumer = Mock()
        graph = TaskGraph()
        graph.add(Task("source", Lane.CPU, lambda context: ()))
        graph.add(Task("value", Lane.CPU, TaskValue("source", item=0), ("source",)))
        graph.add(Task("consumer", Lane.CPU, consumer, ("value",)))
        with ThreadBackend() as backend:
            with self.assertRaises(IndexError):
                Executor(backend).run(graph)
        consumer.assert_not_called()

    def test_opaque_noop_is_not_elided(self):
        observed = []
        graph = TaskGraph()
        graph.add(Task("empty", Lane.CPU, lambda context: observed.append("executed")))
        with ThreadBackend() as backend, patch.object(backend._pool, "submit", wraps=backend._pool.submit) as submit:
            Executor(backend).run(graph)
            self.assertEqual(submit.call_count, 1)
        self.assertEqual(observed, ["executed"])

    def test_resource_claim_requires_ordinary_submission(self):
        graph = TaskGraph()
        graph.add(Task("source", Lane.CPU, lambda context: 7))
        graph.add(Task("value", Lane.CPU, TaskValue("source"), ("source",), resources={"slot": 1}))
        self.assertNotIn("value", graph.execution_plan().task_values)
        with ThreadBackend() as backend, patch.object(backend._pool, "submit", wraps=backend._pool.submit) as submit:
            result = Executor(backend, capacities={"slot": 1}).run(graph, outputs=("value",))
            self.assertEqual(submit.call_count, 2)
        self.assertEqual(result.outputs["value"], 7)

    def test_communication_order_requires_ordinary_submission(self):
        graph = TaskGraph()
        graph.add(Task("source", Lane.CPU, lambda context: 7))
        graph.add(Task("ordered", Lane.CPU_COMM, TaskValue("source"), ("source",), communication_order=0))
        self.assertNotIn("ordered", graph.execution_plan().task_values)
        with ThreadBackend() as backend, \
             patch.object(backend._communication_pool, "submit", wraps=backend._communication_pool.submit) as submit:
            result = Executor(backend).run(graph, outputs=("ordered",))
            self.assertEqual(submit.call_count, 1)
        self.assertEqual(result.outputs["ordered"], 7)

    def test_custom_backend_submission_is_not_bypassed(self):
        class CustomBackend(ThreadBackend):
            def __init__(self):
                super().__init__()
                self.submitted = []

            def submit(self, task, dependencies):
                self.submitted.append(task.id)
                return super().submit(task, dependencies)

        graph = TaskGraph()
        graph.add(Task("source", Lane.CPU, lambda context: 9))
        graph.add(Task("value", Lane.CPU, TaskValue("source"), ("source",)))
        with CustomBackend() as backend:
            result = Executor(backend).run(graph, outputs=("value",))
            self.assertEqual(backend.submitted, ["source", "value"])
        self.assertEqual(result.outputs["value"], 9)


if __name__ == "__main__":
    unittest.main()
