"""Communication queue routing and early NCCL evidence without a GPU install."""
from __future__ import annotations

from dataclasses import replace
import gc
import os
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

from tierweave.compiler import certify_distributed_graphs
from tierweave.core import Lane, Task, TaskContext, TaskGraph
from tierweave.runtime import Communicator, Executor, ProcessGroups
from tierweave.runtime.communication_policy import CommunicationCapability, prepare_nccl_environment
from test_communication_queues import fixture
from test_fused_runtime import _Stream, backend_fixture


def groups_for(mesh):
    return SimpleNamespace(
        rank=0, specs={group.name: group for group in mesh.groups()},
        handles={group.name: object() for group in mesh.groups()},
        communication_capability=lambda: CommunicationCapability(True, "test evidence", (2, 26, 0), "test"),
    )


def prepared_backend(mesh, *, concurrent=True, delays=()):
    backend, cuda, log = backend_fixture(delays=delays)
    groups = groups_for(mesh)
    streams = []

    def stream(**kwargs):
        value = _Stream(f"queue{len(streams)}", log)
        value.wait_stream = lambda other: log.append(("wait_stream", value.lane, other.lane))
        streams.append(value)
        return value

    cuda.Stream = stream
    backend.configure_communication(groups, concurrent=concurrent)
    return backend, cuda, log, groups, streams


class CommunicationQueueRuntimeTests(unittest.TestCase):
    def test_cross_queue_submission_does_not_wait_for_other_completion(self):
        mesh, graphs, manifests = fixture()
        backend, cuda, log, _, streams = prepared_backend(mesh, delays=(None, 0, 0))
        order = []
        payloads = []

        class Payload:
            pass

        def first(ctx):
            # A second engine's preflight must not switch this graph's route.
            ctx.backend.validate_graph(TaskGraph(communication_concurrency=False))
            self.assertTrue(ctx.backend._graph_communication_concurrency)
            value = Payload()
            payloads.append(weakref.ref(value))
            order.append((ctx.task_id, ctx.communication_queue))
            return value

        def second(ctx):
            self.assertFalse(cuda.events[0].ready)
            self.assertIsNotNone(payloads[0](), "An in-flight send lost its buffer")
            order.append((ctx.task_id, ctx.communication_queue))
            cuda.events[0].ready = True

        def third(ctx):
            order.append((ctx.task_id, ctx.communication_queue))

        for graph in graphs.values():
            for key, action in (("a", first), ("b", second), ("c", third)):
                graph.tasks[key] = replace(graph.tasks[key], action=action)
        graph = certify_distributed_graphs(mesh, graphs, manifests)[0]
        try:
            Executor(backend, max_in_flight=8).run(graph)
            self.assertEqual(order, [("a", "left"), ("b", "right"), ("c", "left")])
            self.assertEqual(len(streams), 2)
            self.assertEqual(len([item for item in log if item[0] == "wait_stream"]), 2)
            waits = [item for item in log if item[0] == "wait_event"]
            self.assertEqual(waits, [])  # Same-queue c inherits a's native stream order.
            gc.collect()
            self.assertIsNone(payloads[0]())
        finally:
            for event in cuda.events:
                event.ready = True
            backend.close()

    def test_serial_fallback_uses_original_stream_and_completion_dependencies(self):
        mesh, graphs, manifests = fixture(concurrent=False)
        backend, _, log, _, streams = prepared_backend(mesh, concurrent=False)
        for graph in graphs.values():
            for key, task in tuple(graph.tasks.items()):
                graph.tasks[key] = replace(task, action=lambda ctx: None)
        graph = certify_distributed_graphs(mesh, graphs, manifests)[0]
        with backend:
            Executor(backend, max_in_flight=8).run(graph)
        self.assertEqual(streams, [])
        self.assertFalse(any(item[0] == "wait_event" for item in log))

    def test_reused_queues_inherit_each_graph_boundary_readiness_fence(self):
        mesh, graphs, manifests = fixture()
        for graph in graphs.values():
            for key, task in tuple(graph.tasks.items()):
                graph.tasks[key] = replace(task, action=lambda ctx: None)
        graph = certify_distributed_graphs(mesh, graphs, manifests)[0]
        backend, _, log, _, streams = prepared_backend(mesh)
        with backend:
            executor = Executor(backend, max_in_flight=8)
            executor.run(graph)
            first_waits = [item for item in log if item[0] == "wait_stream"]
            self.assertEqual(len(first_waits), 2)
            log.clear()
            with patch("tierweave.runtime.backends.torch.sorted", create=True,
                       side_effect=AssertionError("Warm queue topology was sorted again")):
                executor.run(graph)
            self.assertEqual([item for item in log if item[0] == "wait_stream"], first_waits)
            self.assertEqual(len(streams), 2, "Queue streams should be reused across graphs")

    def test_true_cross_queue_dependency_still_joins_producer_event(self):
        mesh, graphs, manifests = fixture()
        for graph in graphs.values():
            for key, task in tuple(graph.tasks.items()):
                graph.tasks[key] = replace(task, action=lambda ctx: None)
            graph.tasks["b"] = replace(graph.tasks["b"], dependencies=("a",))
        graph = certify_distributed_graphs(mesh, graphs, manifests)[0]
        backend, cuda, log, _, streams = prepared_backend(mesh)
        with backend:
            Executor(backend, max_in_flight=8).run(graph)
        self.assertEqual([item for item in log if item[0] == "wait_event"],
                         [("wait_event", streams[1].lane, cuda.events[0])])

    def test_uncertified_or_unnegotiated_queues_fail_before_actions(self):
        mesh, graphs, manifests = fixture()
        backend, _, _, _, _ = prepared_backend(mesh)
        with backend, self.assertRaisesRegex(ValueError, "certification"):
            Executor(backend, max_in_flight=8).run(graphs[0])
        graph = certify_distributed_graphs(mesh, graphs, manifests)[0]
        backend, _, _ = backend_fixture()
        with backend, self.assertRaisesRegex(ValueError, "negotiated"):
            Executor(backend, max_in_flight=8).run(graph)

    def test_routes_and_negotiated_choice_are_frozen(self):
        mesh, graphs, _ = fixture()
        backend, _, _, groups, _ = prepared_backend(mesh)
        try:
            backend.validate_graph(graphs[0])
            with self.assertRaisesRegex(ValueError, "Rebuild"):
                backend.configure_communication(groups, concurrent=False)
            with self.assertRaisesRegex(ValueError, "bound process-group"):
                backend.validate_communication_queue("left", groups_for(mesh))
            groups.handles["left"] = object()
            with self.assertRaisesRegex(ValueError, "routes changed"):
                backend.validate_graph(graphs[0])
        finally:
            backend.close()

    def test_two_backend_instances_cannot_execute_on_one_cuda_device(self):
        first, _, _ = backend_fixture()
        second, _, _ = backend_fixture()
        first.device.index = second.device.index = 7
        try:
            first.acquire_execution()
            with self.assertRaisesRegex(RuntimeError, "Another backend"):
                second.acquire_execution()
            with self.assertRaisesRegex(RuntimeError, "Another backend"):
                second.submit(Task("direct", Lane.COMPUTE, lambda ctx: None), {})
            first.release_execution()
            second.acquire_execution()
            second.release_execution()
        finally:
            first.close()
            second.close()

    def test_direct_async_work_keeps_device_owned_until_drained_or_closed(self):
        first, cuda, _ = backend_fixture(delays=(None,))
        second, _, _ = backend_fixture()
        first.device.index = second.device.index = 8
        try:
            first.submit(Task("direct", Lane.COMPUTE, lambda ctx: None), {})
            with self.assertRaisesRegex(RuntimeError, "unfinished"):
                first.acquire_execution()
            with self.assertRaisesRegex(RuntimeError, "Another backend"):
                second.acquire_execution()
            cuda.events[0].ready = True
            first.acquire_execution()
            first.release_execution()
            second.acquire_execution()
            second.release_execution()
        finally:
            first.close()
            second.close()

    def test_communicator_rejects_undeclared_group_before_launch(self):
        mesh, _, _ = fixture()
        groups = groups_for(mesh)
        ctx = TaskContext("test", {}, None, lane=Lane.COMM,
                          communication_order=0, communication_queue="left")
        module = ModuleType("torch")
        dist = ModuleType("torch.distributed")
        module.distributed = dist
        with patch.dict("sys.modules", {"torch": module, "torch.distributed": dist}):
            with self.assertRaisesRegex(ValueError, "queue must match"):
                Communicator(groups)._prepare(ctx, "right")


class NcclCapabilityTests(unittest.TestCase):
    def setUp(self):
        self.torch = ModuleType("torch")
        self.dist = ModuleType("torch.distributed")
        self.initialized = False
        self.version = (2, 26, 0)
        self.dist.is_initialized = lambda: self.initialized
        self.dist.all_gather_object = lambda outputs, packet, **kw: outputs.__setitem__(slice(None), [packet] * len(outputs))
        self.torch.distributed = self.dist
        self.torch.cuda = SimpleNamespace(nccl=SimpleNamespace(version=lambda: self.version))
        for change in (
            patch.dict("sys.modules", {"torch": self.torch, "torch.distributed": self.dist}),
            patch.dict(os.environ, {}, clear=True),
            patch("tierweave.runtime.communication_policy._prepared", None),
        ):
            change.start()
            self.addCleanup(change.stop)

    def test_preparation_is_automatic_early_and_survives_distributed_init(self):
        result = prepare_nccl_environment()
        self.assertTrue(result.supported)
        self.assertEqual(os.environ["NCCL_LAUNCH_ORDER_IMPLICIT"], "1")
        self.initialized = True
        self.assertEqual(prepare_nccl_environment(), result)

    def test_late_unknown_setup_never_mutates_environment_or_claims_support(self):
        self.initialized = True
        self.assertFalse(prepare_nccl_environment().supported)
        self.assertNotIn("NCCL_LAUNCH_ORDER_IMPLICIT", os.environ)
        os.environ["NCCL_LAUNCH_ORDER_IMPLICIT"] = "1"
        self.assertFalse(prepare_nccl_environment().supported)

    def test_explicit_disabled_old_nccl_and_changed_configuration_fall_back(self):
        os.environ["NCCL_LAUNCH_ORDER_IMPLICIT"] = "0"
        self.assertFalse(prepare_nccl_environment().supported)
        self.assertEqual(os.environ["NCCL_LAUNCH_ORDER_IMPLICIT"], "0")
        del os.environ["NCCL_LAUNCH_ORDER_IMPLICIT"]
        self.version = (2, 25, 0)
        self.assertFalse(prepare_nccl_environment().supported)
        self.assertNotIn("NCCL_LAUNCH_ORDER_IMPLICIT", os.environ)
        self.version = (2, 26, 0)
        self.assertTrue(prepare_nccl_environment().supported)
        os.environ["NCCL_LAUNCH_ORDER_IMPLICIT"] = "0"
        self.assertFalse(prepare_nccl_environment().supported)

    def test_external_process_groups_never_inherit_unproven_early_evidence(self):
        prepare_nccl_environment()
        mesh, _, _ = fixture()
        groups = groups_for(mesh)
        external = ProcessGroups(mesh, 0, groups.handles, "nccl")
        self.assertFalse(external.communication_capability().supported)

    def test_created_groups_bind_verified_initialization_and_immutable_handles(self):
        mesh, _, _ = fixture()
        prepare_nccl_environment()
        self.initialized = True
        self.dist.get_rank = lambda: 0
        self.dist.get_world_size = lambda: mesh.world_size
        self.dist.new_group = lambda **kwargs: object()
        self.dist.group = SimpleNamespace(WORLD=object())
        self.dist.get_backend = lambda group: "nccl"
        groups = ProcessGroups.create(mesh, warmup=False)
        self.assertTrue(groups.communication_capability().supported)
        groups.handles["left"] = object()
        self.assertFalse(groups.communication_capability().supported)

    def test_world_group_backend_must_also_be_verified_nccl(self):
        mesh, _, _ = fixture()
        prepare_nccl_environment()
        self.initialized = True
        self.dist.get_rank = lambda: 0
        self.dist.get_world_size = lambda: mesh.world_size
        self.dist.new_group = lambda **kwargs: object()
        self.dist.group = SimpleNamespace(WORLD=object())
        self.dist.get_backend = lambda group: "gloo" if group is self.dist.group.WORLD else "nccl"
        groups = ProcessGroups.create(mesh, warmup=False)
        self.assertFalse(groups.communication_capability().supported)


if __name__ == "__main__":
    unittest.main()
