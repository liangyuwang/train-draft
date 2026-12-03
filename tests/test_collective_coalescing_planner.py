"""Collective batching preserves certified ordering and declared value edges."""
from dataclasses import replace
import unittest

from tierweave.compiler import (
    describe_rank_graph, propose_collective_batches, rewrite_collective_batches, validate_joint_graphs,
)
from tierweave.core import (
    CommunicationCall, GroupRegistry, GroupSpec, Lane, ParallelTopology, SchedulingPolicy,
    Task, TaskContext, TaskGraph, validate_manifests,
)


def example(*, consumers="shared", count=3, group="world", operation="reduce", roots=None):
    graph = TaskGraph(scheduling=SchedulingPolicy({}, 64))
    graph.add(Task("producer", Lane.COMPUTE, lambda ctx: 7))
    calls = []
    for index in range(count):
        key = f"call{index}"
        graph.add(Task(key, Lane.COMM, lambda ctx, index=index: ctx.get("producer") + index,
                       ("producer",), communication_order=index, communication_queue=group))
        calls.append(CommunicationCall(index, group, operation, (4,), "float32",
            root=(roots[index] if roots is not None else 0) if operation in {"reduce", "broadcast"} else None,
            communication_queue=group))
    if consumers == "shared":
        names = tuple(f"call{index}" for index in range(count))
        graph.add(Task("consumer", Lane.COMPUTE, lambda ctx: sum(ctx.get(key) for key in names), names))
    elif consumers == "independent":
        for index in range(count):
            key = f"call{index}"
            graph.add(Task(f"consumer{index}", Lane.COMPUTE, lambda ctx, key=key: ctx.get(key), (key,)))
    return graph, tuple(calls)


def factory(members):
    return lambda ctx: {task.id: task.action(replace(ctx, task_id=task.id)) for task in members}


def propose(graph, calls, **kwargs):
    return propose_collective_batches(graph, calls,
        eligible_task_ids=tuple(key for key, task in graph.tasks.items() if task.communication_order is not None),
        **{"max_ops": 8, "max_bytes": 1024, **kwargs})


class CollectiveProposalTests(unittest.TestCase):
    def test_common_ready_and_consumer_boundary_forms_one_batch(self):
        graph, calls = example()
        self.assertEqual(propose(graph, calls), ((0, 1, 2),))

    def test_independent_consumers_require_explicit_ready_mode(self):
        graph, calls = example(consumers="independent")
        self.assertEqual(propose(graph, calls), ())
        self.assertEqual(propose(graph, calls, preserve_consumers=False), ((0, 1, 2),))

    def test_implicit_communication_order_does_not_prove_consumer_safety(self):
        graph, calls = example(consumers=None, count=2)
        graph.add(Task("consumer", Lane.COMPUTE, lambda ctx: ctx.get("call1"), ("call1",)))
        self.assertIn("call0", graph.effective_dependencies()["call1"])
        self.assertEqual(propose(graph, calls), ())

    def test_count_and_byte_limits_partition_without_padding(self):
        graph, calls = example(count=5)
        self.assertEqual(propose(graph, calls, max_ops=2), ((0, 1), (2, 3)))
        self.assertEqual(propose(graph, calls, max_bytes=32), ((0, 1), (2, 3)))
        self.assertEqual(propose(graph, calls, max_bytes=15), ())

    def test_different_producer_priority_resources_or_operation_break_runs(self):
        for changed in ("producer", "priority", "resource", "operation", "dtype"):
            with self.subTest(changed=changed):
                graph, calls = example(consumers=None)
                if changed == "producer":
                    graph.add(Task("other", Lane.COMPUTE, lambda ctx: 1))
                    graph.tasks["call1"] = replace(graph.tasks["call1"], dependencies=("other",))
                elif changed == "priority":
                    graph.tasks["call1"] = replace(graph.tasks["call1"], priority=1)
                elif changed == "resource":
                    graph.scheduling = SchedulingPolicy({"network": 3}, 64)
                    graph.tasks["call1"] = replace(graph.tasks["call1"], resources={"network": 1})
                elif changed == "operation":
                    calls = (calls[0], replace(calls[1], operation="broadcast"), calls[2])
                else:
                    calls = (calls[0], replace(calls[1], dtype="float64"), calls[2])
                self.assertEqual(propose(graph, calls), ())

    def test_limits_and_eligible_ids_are_validated(self):
        graph, calls = example()
        for options in ({"max_ops": True}, {"max_ops": 1}, {"max_bytes": 0}, {"preserve_consumers": 1}):
            with self.subTest(options=options), self.assertRaises((TypeError, ValueError)):
                propose(graph, calls, **options)
        with self.assertRaisesRegex(ValueError, "exist"):
            propose_collective_batches(graph, calls, eligible_task_ids=("absent",), max_ops=2, max_bytes=100)

    def test_unavailable_nccl_dtypes_are_not_proposed(self):
        graph, calls = example(count=2)
        for dtype in ("int16", "complex64", "complex128", "unknown"):
            with self.subTest(dtype=dtype):
                converted = tuple(replace(call, dtype=dtype) for call in calls)
                self.assertEqual(propose(graph, converted), ())
                with self.assertRaisesRegex(ValueError, "matching producers"):
                    rewrite_collective_batches(graph, converted, ((0, 1),), factory)


class CollectiveRewriteTests(unittest.TestCase):
    def test_values_are_projected_without_alias_tasks_or_host_waits(self):
        graph, calls = example()
        rewritten, manifest = rewrite_collective_batches(graph, calls, propose(graph, calls), factory)
        self.assertEqual(set(rewritten.tasks), {"producer", "call0/coalesced", "consumer"})
        self.assertEqual(rewritten.tasks["consumer"].dependencies, ("call0/coalesced",))
        batch = rewritten.tasks["call0/coalesced"]
        context = TaskContext(batch.id, {"producer": 7}, object(), lane=Lane.COMM,
                              communication_order=0, communication_queue="world", coalesced=(0, 1, 2))
        values = batch.action(context)
        self.assertEqual(values, {"call0": 7, "call1": 8, "call2": 9})
        consumer = TaskContext("consumer", {batch.id: values}, context.backend)
        self.assertEqual(rewritten.tasks["consumer"].action(consumer), 24)
        self.assertEqual(manifest[0].coalesced, calls)
        self.assertEqual(batch.coalesced, (0, 1, 2))
        self.assertEqual(set(graph.tasks), {"producer", "call0", "call1", "call2", "consumer"})
        self.assertIsNone(rewritten.fused_certificate)

    def test_projection_preserves_context_state_and_retention(self):
        graph, calls = example(count=2)
        sentinel = object()

        def consume(context):
            context.track_work(sentinel)
            context.retain(context.get("call0"))
            return context.bindings, context.backend, context.coalesced

        graph.tasks["consumer"] = replace(graph.tasks["consumer"], action=consume)
        rewritten, _ = rewrite_collective_batches(graph, calls, ((0, 1),), factory)
        context = TaskContext("consumer", {"call0/coalesced": {"call0": 10, "call1": 20}}, object(),
                              bindings=object(), coalesced=(10, 11))
        self.assertEqual(rewritten.tasks["consumer"].action(context),
                         (context.bindings, context.backend, (10, 11)))
        self.assertEqual(context.works, [sentinel])
        self.assertEqual(context.retained, [10])

    def test_projection_does_not_leak_aggregate_dictionary_as_an_extra_input(self):
        graph, calls = example(count=2)
        graph.tasks["consumer"] = replace(graph.tasks["consumer"], action=lambda ctx: dict(ctx.values))
        rewritten, _ = rewrite_collective_batches(graph, calls, ((0, 1),), factory)
        context = TaskContext("consumer", {"call0/coalesced": {"call0": 10, "call1": 20}}, object())
        self.assertEqual(rewritten.tasks["consumer"].action(context), {"call0": 10, "call1": 20})
        self.assertEqual(context.values, {"call0/coalesced": {"call0": 10, "call1": 20}})

    def test_rewrite_rejects_noncontiguous_members_and_different_producers(self):
        graph, calls = example()
        for batches in (((0, 2),), ((0, 1), (1, 2)), ((2, 1),)):
            with self.subTest(batches=batches), self.assertRaises(ValueError):
                rewrite_collective_batches(graph, calls, batches, factory)
        graph.tasks["call1"] = replace(graph.tasks["call1"], dependencies=("call0",))
        with self.assertRaisesRegex(ValueError, "matching producers"):
            rewrite_collective_batches(graph, calls, ((0, 1),), factory)

    def test_task_signature_and_copy_include_batch_members(self):
        graph, calls = example(count=2)
        rewritten, _ = rewrite_collective_batches(graph, calls, ((0, 1),), factory)
        signature = rewritten.execution_signature()
        self.assertEqual(rewritten.copy().execution_signature(), signature)
        rewritten.tasks["call0/coalesced"] = replace(rewritten.tasks["call0/coalesced"], coalesced=(0, 2))
        self.assertNotEqual(rewritten.execution_signature(), signature)

    def test_later_batch_consumes_projected_results_from_earlier_batch(self):
        graph, calls = example(count=4)
        for index in (2, 3):
            key = f"call{index}"
            graph.tasks[key] = replace(graph.tasks[key], dependencies=("call0", "call1"),
                action=lambda ctx, index=index: ctx.get("call0") + ctx.get("call1") + index)
        batches = propose(graph, calls)
        self.assertEqual(batches, ((0, 1), (2, 3)))
        graph, _ = rewrite_collective_batches(graph, calls, batches, factory)
        first = graph.tasks["call0/coalesced"].action(
            TaskContext("call0/coalesced", {"producer": 7}, None))
        second = graph.tasks["call2/coalesced"].action(
            TaskContext("call2/coalesced", {"call0/coalesced": first}, None))
        self.assertEqual(second, {"call2": 17, "call3": 18})
        self.assertEqual(graph.tasks["consumer"].action(TaskContext(
            "consumer", {"call0/coalesced": first, "call2/coalesced": second}, None)), 50)


class CollectiveCertificationTests(unittest.TestCase):
    def test_atomic_members_match_manifest_and_joint_graph(self):
        graph, calls = example(count=2)
        graph, calls = rewrite_collective_batches(graph, calls, ((0, 1),), factory)
        mesh = ParallelTopology(GroupRegistry(2))
        description = describe_rank_graph(graph)
        validate_joint_graphs(mesh, {0: description, 1: description}, {0: calls, 1: calls})
        bad = replace(description, coalesced_tasks={"call0/coalesced": (0, 2)})
        with self.assertRaisesRegex(ValueError, "coalesced members"):
            validate_joint_graphs(mesh, {0: description, 1: bad}, {0: calls, 1: calls})

    def test_disjoint_rooted_batches_allow_different_owners(self):
        groups = (GroupSpec("left", "dp", (0, 1)), GroupSpec("right", "dp", (2, 3)))
        mesh = ParallelTopology(GroupRegistry(4, groups))
        descriptions, manifests = {}, {}
        for group, roots in (("left", (0, 1)), ("right", (2, 3))):
            graph, calls = example(count=2, group=group, roots=roots)
            graph, calls = rewrite_collective_batches(graph, calls, ((0, 1),), factory)
            for rank in mesh.registry.resolve(group).ranks:
                descriptions[rank], manifests[rank] = describe_rank_graph(graph), calls
        validate_joint_graphs(mesh, descriptions, manifests)

    def test_member_root_and_signature_disagreement_reject_before_execution(self):
        graph, calls = example(count=2)
        _, batches = rewrite_collective_batches(graph, calls, ((0, 1),), factory)
        groups = (GroupSpec("world", "world", (0, 1)),)
        changed = replace(batches[0], coalesced=(calls[0], replace(calls[1], shape=(8,))))
        with self.assertRaisesRegex(ValueError, "members/boundaries"):
            validate_manifests(groups, {0: batches, 1: (changed,)})
        bad_root = replace(batches[0], coalesced=(calls[0], replace(calls[1], root=9)))
        with self.assertRaisesRegex(ValueError, "root"):
            validate_manifests(groups, {0: (bad_root,), 1: (bad_root,)})

    def test_shadow_member_cannot_represent_an_individual_joint_operation(self):
        groups = (GroupSpec("left", "dp", (0, 1)), GroupSpec("right", "dp", (2, 3)))
        mesh = ParallelTopology(GroupRegistry(4, groups))
        left, left_calls = example(count=2, group="left", roots=(0, 1))
        left, left_calls = rewrite_collective_batches(left, left_calls, ((0, 1),), factory)
        right, right_calls = example(count=1, group="right", roots=(2,))
        right.tasks["call0"] = replace(right.tasks["call0"], communication_order=1)
        right_calls = (replace(right_calls[0], order=1),)
        with self.assertRaisesRegex(ValueError, "matching batch boundaries"):
            validate_joint_graphs(mesh,
                {0: describe_rank_graph(left), 1: describe_rank_graph(left),
                 2: describe_rank_graph(right), 3: describe_rank_graph(right)},
                {0: left_calls, 1: left_calls, 2: right_calls, 3: right_calls})

    def test_hidden_member_ordinals_cannot_overlap_or_reorder_later_calls(self):
        graph, calls = example(count=3)
        _, batches = rewrite_collective_batches(graph, calls, ((0, 1),), factory)
        groups = (GroupSpec("world", "world", (0, 1)),)
        overlap = (batches[0], calls[1], calls[2])
        with self.assertRaisesRegex(ValueError, "overlaps"):
            validate_manifests(groups, {0: overlap, 1: overlap})
        reordered = (replace(batches[0], coalesced=(calls[0], calls[2])), calls[1])
        with self.assertRaisesRegex(ValueError, "reorder"):
            validate_manifests(groups, {0: reordered, 1: reordered})

    def test_batch_declarations_reject_nested_mixed_and_ambiguous_members(self):
        graph, calls = example(count=2)
        _, batches = rewrite_collective_batches(graph, calls, ((0, 1),), factory)
        batch = batches[0]
        for options in (
            {"coalesced": calls[:1]}, {"coalesced": calls[::-1]}, {"order": 1},
            {"root": 0}, {"shape": (4,)}, {"communication_queue": None},
            {"coalesced": (calls[0], replace(calls[1], operation="broadcast"))},
            {"coalesced": (calls[0], replace(calls[1], dtype="float64"))},
            {"coalesced": (batch, calls[1])},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                replace(batch, **options)

    def test_cpu_call_may_interleave_ordinals_without_joining_device_batch(self):
        graph, calls = example(count=2)
        graph.tasks["call1"] = replace(graph.tasks["call1"], communication_order=2)
        graph.add(Task("host", Lane.CPU_COMM, lambda ctx: None, communication_order=1))
        host = CommunicationCall(1, "world", "all_reduce_sum", (1,), "float32", domain="cpu")
        calls = (calls[0], host, replace(calls[1], order=2))
        self.assertEqual(propose(graph, calls), ((0, 2),))
        graph, calls = rewrite_collective_batches(graph, calls, ((0, 2),), factory)
        mesh = ParallelTopology(GroupRegistry(2))
        description = describe_rank_graph(graph)
        validate_joint_graphs(mesh, {0: description, 1: description}, {0: calls, 1: calls})


if __name__ == "__main__":
    unittest.main()
