"""Shared update-graph contracts; no tensor runtime is needed to compile them.

These test definitions were added during a source-only implementation pass.
They are intended to run later in the validation environment.
"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core import Lane, Task, TaskContext, TaskGraph
from tierweave.training.state.layout import BucketLayout
from tierweave.core.storage import ParameterRegion
from tierweave.runtime import Residency
from tierweave.training import UpdateGraphBuilder


def graph_fixture(keys=("right", "left"), *, owner=0):
    graph = TaskGraph()
    graph.add(Task("begin", Lane.COMPUTE, lambda ctx: None))
    graph.add(Task("pipeline_ready", Lane.CPU, lambda ctx: None, ("begin",)))
    last_backward = {}
    reader_releases = {}
    for key in keys:
        backward = f"backward/{key}"
        last_backward[key] = backward
        graph.add(Task(backward, Lane.COMPUTE, lambda ctx: None, ("begin",)))
        reader_releases[key] = (f"release/{key}/0", f"release/{key}/1")
        for release in reader_releases[key]:
            graph.add(Task(release, Lane.CPU, lambda ctx: None, (backward,)))
    store = SimpleNamespace(
        rank=0,
        device=SimpleNamespace(type="cpu"),
        entries={key: SimpleNamespace(
            spec=SimpleNamespace(owner_rank=owner, dtype="bfloat16", residency=Residency.RESIDENT),
            gradient=SimpleNamespace(shape=(3, 4)),
            backing=SimpleNamespace(shape=(3, 4)),
        ) for key in keys},
    )
    return graph, store, last_backward, reader_releases


def settings(*, window=2, finite=True, clipping=None):
    return SimpleNamespace(optimizer_window=window, check_finite=finite, max_grad_norm=clipping)


class UpdateGraphTests(unittest.TestCase):
    def builder(self, store, *, config=None, orders=None, communicator=None):
        keys = tuple(store.entries)
        return UpdateGraphBuilder(
            store, keys, keys, config or settings(), communicator,
            {key: "dense_dp/0" for key in keys}, 0, communication_orders=orders,
        )

    def test_local_updates_keep_reduction_order_without_publication_collectives(self):
        graph, store, backward, releases = graph_fixture()
        result = self.builder(store).build(graph, begin_id="begin", last_backward=backward,
                                          reader_releases=releases)
        self.assertEqual(graph.communication_sequence(), (
            "step0/reduce/right", "step0/reduce/left", "step0/global_statistics",
        ))
        self.assertEqual(result.statistics_id, "step0/global_statistics")
        self.assertEqual(result.acceptance_id, "step0/accept_gradients")
        self.assertEqual(result.commits, ("step0/publish/right/commit", "step0/publish/left/commit"))
        graph.validate()

    def test_offload_state_staging_waits_for_phase_but_finite_only_compute_remains_speculative(self):
        graph, store, backward, releases = graph_fixture()
        self.builder(store).build(graph, begin_id="begin", last_backward=backward,
            reader_releases=releases, commit_dependencies=("pipeline_ready",))
        for key in store.entries:
            apply = graph.tasks[f"step0/optimizer/{key}/apply"]
            self.assertIn("pipeline_ready", apply.dependencies)
            self.assertIn("step0/accept_gradients", apply.dependencies)
            self.assertTrue(set(releases[key]) <= set(apply.dependencies))
            self.assertNotIn("pipeline_ready", graph.tasks[f"step0/optimizer/{key}/stage"].dependencies)
            self.assertIn("step0/optimizer_phase_ready", graph.tasks[f"step0/optimizer/{key}/stage"].dependencies)
            self.assertIn("pipeline_ready", graph.tasks["step0/optimizer_phase_ready"].dependencies)
            self.assertNotIn("step0/accept_gradients", graph.tasks[f"step0/optimizer/{key}/compute"].dependencies)
            self.assertIn("pipeline_ready", graph.tasks[f"step0/publish/{key}/stage"].dependencies)

    def test_custom_communication_slots_compose_with_existing_pp_work(self):
        graph, store, backward, releases = graph_fixture()
        graph.add(Task("pp_transfer", Lane.COMM, lambda ctx: None, ("begin",), communication_order=0))
        orders = {"reduce/right": 2, "reduce/left": 3, "statistics": 7,
                  "publish/right": 9, "publish/left": 10}
        self.builder(store, orders=orders).build(graph, begin_id="begin", last_backward=backward,
            reader_releases=releases, reduction_dependencies=("pp_transfer",))
        self.assertEqual(graph.communication_sequence()[0], "pp_transfer")
        self.assertEqual(graph.tasks["step0/reduce/right"].communication_order, 2)
        self.assertIn("pp_transfer", graph.tasks["step0/reduce/left"].dependencies)

    def test_nonowner_has_publication_and_commit_fence_but_no_optimizer(self):
        graph, store, backward, releases = graph_fixture(owner=1)
        communicator = SimpleNamespace(groups=SimpleNamespace(
            resolve=lambda name: (SimpleNamespace(ranks=(0, 1)), None)))
        result = self.builder(store, communicator=communicator).build(
            graph, begin_id="begin", last_backward=backward, reader_releases=releases,
            commit_dependencies=("pipeline_ready",),
        )
        self.assertFalse(any("/optimizer/" in key for key in graph.tasks))
        for key in store.entries:
            self.assertIn("pipeline_ready", graph.tasks[f"step0/publish/{key}/stage"].dependencies)
        self.assertEqual([call.operation for call in result.manifest],
                         ["reduce", "reduce", "all_reduce_max", "broadcast", "broadcast"])
        self.assertTrue(all(call.root == 1 for call in result.manifest if call.operation in {"reduce", "broadcast"}))

    def test_clipping_consumes_accepted_scalar_before_gpu_update(self):
        graph, store, backward, releases = graph_fixture()
        result = self.builder(store, config=settings(finite=False, clipping=1.0)).build(
            graph, begin_id="begin", last_backward=backward, reader_releases=releases)
        self.assertIsNotNone(result.acceptance_id)
        for key in store.entries:
            task = graph.tasks[f"step0/optimizer/{key}/compute"]
            self.assertIn(result.acceptance_id, task.dependencies)
            self.assertNotIn(result.statistics_id, task.dependencies)
            store.compute_bucket_update = lambda key, state, ctx, *, coefficient: coefficient
            ctx = TaskContext(task.id, {result.acceptance_id: 0.125,
                                       f"step0/optimizer/{key}/load": object()}, None)
            self.assertEqual(task.action(ctx), 0.125)

    def test_fp32_statistics_manifests_use_one_collective(self):
        communicator = SimpleNamespace(groups=SimpleNamespace(
            resolve=lambda name: (SimpleNamespace(ranks=(0, 1)), None)))
        for clipping in (None, 1.0):
            with self.subTest(clipping=clipping):
                graph, store, backward, releases = graph_fixture()
                result = self.builder(store, config=settings(clipping=clipping), communicator=communicator).build(
                    graph, begin_id="begin", last_backward=backward, reader_releases=releases)
                calls = [call for call in result.manifest if call.group == "world"]
                expected = [("all_reduce_max", (1,), "float32")] if clipping is None else [
                    ("all_reduce_sum", (2,), "float32")]
                self.assertEqual([(call.operation, call.shape, call.dtype) for call in calls], expected)
                self.assertNotIn("step0/normalized_gradient_statistics", graph.tasks)
                self.assertNotIn("step0/global_gradient_scale", graph.tasks)
                self.assertNotIn("step0/gradient_scale_device", graph.tasks)
                self.assertEqual(graph.tasks["step0/statistics_host"].dependencies, (result.statistics_id,))

    def test_only_final_owner_gradients_enter_norm(self):
        graph, store, backward, releases = graph_fixture()
        store.entries["left"].spec.owner_rank = 1
        communicator = SimpleNamespace(groups=SimpleNamespace(
            resolve=lambda name: (SimpleNamespace(ranks=(0, 1)), None)))
        seen = []

        def calculate(gradients, *, device):
            seen.extend(gradients)
            self.assertIs(device, store.device)
            return "fp32-summary"

        with patch('tierweave.training.compilation.updates.squared_norm_statistics', calculate):
            result = self.builder(store, config=settings(clipping=1.0), communicator=communicator).build(
                graph, begin_id="begin", last_backward=backward, reader_releases=releases)
        self.assertEqual(set(result.local_statistics_ids), {"right"})
        statistics = graph.tasks[result.local_statistics_ids["right"]]
        self.assertEqual(statistics.action(TaskContext(statistics.id, {}, None)), "fp32-summary")
        self.assertEqual(seen, [store.entries["right"].gradient])
        self.assertEqual(statistics.dependencies, (result.reduction_ids["right"],))
        self.assertEqual(statistics.lane, Lane.AUX_COMPUTE)
        self.assertTrue(set(result.reduction_ids.values()) <= set(graph.tasks[result.statistics_id].dependencies))

    def test_norm_overflow_and_nonfinite_values_reject_in_acceptance(self):
        graph, store, backward, releases = graph_fixture()
        result = self.builder(store, config=settings(clipping=1.0)).build(
            graph, begin_id="begin", last_backward=backward, reader_releases=releases)
        accept = graph.tasks[result.acceptance_id]
        for values in ([float("inf"), 0.0], [float("nan"), 0.0], [1.0, 2.0]):
            summary = SimpleNamespace(tolist=lambda values=values: values)
            with self.subTest(values=values), self.assertRaises(FloatingPointError):
                accept.action(TaskContext(accept.id, {"step0/statistics_host": summary}, None))
        for key in store.entries:
            self.assertIn(accept.id, graph.tasks[f"step0/optimizer/{key}/compute"].dependencies)

    def test_no_finite_or_clip_policy_omits_statistics(self):
        graph, store, backward, releases = graph_fixture()
        result = self.builder(store, config=settings(finite=False)).build(
            graph, begin_id="begin", last_backward=backward, reader_releases=releases)
        self.assertIsNone(result.statistics_id)
        self.assertIsNone(result.acceptance_id)
        self.assertFalse(result.local_statistics_ids)
        self.assertNotIn("step0/global_statistics", graph.tasks)

    def test_window_slots_wait_for_publication_commit(self):
        graph, store, backward, releases = graph_fixture()
        self.builder(store, config=settings(window=1)).build(
            graph, begin_id="begin", last_backward=backward, reader_releases=releases)
        self.assertEqual(graph.tasks["step0/optimizer/left/stage"].dependencies,
                         ("step0/publish/right/commit", "step0/optimizer_phase_ready"))

    def test_singleton_publication_omits_collective_and_roundtrip_for_both_policies(self):
        singleton = SimpleNamespace(groups=SimpleNamespace(
            resolve=lambda name: (SimpleNamespace(ranks=(0,)), None)))
        for communicator in (None, singleton):
            for residency in Residency:
                with self.subTest(distributed=communicator is not None, residency=residency):
                    graph, store, backward, releases = graph_fixture()
                    for entry in store.entries.values():
                        entry.spec.residency = residency
                    result = self.builder(store, config=settings(window=1), communicator=communicator).build(
                        graph, begin_id="begin", last_backward=backward, reader_releases=releases,
                        commit_dependencies=("pipeline_ready",))
                    self.assertFalse(any(call.operation == "broadcast" for call in result.manifest))
                    for key in store.entries:
                        prefix = f"step0/publish/{key}"
                        commit = graph.tasks[f"{prefix}/commit"]
                        self.assertEqual(result.publication_ids[key], commit.id)
                        self.assertNotIn(f"{prefix}/broadcast", graph.tasks)
                        self.assertNotIn(f"{prefix}/copy", graph.tasks)
                        if residency == Residency.STREAMED:
                            self.assertEqual({name for name in graph.tasks if name.startswith(prefix + "/")},
                                             {commit.id})
                            self.assertIn(f"step0/optimizer/{key}/apply", commit.dependencies)
                            self.assertIn("pipeline_ready", commit.dependencies)
                            self.assertTrue(set(releases[key]) <= set(commit.dependencies))
                        else:
                            self.assertEqual(commit.dependencies, (f"{prefix}/load", f"{prefix}/input_release"))
                            self.assertEqual(graph.tasks[f"{prefix}/load"].lane, Lane.H2D)
                            self.assertIn("pipeline_ready", graph.tasks[f"{prefix}/stage"].dependencies)
                    self.assertEqual(graph.tasks["step0/optimizer/left/stage"].dependencies,
                                     ("step0/publish/right/commit", "step0/optimizer_phase_ready"))
                    graph.validate()

    def test_multi_replica_owner_broadcasts_without_copying_back_its_own_backing(self):
        graph, store, backward, releases = graph_fixture()
        communicator = SimpleNamespace(groups=SimpleNamespace(
            resolve=lambda name: (SimpleNamespace(ranks=(0, 1)), None)))
        result = self.builder(store, communicator=communicator).build(
            graph, begin_id="begin", last_backward=backward, reader_releases=releases)
        self.assertEqual(sum(call.operation == "broadcast" for call in result.manifest), len(store.entries))
        for key in store.entries:
            prefix = f"step0/publish/{key}"
            self.assertEqual(result.publication_ids[key], f"{prefix}/broadcast")
            self.assertNotIn(f"{prefix}/copy", graph.tasks)
            self.assertEqual(graph.tasks[f"{prefix}/commit"].dependencies,
                             (f"{prefix}/broadcast", f"{prefix}/input_release"))

    def test_bucket_reduction_and_update_cover_every_parameter_member(self):
        graph, store, backward, releases = graph_fixture()
        bucket = BucketLayout("packed", ("right", "left"), "dense_dp/0", 0, 0,
            "bfloat16", "resident", 24,
            (ParameterRegion("right", 0, 12, (3, 4)), ParameterRegion("left", 12, 12, (3, 4))))
        store.buckets = {bucket.id: bucket}
        store.layout_plan = SimpleNamespace(bucket_ids=(bucket.id,), buckets=(bucket,))
        communicator = SimpleNamespace(groups=SimpleNamespace(
            resolve=lambda name: (SimpleNamespace(ranks=(0, 1)), None)))
        result = self.builder(store, communicator=communicator).build(
            graph, begin_id="begin", last_backward=backward, reader_releases=releases)
        self.assertEqual(set(result.reduction_ids), {"packed"})
        reduction = graph.tasks[result.reduction_ids["packed"]]
        self.assertEqual(set(reduction.dependencies), set(backward.values()))
        apply = graph.tasks["step0/optimizer/packed/apply"]
        self.assertTrue({release for values in releases.values() for release in values}
                        <= set(apply.dependencies))
        self.assertIn("step0/optimizer/packed/device_release", apply.dependencies)
        calls = [call for call in result.manifest if call.operation in {"reduce", "broadcast"}]
        self.assertEqual([call.operation for call in calls], ["reduce", "broadcast"])
        self.assertTrue(all(call.shape == (24,) for call in calls))
        self.assertEqual(sum(name.endswith("/compute") for name in graph.tasks), 1)
        with self.assertRaisesRegex(ValueError, "complete local storage buckets"):
            UpdateGraphBuilder(store, ("right",), ("right", "left"), settings(), communicator,
                               {"right": "dense_dp/0", "left": "dense_dp/0"}, 0)

    def test_settings_and_custom_orders_are_snapshotted(self):
        graph, store, backward, releases = graph_fixture()
        config = settings()
        orders = {"reduce/right": 0, "reduce/left": 1, "statistics": 2,
                  "publish/right": 3, "publish/left": 4}
        builder = self.builder(store, config=config, orders=orders)
        config.check_finite = False
        orders["reduce/right"] = 999
        result = builder.build(graph, begin_id="begin", last_backward=backward, reader_releases=releases)
        self.assertIsNotNone(result.acceptance_id)
        self.assertEqual(graph.tasks["step0/reduce/right"].communication_order, 0)

    def test_failed_composition_does_not_partially_mutate_graph(self):
        graph, store, backward, releases = graph_fixture()
        graph.add(Task("existing_comm", Lane.COMM, lambda ctx: None, communication_order=0))
        original = dict(graph.tasks)
        with self.assertRaisesRegex(ValueError, "unique"):
            self.builder(store).build(graph, begin_id="begin", last_backward=backward, reader_releases=releases)
        self.assertEqual(graph.tasks, original)

    def test_missing_last_use_metadata_and_order_fail_early(self):
        graph, store, backward, releases = graph_fixture()
        with self.assertRaisesRegex(ValueError, "Missing communication orders"):
            self.builder(store, orders={})
        builder = self.builder(store)
        with self.assertRaisesRegex(ValueError, "Missing last-use metadata"):
            builder.build(graph, begin_id="begin", last_backward={}, reader_releases=releases)
        with self.assertRaisesRegex(ValueError, "Unknown update dependency"):
            builder.build(graph, begin_id="missing", last_backward=backward, reader_releases=releases)


if __name__ == "__main__":
    unittest.main()
