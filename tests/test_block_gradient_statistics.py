"""Final-use norm partials expose overlap without duplicating shared gradients."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.training.state.layout import BucketLayout
from tierweave.training.adapters.contracts import Invocation
from tierweave.core import Lane, ParameterRegion, SchedulingPolicy, TaskContext
from tierweave.training import (
    EngineConfig, Microbatch, TrainingEngine, UpdateGraphBuilder,
    compile_training_preview,
)

from test_cpu_grad_lowering import ancestors, lower
from test_engine_graph import TensorDescriptor, compile_only_torch, descriptor_store
from test_updates import graph_fixture, settings
from test_block_precision_preview import cpu_gradient_description


def build_update(graph, store, ready, readers, *, clipping=1.0, communicator=None):
    keys = tuple(store.entries)
    return UpdateGraphBuilder(store, keys, keys, settings(clipping=clipping), communicator,
        {key: "dense_dp/0" for key in keys}, 0).build(
            graph, begin_id="begin", last_backward=ready, reader_releases=readers)


class BlockGradientStatisticsTests(unittest.TestCase):
    def test_early_device_partial_has_no_later_backward_or_reduction_dependency(self):
        for scheduling in (None, SchedulingPolicy(max_in_flight=64)):
            with self.subTest(scheduling=scheduling):
                graph, store, ready, readers = graph_fixture(keys=("early", "late"))
                graph.scheduling = scheduling
                late = graph.tasks[ready["late"]]
                graph.tasks[late.id] = replace(late, dependencies=(ready["early"],))
                result = build_update(graph, store, ready, readers)
                early = result.local_statistics_ids["early"]
                other = result.local_statistics_ids["late"]
                self.assertNotEqual(early, other)
                self.assertEqual(graph.tasks[early].dependencies, (result.reduction_ids["early"],))
                self.assertEqual(graph.tasks[early].lane, Lane.AUX_COMPUTE)
                self.assertEqual(graph.tasks[ready["late"]].lane, Lane.COMPUTE)
                self.assertNotIn(ready["late"], ancestors(graph, early))
                self.assertNotIn(result.reduction_ids["late"], ancestors(graph, early))
                self.assertTrue({early, other} <= ancestors(graph, result.acceptance_id))
                graph.validate()

    def test_same_final_block_and_bucket_share_a_partial_but_distinct_blocks_do_not(self):
        graph, store, ready, readers = graph_fixture(keys=("a", "b", "c"))
        packed = BucketLayout("packed", ("a", "b", "c"), "dense_dp/0", 0, 0,
            "bfloat16", "resident", 36, tuple(
                ParameterRegion(key, index * 12, 12, (3, 4))
                for index, key in enumerate(("a", "b", "c"))))
        store.buckets = {packed.id: packed}
        store.layout_plan = SimpleNamespace(bucket_ids=(packed.id,), buckets=(packed,))
        ready["b"] = ready["a"]
        result = build_update(graph, store, ready, readers)
        self.assertEqual(result.local_statistics_ids["a"], result.local_statistics_ids["b"])
        self.assertNotEqual(result.local_statistics_ids["a"], result.local_statistics_ids["c"])
        self.assertEqual(len(set(result.local_statistics_ids.values())), 2)
        for partial in set(result.local_statistics_ids.values()):
            self.assertEqual(graph.tasks[partial].dependencies, (result.reduction_ids["packed"],))
            # Packing is a real readiness boundary: no scan can read part of a
            # bucket while that bucket still awaits a different block's write.
            self.assertIn(ready["c"], ancestors(graph, partial))

    def test_same_block_split_over_buckets_waits_only_for_its_own_reduction(self):
        graph, store, ready, readers = graph_fixture(keys=("a", "b"))
        ready["b"] = ready["a"]
        result = build_update(graph, store, ready, readers)
        self.assertNotEqual(result.local_statistics_ids["a"], result.local_statistics_ids["b"])
        first = result.local_statistics_ids["a"]
        self.assertEqual(graph.tasks[first].dependencies, (result.reduction_ids["a"],))
        self.assertNotIn(result.reduction_ids["b"], ancestors(graph, first))

    def test_statistics_scan_each_owned_parameter_exactly_once(self):
        graph, store, ready, readers = graph_fixture(keys=("a", "b", "replica"))
        store.entries["replica"].spec.owner_rank = 1
        communicator = SimpleNamespace(groups=SimpleNamespace(
            resolve=lambda _: (SimpleNamespace(ranks=(0, 1)), None)))
        seen = []

        def calculate(gradients, *, device):
            seen.extend(gradients)
            return "summary"

        with patch('tierweave.training.compilation.updates.squared_norm_statistics', calculate):
            result = build_update(graph, store, ready, readers, communicator=communicator)
        self.assertEqual(set(result.local_statistics_ids), {"a", "b"})
        for partial in set(result.local_statistics_ids.values()):
            graph.tasks[partial].action(TaskContext(partial, {}, None))
        self.assertCountEqual([id(value) for value in seen],
                              [id(store.entries[key].gradient) for key in ("a", "b")])
        calls = [call for call in result.manifest if call.group == "world"]
        self.assertEqual([(call.operation, call.shape) for call in calls], [("all_reduce_sum", (2,))])

    def test_cpu_shared_partial_waits_for_every_dma_and_accumulation(self):
        lowerer, graph = lower(window=3, microbatches=3)
        for entry in lowerer.store.entries.values():
            entry.backing = SimpleNamespace(shape=(2, 2))
        result = UpdateGraphBuilder(lowerer.store, ("resident", "shared"), ("resident", "shared"),
            settings(clipping=1.0), None, {}, 0).build(graph, begin_id=lowerer.begin_id,
                last_backward=lowerer.last_backward, reader_releases=lowerer.reader_releases)
        partial = result.local_statistics_ids["shared"]
        self.assertEqual(graph.tasks[partial].lane, Lane.CPU)
        deps = ancestors(graph, partial)
        for microbatch in range(3):
            for index in (0, 2):
                for suffix in ("", "/gradient_copy", "/gradient_accumulate"):
                    self.assertIn(f"step0/mb{microbatch}/b{index}{suffix}", deps)
        self.assertEqual(len(result.local_statistics_ids), 2)
        self.assertEqual(graph.tasks["step0/device_statistics_host"].dependencies, ("step0/gradient_statistics",))
        self.assertTrue(set(result.local_statistics_ids.values()) <= ancestors(graph, "step0/global_statistics"))

    def test_actual_engine_schedules_final_device_block_partial_before_unrelated_backward(self):
        for scheduling in (None, SchedulingPolicy(max_in_flight=64)):
            with self.subTest(scheduling=scheduling):
                store = descriptor_store(("late", "early"))
                calls = tuple(Invocation(key, SimpleNamespace(parameter_keys=(key,))) for key in ("late", "early"))
                engine = TrainingEngine(store, calls, None, config=EngineConfig(max_grad_norm=1.0),
                                        scheduling=scheduling)
                with compile_only_torch():
                    graph = engine.compile_step([Microbatch(TensorDescriptor()) for _ in range(3)],
                        lambda *_: None, capture_external_stream=False).graph
                partials = [task for name, task in graph.tasks.items()
                            if name.startswith("step0/gradient_statistics/part")]
                early = next(task for task in partials if task.dependencies == ("step0/reduce/early",))
                deps = ancestors(graph, early.id)
                self.assertIn("step0/mb2/b1", deps)
                self.assertNotIn("step0/mb2/backward", deps)
                self.assertEqual(early.lane, Lane.AUX_COMPUTE)
                self.assertEqual(graph.tasks["step0/mb2/backward"].lane, Lane.COMPUTE)

    def test_finite_only_uses_partials_and_single_max_collective(self):
        graph, store, ready, readers = graph_fixture(keys=("first", "second"))
        communicator = SimpleNamespace(groups=SimpleNamespace(
            resolve=lambda _: (SimpleNamespace(ranks=(0, 1)), None)))
        with patch('tierweave.training.compilation.updates.squared_norm_statistics',
                   side_effect=AssertionError("Finite-only plans must not request norms")):
            result = build_update(graph, store, ready, readers, clipping=None, communicator=communicator)
        self.assertEqual(set(result.local_statistics_ids), {"first", "second"})
        calls = [call for call in result.manifest if call.group == "world"]
        self.assertEqual([(call.operation, call.shape) for call in calls], [("all_reduce_max", (1,))])

    def test_preview_describes_actual_partial_counts_and_stream(self):
        description = cpu_gradient_description()
        payload = compile_training_preview(description, config=EngineConfig(max_grad_norm=1.0)).to_dict()
        report = payload["metadata"]["gradient_statistics"]
        self.assertEqual(report["local_granularity"], "bucket_and_final_contribution")
        self.assertEqual(report["device_statistics_lane"], "aux_compute")
        self.assertEqual(len(report["partials_by_rank"]), 1)
        local = report["partials_by_rank"][0]
        # Both invocations share one canonical parameter, so only its final use
        # contributes, even though the model has two block execution sites.
        self.assertEqual((local["rank"], local["cpu"], local["device"]), (0, 1, 0))
        self.assertEqual(len(local["task_ids"]), 1)
        tasks = {task["id"]: task for task in payload["ranks"][0]["tasks"]}
        self.assertTrue(set(local["task_ids"]) <= tasks.keys())


if __name__ == "__main__":
    unittest.main()
