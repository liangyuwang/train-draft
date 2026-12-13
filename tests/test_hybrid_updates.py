"""Hybrid optimizer-owner update contracts without distributed processes."""
from dataclasses import replace
import importlib.util
from types import SimpleNamespace
import unittest

from tierweave.core import GroupSpec, Lane, Task, TaskContext, TaskGraph
from tierweave.core.communication import validate_manifests
from tierweave.core.storage import ParameterRegion
from tierweave.runtime import Residency
from tierweave.training import OptimizerConfig, UpdateGraphBuilder
from tierweave.training.state.layout import BucketLayout
from tierweave.training.state.ownership import OptimizerOwnership


class RecordingCommunicator:
    def __init__(self, rank, specs):
        self.rank = rank
        self.specs = {group.name: group for group in specs}
        self.groups = SimpleNamespace(resolve=self.resolve)
        self.calls = []

    def resolve(self, name):
        group = self.specs[name]
        if self.rank not in group.ranks:
            raise ValueError("Only group members may resolve a live communicator")
        return group, None

    def reduce_to_owner(self, ctx, tensor, *, group, owner):
        self.calls.append(("reduce", group, owner, tensor))
        return tensor

    def all_reduce(self, ctx, tensor, *, group="world", operation="sum"):
        self.calls.append(("all_reduce", group, operation, tensor))
        return tensor

    def cpu_all_reduce(self, ctx, tensor, *, group="world", operation="sum"):
        self.calls.append(("cpu_all_reduce", group, operation, tensor))
        return tensor

    def broadcast(self, ctx, tensor, *, group, owner):
        self.calls.append(("broadcast", group, owner, tensor))
        return tensor

    def host_reduce(self, ctx, route, tensor):
        self.calls.append(("host_reduce", route, tensor))
        return tensor

    def host_broadcast(self, ctx, route, tensor, *, prepare):
        self.calls.append(("host_broadcast", route, tensor))
        return tensor


def fixture(rank, *, gradient="device", reduction=None, master="cpu", state="cpu", clipping=1.0,
            finite=True, custom_orders=None, canonical=0, optimizer="muon"):
    subgroups = (GroupSpec("optimizer/a", "optimizer_shard", (0, 1)),
                 GroupSpec("optimizer/b", "optimizer_shard", (2, 3)))
    ownership = tuple(OptimizerOwnership(group, group.ranks[0]) for group in subgroups)
    bucket = BucketLayout("packed", ("weight",), "world", 0, canonical,
        "bfloat16", "resident", 2, (ParameterRegion("weight", 0, 2, (1, 2)),),
        gradient_residency=gradient, gradient_reduction_device=reduction, master_weight_residency=master,
        optimizer_state_residency=state, optimizer_owners=ownership)
    group_specs = (GroupSpec("world", "world", (0, 1, 2, 3)), *subgroups, bucket.owner_group)
    communicator = RecordingCommunicator(rank, group_specs)
    store = SimpleNamespace(
        rank=rank, device=SimpleNamespace(type="cpu"),
        entries={"weight": SimpleNamespace(
            spec=SimpleNamespace(owner_rank=bucket.owner_for(rank), dtype="bfloat16",
                                 residency=Residency.RESIDENT, optimizer=OptimizerConfig(kind=optimizer)),
            backing=SimpleNamespace(shape=(1, 2)), gradient=object())},
        buckets={bucket.id: bucket},
        layout_plan=SimpleNamespace(bucket_ids=(bucket.id,), buckets=(bucket,)),
    )
    store.bucket_gradient = lambda _: store.entries["weight"].gradient
    store.bucket_backing = lambda _: store.entries["weight"].backing
    graph = TaskGraph()
    graph.add(Task("begin", Lane.CPU, lambda _: None))
    graph.add(Task("backward", Lane.CPU, lambda _: None, ("begin",)))
    graph.add(Task("release", Lane.CPU, lambda _: None, ("backward",)))
    config = SimpleNamespace(optimizer_window=1, check_finite=finite, max_grad_norm=clipping)
    builder = UpdateGraphBuilder(store, ("weight",), ("weight",), config, communicator,
                                 {"weight": "world"}, 0, communication_orders=custom_orders)
    plan = builder.build(graph, begin_id="begin", last_backward={"weight": "backward"},
                         reader_releases={"weight": ("release",)})
    return graph, store, communicator, bucket, plan


class HybridUpdateGraphTests(unittest.TestCase):
    def test_only_owners_download_adamw_gradients_after_cohort_sync(self):
        from tests.test_component_updates import ancestors

        manifests = {}
        for rank in range(4):
            graph, _, comm, bucket, plan = fixture(rank, optimizer="adamw")
            manifests[rank] = plan.manifest
            copy = "step0/optimizer/packed/gradient_to_cpu"
            if rank in bucket.owner_ranks:
                ready = plan.reduction_ids[bucket.id]
                self.assertEqual(ready, "step0/owner_sync/packed")
                deps = ancestors(graph, copy)
                self.assertIn(ready, deps)
                self.assertTrue({"release", plan.acceptance_id}.isdisjoint(deps))
            else:
                self.assertNotIn(copy, graph.tasks)
            graph.validate()
        validate_manifests(tuple(comm.specs.values()), manifests)

    def test_host_reduction_of_device_accumulators_uses_private_subgroup_and_owner_buffers(self):
        manifests = {}
        for rank in range(4):
            graph, store, comm, bucket, plan = fixture(rank, reduction="cpu")
            manifests[rank] = plan.manifest
            source = "step0/reduce/packed/host_copy"
            retire = "step0/reduce/packed/host_retire"
            reduce = graph.tasks[plan.subgroup_reduction_ids[bucket.id]]
            self.assertEqual((graph.tasks[source].lane, graph.tasks[source].dependencies), (Lane.D2H, ("backward",)))
            self.assertEqual((reduce.lane, reduce.dependencies), (Lane.CPU_COMM, (source,)))
            self.assertIn(reduce.id, graph.tasks[retire].dependencies)
            wire, owner = object(), object()
            reduce.action(TaskContext(reduce.id, {source: SimpleNamespace(tensor=wire)}, None))
            self.assertEqual(comm.calls[-1], ("reduce", bucket.optimizer_group_for(rank).name, bucket.owner_for(rank), wire))
            ready = plan.reduction_ids[bucket.id]
            if bucket.owner_for(rank) == rank:
                store.owner_reduced_bucket = lambda _: owner
                sync = graph.tasks[ready]
                self.assertEqual((sync.lane, sync.dependencies), (Lane.CPU_COMM, (retire,)))
                sync.action(TaskContext(sync.id, {}, None))
                self.assertEqual(comm.calls[-1], ("cpu_all_reduce", bucket.owner_group.name, "sum", owner))
                self.assertEqual(graph.tasks[plan.local_statistics_ids["weight"]].dependencies, (ready,))
            else:
                self.assertEqual(ready, retire)
            publish = graph.tasks[plan.publication_ids[bucket.id]]
            self.assertEqual((publish.lane, publish.communication_queue), (Lane.COMM, bucket.optimizer_group_for(rank).name))
        validate_manifests(tuple(comm.specs.values()), manifests)

    def test_host_staging_window_follows_declared_reduction_order_without_waiting_on_owner_sync(self):
        _, store, comm, first, _ = fixture(0, reduction="cpu")
        second = replace(first, id="second", keys=("other",), regions=(ParameterRegion("other", 0, 2, (1, 2)),))
        store.entries["other"] = store.entries["weight"]
        store.buckets[second.id] = second
        store.layout_plan = SimpleNamespace(buckets=(first, second), bucket_ids=(first.id, second.id))
        graph = TaskGraph()
        graph.add(Task("ready", Lane.CPU, lambda _: None))
        keys = ("weight", "other")
        orders = {"reduce/second": 0, "reduce/packed": 1, "owner_sync/second": 2, "owner_sync/packed": 3,
                  "publish/packed": 4, "publish/second": 5}
        config = SimpleNamespace(optimizer_window=2, grad_transfer_window=1, check_finite=False, max_grad_norm=None)
        builder = UpdateGraphBuilder(store, keys, keys, config, comm, dict.fromkeys(keys, "world"), 0,
                                     communication_orders=orders)
        builder.build(graph, begin_id="ready", last_backward=dict.fromkeys(keys, "ready"),
                      reader_releases=dict.fromkeys(keys, ()))
        self.assertIn("step0/reduce/second/host_retire", graph.tasks["step0/reduce/packed/host_copy"].dependencies)
        self.assertNotIn("step0/owner_sync/second", graph.tasks["step0/reduce/packed/host_copy"].dependencies)
        graph.validate()

    def test_manifests_reduce_and_publish_within_subgroups_and_sync_only_owners(self):
        manifests = {}
        for rank in range(4):
            graph, _, communicator, bucket, plan = fixture(rank)
            manifests[rank] = plan.manifest
            shard = bucket.optimizer_group_for(rank).name
            owner = bucket.owner_for(rank)
            calls = {call.order: call for call in plan.manifest}
            self.assertEqual((calls[0].operation, calls[0].group, calls[0].root), ("reduce", shard, owner))
            self.assertEqual((calls[2].operation, calls[2].group), ("all_reduce_sum", "world"))
            self.assertEqual((calls[3].operation, calls[3].group, calls[3].root), ("broadcast", shard, owner))
            if rank == owner:
                self.assertEqual((calls[1].operation, calls[1].group, calls[1].shape, calls[1].dtype),
                                 ("all_reduce_sum", bucket.owner_group.name, (2,), "float32"))
                self.assertEqual(plan.reduction_ids["packed"], "step0/owner_sync/packed")
                self.assertEqual(graph.tasks[plan.reduction_ids["packed"]].dependencies, ("step0/reduce/packed",))
                self.assertEqual(graph.tasks[plan.reduction_ids["packed"]].communication_queue,
                                 bucket.owner_group.name)
                self.assertIn("step0/optimizer/packed/compute", graph.tasks)
            else:
                self.assertNotIn(1, calls)
                self.assertNotIn("step0/owner_sync/packed", graph.tasks)
                self.assertFalse(any("/optimizer/" in name for name in graph.tasks))
                self.assertEqual(plan.reduction_ids["packed"], "step0/reduce/packed")
            graph.validate()
        validate_manifests(tuple(communicator.specs.values()), manifests)

    def test_device_actions_use_shard_root_and_owner_cohort(self):
        graph, store, communicator, bucket, plan = fixture(2)
        gradient = store.bucket_gradient(bucket.id)
        reduce = graph.tasks["step0/reduce/packed"]
        sync = graph.tasks[plan.reduction_ids[bucket.id]]
        reduce.action(TaskContext(reduce.id, {}, None))
        sync.action(TaskContext(sync.id, {}, None))
        publish = graph.tasks[plan.publication_ids[bucket.id]]
        payload = object()
        publish.action(TaskContext(publish.id, {"step0/publish/packed/load": payload}, None))
        self.assertEqual(communicator.calls, [
            ("reduce", "optimizer/b", 2, gradient),
            ("all_reduce", bucket.owner_group.name, "sum", gradient),
            ("broadcast", "optimizer/b", 2, payload),
        ])

    def test_cpu_hierarchy_actions_select_subgroup_route_and_owner_gloo_sync(self):
        graph, store, communicator, bucket, plan = fixture(2, gradient="cpu")
        for task_id in ("step0/reduce/packed", plan.reduction_ids[bucket.id], plan.publication_ids[bucket.id]):
            task = graph.tasks[task_id]
            self.assertEqual(task.lane, Lane.CPU_COMM)
            self.assertIsNone(task.communication_queue)
            task.action(TaskContext(task.id, {}, None))
        self.assertEqual(communicator.calls, [
            ("host_reduce", "packed/optimizer/optimizer/b", store.bucket_gradient(bucket.id)),
            ("cpu_all_reduce", bucket.owner_group.name, "sum", store.bucket_gradient(bucket.id)),
            ("host_broadcast", "packed/optimizer/optimizer/b", store.bucket_backing(bucket.id)),
        ])
        self.assertTrue(all(call.domain == "cpu" for call in plan.manifest))

    def test_every_owner_update_policy_waits_for_full_gradient_and_acceptance(self):
        variants = (("device", "cpu", "cpu", "optimizer/packed/compute"),
                    ("cpu", "cpu", "cpu", "optimizer_work/muon/0/cpu_prepare"),
                    ("device", "device", "device", "optimizer/packed/component_stage"),
                    ("cpu", "cpu", "device", "optimizer/packed/component_stage"))
        for gradient, master, state, step in variants:
            for rank in (0, 2):
                with self.subTest(rank=rank, gradient=gradient, master=master, state=state):
                    graph, _, _, _, plan = fixture(rank, gradient=gradient, master=master, state=state)
                    dependencies = graph.tasks[f"step0/{step}"].dependencies
                    self.assertIn(plan.reduction_ids["packed"], dependencies)
                    self.assertIn(plan.acceptance_id, dependencies)
                    statistic = graph.tasks[plan.local_statistics_ids["weight"]]
                    self.assertEqual(statistic.dependencies, (plan.reduction_ids["packed"],))
                    self.assertIn(plan.reduction_ids["packed"], graph.tasks[plan.statistics_id].dependencies)

    def test_owner_sync_remains_required_without_finite_or_clip_statistics(self):
        graph, _, _, _, plan = fixture(2, clipping=None, finite=False)
        self.assertIsNone(plan.statistics_id)
        self.assertIn(plan.reduction_ids["packed"], graph.tasks["step0/optimizer/packed/compute"].dependencies)

    def test_custom_orders_require_owner_sync_only_on_owner_ranks(self):
        orders = {"reduce/packed": 2, "statistics": 6, "publish/packed": 8}
        with self.assertRaisesRegex(ValueError, "owner_sync/packed"):
            fixture(2, custom_orders=orders)
        fixture(3, custom_orders=orders)
        graph, _, _, _, _ = fixture(2, custom_orders={**orders, "owner_sync/packed": 4})
        self.assertEqual(graph.tasks["step0/owner_sync/packed"].communication_order, 4)

    def test_local_owner_spec_is_required_even_when_bucket_canonical_owner_differs(self):
        _, store, communicator, _, _ = fixture(2)
        store.entries["weight"].spec.owner_rank = 0
        config = SimpleNamespace(optimizer_window=1, check_finite=False, max_grad_norm=None)
        with self.assertRaisesRegex(ValueError, "local optimizer owner"):
            UpdateGraphBuilder(store, ("weight",), ("weight",), config, communicator,
                               {"weight": "world"}, 0)

    def test_single_explicit_optimizer_group_omits_owner_sync(self):
        graph, store, communicator, bucket, _ = fixture(0)
        bucket = replace(bucket, optimizer_owners=(OptimizerOwnership(communicator.specs["world"], 0),))
        store.buckets = {bucket.id: bucket}
        store.layout_plan = SimpleNamespace(bucket_ids=(bucket.id,), buckets=(bucket,))
        graph = TaskGraph()
        graph.add(Task("begin", Lane.CPU, lambda _: None))
        config = SimpleNamespace(optimizer_window=1, check_finite=False, max_grad_norm=None)
        plan = UpdateGraphBuilder(store, ("weight",), ("weight",), config, communicator,
            {"weight": "world"}, 0).build(graph, begin_id="begin", last_backward={"weight": "begin"},
                                           reader_releases={"weight": ()})
        self.assertNotIn("step0/owner_sync/packed", graph.tasks)
        self.assertEqual([call.order for call in plan.manifest], [0, 2])

    def test_singleton_shards_sync_owners_without_cross_shard_publication(self):
        _, store, _, bucket, _ = fixture(2)
        shards = tuple(GroupSpec(f"optimizer/single/{rank}", "optimizer_shard", (rank,))
                       for rank in range(4))
        bucket = replace(bucket, optimizer_owners=tuple(OptimizerOwnership(group, group.ranks[0])
                                                       for group in shards))
        store.buckets = {bucket.id: bucket}
        store.layout_plan = SimpleNamespace(bucket_ids=(bucket.id,), buckets=(bucket,))
        communicator = RecordingCommunicator(2, (GroupSpec("world", "world", (0, 1, 2, 3)),
                                                 *shards, bucket.owner_group))
        graph = TaskGraph()
        graph.add(Task("begin", Lane.CPU, lambda _: None))
        config = SimpleNamespace(optimizer_window=1, check_finite=False, max_grad_norm=None)
        plan = UpdateGraphBuilder(store, ("weight",), ("weight",), config, communicator,
            {"weight": "world"}, 0).build(graph, begin_id="begin", last_backward={"weight": "begin"},
                                           reader_releases={"weight": ()})
        self.assertEqual([call.operation for call in plan.manifest], ["reduce", "all_reduce_sum"])
        self.assertEqual(plan.reduction_ids["packed"], "step0/owner_sync/packed")
        self.assertEqual(plan.subgroup_reduction_ids["packed"], "step0/reduce/packed")
        self.assertNotIn("step0/publish/packed/broadcast", graph.tasks)
        self.assertEqual(plan.publication_ids["packed"], "step0/publish/packed/commit")


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class HybridStatisticsTests(unittest.TestCase):
    def statistics(self, rank, gradient, *, clipping=1.0, canonical=0):
        graph, store, _, _, plan = fixture(rank, gradient="cpu", clipping=clipping, canonical=canonical)
        store.entries["weight"].gradient = gradient
        task = graph.tasks[plan.local_statistics_ids["weight"]]
        return task.action(TaskContext(task.id, {}, None)), graph, plan

    def test_canonical_owner_counts_norm_once_and_other_owners_check_finite(self):
        import torch

        gradient = torch.tensor([3.0, 4.0])
        for canonical in (0, 2):
            first, _, _ = self.statistics(0, gradient, canonical=canonical)
            second, _, _ = self.statistics(2, gradient, canonical=canonical)
            torch.testing.assert_close(first + second, torch.tensor([25.0, 0.0]))
            duplicate = second if canonical == 0 else first
            self.assertEqual(duplicate[0].item(), 0)

    def test_noncanonical_nonfinite_gradient_rejects_global_acceptance(self):
        import torch

        canonical, _, _ = self.statistics(0, torch.tensor([3.0, 4.0]))
        replica, graph, plan = self.statistics(2, torch.tensor([float("nan"), 4.0]))
        torch.testing.assert_close(replica, torch.tensor([0.0, 1.0]))
        accept = graph.tasks[plan.acceptance_id]
        with self.assertRaises(FloatingPointError):
            accept.action(TaskContext(accept.id, {plan.statistics_id: canonical + replica}, None))

    def test_finite_only_noncanonical_owner_reports_bad_flag(self):
        import torch

        result, _, _ = self.statistics(2, torch.tensor([float("inf"), 4.0]), clipping=None)
        torch.testing.assert_close(result, torch.tensor([1.0]))


if __name__ == "__main__":
    unittest.main()
