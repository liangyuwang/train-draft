"""Optimizer copies keep one replica identity across PP/VPP and inert previews."""
from dataclasses import replace
from types import SimpleNamespace
import json
import unittest

from tierweave.core import (
    CommunicationCall, GroupSpec, Lane, MemoryDomain, ParallelMesh, PipelineLayout,
    ResourceTopology, SchedulingPolicy, Task, TaskGraph, TensorSpec, TopologyLink,
    validate_manifests,
)
from tierweave.training import (
    EngineConfig, Invocation, OptimizerConfig, PipelineConfig, PipelineGraphBuilder,
    StageCallbacks, TrainingEngine, plan_joint_communication,
)
from tierweave.compiler import describe_rank_graph, validate_joint_graphs
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.planning import plan_bucket_layout
from tierweave.training.inspection.preview import InvocationDescription, ParameterDescription, RankDescription, TrainingDescription, _describe_store, compile_training_preview
from tierweave.training.compilation.resources import bind_topology_resources
from tierweave.training.compilation.validation import validate_bucket_layout, validate_optimizer_ownership, validate_pipeline_registry
from tierweave.runtime import Communicator, ProcessGroups, Residency


def description(*, stages=2, chunks=1, cpu=False, subgroups=2,
                master="cpu", state="cpu", orthogonal_dtype="float32"):
    residency = Residency.RESIDENT if master == "device" else Residency.STREAMED
    topology = None
    if cpu:
        topology = ResourceTopology(dict.fromkeys(range(stages * 4), 0),
            (MemoryDomain("shared", tuple(range(stages * 4))),))
    mesh = ParallelMesh.from_logical_shape(pp_degree=stages, expert_dp_degree=4, topology=topology)
    hosted = {rank: tuple(range(mesh.stage_of(rank), stages * chunks, stages))
              for rank in range(mesh.world_size)}
    specifications = tuple(ParameterLayoutSpec(
        f"weight{stage}", (4, 4), stage, f"dense_dp/{stage % stages}", dtype="float32",
        residency=residency.value, gradient_residency="cpu" if cpu else "device",
        master_weight_residency=master, optimizer_state_residency=state,
    ) for stage in range(stages * chunks))
    partitions = {group.name: tuple(GroupSpec(
        f"shard/{group.name}/{index}", "optimizer_shard", group.ranks[index::subgroups],
    ) for index in range(subgroups)) for group in mesh.groups() if group.kind == "dense_dp"}
    plan = plan_bucket_layout(specifications, mesh.groups(), rank_stages=hosted,
        bucket_target_bytes=64, topology=topology, optimizer_shard_groups=partitions)
    mesh = replace(mesh, extra_groups=plan.optimizer_groups)
    parameters = tuple(ParameterDescription(
        placement, residency, OptimizerConfig(kind="muon", orthogonal_dtype=orthogonal_dtype),
        gradient_residency="cpu" if cpu else "device",
        master_weight_residency=master, optimizer_state_residency=state,
    ) for placement in plan.placements)
    ranks = tuple(RankDescription(rank, tuple(InvocationDescription(
        f"stage{stage}", (f"weight{stage}",), 0.1, 0.2,
    ) for stage in hosted[rank])) for rank in range(mesh.world_size))
    chunk_names = tuple(tuple((f"stage{stage}",) for stage in hosted[rank])
                        for rank in range(mesh.world_size)) if chunks > 1 else ()
    return TrainingDescription(mesh, parameters, ranks,
        tuple(TensorSpec((2, 4), "float32") for _ in range(stages * chunks - 1)),
        microbatches=4, layout_plan=plan, virtual_chunks=chunks, chunks=chunk_names)


def joint_plan(model, *, statistics=True, planned=True):
    mesh = model.mesh
    layout = PipelineLayout(mesh, model.virtual_chunks, model.chunks)
    communicator = SimpleNamespace(groups=SimpleNamespace(mesh=mesh, rank=0))
    callbacks = StageCallbacks(lambda *_: None, lambda *_: None)
    pipeline = PipelineGraphBuilder(mesh, 0, model.boundaries, communicator, layout=layout).build(
        model.microbatches,
        callbacks if model.virtual_chunks == 1 else {stage: callbacks for stage in layout.stages_for_rank(0)},
        input_fn=lambda _: None, loss_grad_fn=lambda *_: None, synchronize_step=False,
    )
    return plan_joint_communication(mesh, pipeline, tuple(parameter.placement for parameter in model.parameters),
        microbatches=model.microbatches, parameter_order=model.parameter_order,
        buckets=model.layout_plan.buckets if planned else None, statistics=statistics)


class OptimizerShardIntegrationTests(unittest.TestCase):
    def test_local_metadata_uses_subgroup_owner_and_keeps_global_bucket(self):
        model = description(stages=1)
        layout = PipelineLayout(model.mesh)
        plan = model.layout_plan
        bucket = plan.buckets[0]
        rank = next(owner for owner in bucket.owner_ranks if owner != bucket.owner_rank)
        store = _describe_store(model, rank, 8192)
        placement = plan.placements[0]
        self.assertEqual(store.entries[placement.key].spec.owner_rank, rank)
        self.assertEqual(store.buckets[bucket.id].owner_rank, bucket.owner_rank)
        self.assertTrue(store.entries[placement.key].optimizer_state)
        arguments = dict(layout=layout, rank=rank, parameters=plan.placements,
            entries=store.entries, parameter_groups={placement.key: placement.group},
            parameter_order=plan.parameter_order)
        validate_pipeline_registry(**arguments)
        groups = {group.name: group for group in model.mesh.groups() if rank in group.ranks}
        bucket_arguments = dict(plan=plan, entries=store.entries, keys=plan.parameter_order,
            parameter_groups={placement.key: placement.group}, local_buckets=plan.buckets,
            pipeline_layout=layout, parameters=plan.placements, actual_groups=groups, rank=rank)
        validate_bucket_layout(**bucket_arguments)
        wrong = replace(store.entries[placement.key], spec=replace(
            store.entries[placement.key].spec, owner_rank=bucket.owner_rank))
        with self.assertRaisesRegex(ValueError, "Local parameter metadata"):
            validate_pipeline_registry(**{**arguments, "entries": {placement.key: wrong}})
        groups.pop(bucket.optimizer_group_for(rank).name)
        with self.assertRaisesRegex(ValueError, "optimizer membership"):
            validate_bucket_layout(**bucket_arguments)

    def test_optimizer_groups_must_be_explicit_and_cover_every_actual_replica(self):
        model = description(stages=1)
        with self.assertRaisesRegex(ValueError, "groups differ"):
            replace(model, mesh=replace(model.mesh, extra_groups=()))
        mesh = replace(model.mesh, extra_groups=())
        store = _describe_store(model, 0, 8192)
        block = SimpleNamespace(parameter_keys=tuple(store.entries), activation_policy="recompute")
        communicator = Communicator(ProcessGroups(mesh, 0, {group.name: None for group in mesh.groups()}, "nccl"))
        with self.assertRaisesRegex(ValueError, "explicitly registered"):
            TrainingEngine(store, (Invocation("stage0", block),), SimpleNamespace(), communicator=communicator)
        parameter = model.parameters[0]
        placement = parameter.placement
        partial = replace(placement, optimizer_owners=tuple(
            binding for binding in placement.optimizer_owners if binding.owner_rank == placement.owner_rank))
        with self.assertRaisesRegex(ValueError, "partition the parameter replica group"):
            validate_optimizer_ownership(partial, {group.name: group for group in model.mesh.groups()})

    def test_explicit_optimizer_ownership_requires_planned_storage(self):
        model = description(stages=1)
        with self.assertRaisesRegex(ValueError, "requires layout_plan"):
            replace(model, layout_plan=None)
        with self.assertRaisesRegex(ValueError, "planned buckets"):
            joint_plan(model, planned=False)
        store = replace(_describe_store(model, 0, 8192), layout_plan=None)
        block = SimpleNamespace(parameter_keys=tuple(store.entries), activation_policy="recompute")
        calls = (Invocation("stage0", block),)
        with self.assertRaisesRegex(ValueError, "BucketLayoutPlan-backed store"):
            TrainingEngine(store, calls, SimpleNamespace())
        pipeline = PipelineConfig(model.boundaries, model.layout_plan.placements)
        with self.assertRaisesRegex(ValueError, "BucketLayoutPlan-backed store"):
            TrainingEngine(replace(store, buckets={}), calls, SimpleNamespace(), pipeline=pipeline)

    def test_joint_schedule_reduces_shards_then_synchronizes_owners_before_publication(self):
        for chunks in (1, 2):
            for cpu in (False, True):
                for statistics in (False, True):
                    with self.subTest(chunks=chunks, cpu=cpu, statistics=statistics):
                        model = description(chunks=chunks, cpu=cpu)
                        plan = joint_plan(model, statistics=statistics)
                        validate_manifests(model.mesh.groups(), plan.manifests)
                        # PP transfers may interleave. Check launch order only,
                        # allowing owner synchronization to overlap the next reduction.
                        reductions = sorted(model.layout_plan.buckets,
                                            key=lambda bucket: plan.update_orders[f"reduce/{bucket.id}"])
                        for first, second in zip(reductions, reductions[1:]):
                            self.assertLess(plan.update_orders[f"owner_sync/{first.id}"],
                                            plan.update_orders[f"reduce/{second.id}"])
                        for bucket in model.layout_plan.buckets:
                            reduce_token, sync_token, publish_token = (
                                f"{operation}/{bucket.id}" for operation in ("reduce", "owner_sync", "publish"))
                            self.assertLess(plan.update_orders[reduce_token], plan.update_orders[sync_token])
                            self.assertLess(plan.update_orders[sync_token], plan.update_orders[publish_token])
                            self.assertEqual(plan.global_dependencies[sync_token], (reduce_token,))
                            if statistics:
                                self.assertIn(sync_token, plan.global_dependencies["statistics"])
                            self.assertIn(sync_token, plan.global_dependencies[publish_token])
                            for rank in model.mesh.group_for_rank("dense_dp", bucket.owner_rank).ranks:
                                calls = {call.order: call for call in plan.manifests[rank]}
                                reduction = calls[plan.update_orders[reduce_token]]
                                self.assertEqual(reduction.group, bucket.optimizer_group_for(rank).name)
                                self.assertEqual(reduction.root, bucket.owner_for(rank))
                                self.assertEqual(reduction.domain, "cpu" if cpu else "device")
                                publication = calls[plan.update_orders[publish_token]]
                                self.assertEqual((publication.operation, publication.group, publication.root),
                                                 ("broadcast", reduction.group, reduction.root))
                                sync = calls.get(plan.update_orders[sync_token])
                                self.assertEqual(sync is not None, rank in bucket.owner_ranks)
                                if sync is not None:
                                    self.assertEqual((sync.group, sync.operation, sync.shape, sync.dtype),
                                        (bucket.owner_group.name, "all_reduce_sum", (16,), "float32"))
                                    self.assertEqual(sync.communication_queue, None if cpu else sync.group)

    def test_single_sharding_group_does_not_add_an_owner_sync_collective(self):
        model = description(subgroups=1)
        self.assertFalse(any(token.startswith("owner_sync/") for token in joint_plan(model).update_orders))
        compile_training_preview(model)

    def test_preview_compiles_all_copies_and_serializes_their_real_memory(self):
        for chunks, cpu in ((1, False), (2, False), (2, True)):
            with self.subTest(chunks=chunks, cpu=cpu):
                model = description(chunks=chunks, cpu=cpu)
                preview = compile_training_preview(model, config=EngineConfig(max_grad_norm=0.5))
                payload = preview.to_dict()
                self.assertEqual(json.loads(preview.to_json()), payload)
                self.assertEqual(payload["metadata"]["gradient_statistics"]["norm_parameter_counting"],
                                 "canonical_owner_only")
                self.assertEqual(payload["metadata"]["gradient_statistics"]["finite_parameter_counting"],
                                 "all_optimizer_owners")
                for rank_description in payload["ranks"]:
                    rank = rank_description["rank"]
                    tasks = {task["id"] for task in rank_description["tasks"]}
                    for bucket in model.layout_plan.buckets:
                        self.assertEqual(f"step0/owner_sync/{bucket.id}" in tasks, rank in bucket.owner_ranks)
                resources = payload["metadata"]["resources"]
                expected = len(model.parameters) * 16 * 4 * 2
                self.assertEqual(sum(row["cpu_owner_master_bytes"] for row in resources), expected)
                self.assertEqual(sum(row["cpu_owner_optimizer_state_bytes"] for row in resources), expected)

    def test_preview_certificate_changes_when_the_optimizer_partition_changes(self):
        first = compile_training_preview(description(stages=1, subgroups=1))
        second = compile_training_preview(description(stages=1, subgroups=2))
        self.assertNotEqual(first.plan_id, second.plan_id)

    def test_every_optimizer_owner_reserves_its_actual_temporary_transfer_payloads(self):
        # Each owner updates one 16-element matrix with one FP32 momentum field.
        # Capacities below describe its incoming payload and candidate output,
        # including a compute-weight mirror only for host publication routes.
        cases = (
            # CPU gradient, master, state, slot family, input, host output, device output.
            (False, "cpu", "cpu", "optimizer", 16, 32, 32),
            (True, "cpu", "cpu", "optimizer_transform", 16, 16, 16),
            (False, "device", "cpu", "component", 16, 16, 32),
            (False, "cpu", "device", "component", 0, 16, 32),
            (False, "device", "device", "component", 0, 0, 32),
            (True, "device", "cpu", "component", 32, 32, 48),
            (True, "cpu", "device", "component", 16, 16, 32),
            (True, "device", "device", "component", 16, 16, 48),
        )
        for cpu, master, state, family, incoming, host_out, device_out in cases:
            with self.subTest(cpu=cpu, master=master, state=state):
                model = description(stages=1, cpu=cpu, master=master, state=state)
                bucket = model.layout_plan.buckets[0]
                self.assertEqual(len(bucket.owner_ranks), 2)
                payload = compile_training_preview(model).to_dict()
                resources = {row["rank"]: row for row in payload["metadata"]["resources"]}
                for rank, resource in resources.items():
                    owner = rank in bucket.owner_ranks
                    self.assertEqual(resource["temporary_device_transfer_slot_capacity_bytes"],
                                     (incoming + device_out) * 4 * 2 if owner else 0)
                    for location, outgoing in (("host", host_out), ("device", device_out)):
                        slots = resource["transfer_slots"][location]
                        if owner:
                            self.assertEqual(slots[f"{family}_in"]["element_capacity_by_dtype"],
                                             {"float32": incoming})
                            self.assertEqual(slots[f"{family}_out"]["element_capacity_by_dtype"],
                                             {"float32": outgoing})
                            self.assertEqual(slots[f"{family}_in"]["count"], 2)
                            self.assertEqual(slots[f"{family}_out"]["count"], 2)
                        elif family == "optimizer":
                            self.assertEqual(slots["optimizer_in"]["element_capacity_by_dtype"], {"float32": 0})
                            self.assertEqual(slots["optimizer_out"]["element_capacity_by_dtype"], {"float32": 0})
                        else:
                            self.assertNotIn(f"{family}_in", slots)
                            self.assertNotIn(f"{family}_out", slots)
                canonical = resources[bucket.owner_rank]
                for rank in bucket.owner_ranks:
                    self.assertEqual(resources[rank]["transfer_slots"], canonical["transfer_slots"])
                    self.assertEqual(resources[rank]["compiler_required_staging_bytes"],
                                     canonical["compiler_required_staging_bytes"])

    def test_all_cpu_transform_owners_reserve_the_declared_mixed_dtype_packets(self):
        model = description(stages=1, cpu=True, orthogonal_dtype="bfloat16")
        owners = model.layout_plan.buckets[0].owner_ranks
        resources = compile_training_preview(model).to_dict()["metadata"]["resources"]
        for resource in resources:
            self.assertEqual(resource["temporary_device_transfer_slot_capacity_bytes"],
                             (16 * 2 + 16 * 4) * 2 if resource["rank"] in owners else 0)
            if resource["rank"] in owners:
                for slots in resource["transfer_slots"].values():
                    self.assertEqual(slots["optimizer_transform_in"]["element_capacity_by_dtype"], {"bfloat16": 16})
                    self.assertEqual(slots["optimizer_transform_out"]["element_capacity_by_dtype"], {"float32": 16})

    def test_disjoint_collective_completions_do_not_create_a_false_global_barrier(self):
        mesh = ParallelMesh.from_logical_shape(expert_dp_degree=4, extra_groups=(
            GroupSpec("first", "optimizer_shard", (0, 1)),
            GroupSpec("second", "optimizer_shard", (2, 3)),
            GroupSpec("transfer", "transport", (0, 2)),
        ))
        graphs, manifests = {}, {}
        for rank in range(4):
            graph = TaskGraph()
            group = "first" if rank < 2 else "second"
            graph.add(Task("reduce", Lane.CPU_COMM, lambda _: None,
                dependencies=("recv",) if rank == 2 else (), communication_order=0))
            calls = [CommunicationCall(0, group, "reduce", (4,), "float32",
                                       root=0 if rank < 2 else 2, domain="cpu")]
            if rank in (0, 2):
                operation = "send" if rank == 0 else "recv"
                graph.add(Task(operation, Lane.COMM, lambda _: None,
                    dependencies=("reduce",) if rank == 0 else (), communication_order=1))
                calls.append(CommunicationCall(1, "transfer", operation, (1,), "float32", peer=2 - rank))
            graphs[rank], manifests[rank] = graph, tuple(calls)
        descriptions = {rank: describe_rank_graph(graph) for rank, graph in graphs.items()}
        validate_joint_graphs(mesh, descriptions, manifests)
        for change in ({"shape": (8,)}, {"dtype": "float16"}, {"operation": "broadcast"}):
            changed = {rank: tuple(replace(call, **change) if call.group == "second" else call
                                    for call in calls) for rank, calls in manifests.items()}
            with self.assertRaisesRegex(ValueError, "Joint ordinals"):
                validate_joint_graphs(mesh, descriptions, changed)

    def test_cpu_resource_binding_uses_local_shard_route_and_owner_cohort_separately(self):
        model = description(stages=1, cpu=True)
        bucket = model.layout_plan.buckets[0]
        rank = bucket.owner_ranks[0]
        shard = bucket.optimizer_group_for(rank)
        other = next(owner for owner in bucket.owner_ranks if owner != rank)
        neighbor = next(member for member in shard.ranks if member != rank)
        links = tuple(TopologyLink("cpu", left, right, resources=(resource,))
            for a, b, resource in ((rank, neighbor, "shard"), (rank, other, "owners"))
            for left, right in ((a, b), (b, a)))
        topology = replace(model.layout_plan.topology, links=links)
        layout = replace(model.layout_plan, topology=topology)
        graph = TaskGraph(scheduling=SchedulingPolicy({"shard": 1, "owners": 1}))
        graph.add(Task("reduce", Lane.CPU_COMM, lambda _: None, communication_order=0))
        graph.add(Task("sync", Lane.CPU_COMM, lambda _: None, communication_order=1))
        calls = (CommunicationCall(0, shard.name, "reduce", (16,), "float32", root=rank, domain="cpu"),
                 CommunicationCall(1, bucket.owner_group.name, "all_reduce_sum", (16,), "float32", domain="cpu"))
        bind_topology_resources(graph, rank=rank, mesh=model.mesh, layout=layout, manifest=calls,
            cpu_buckets={"reduce": bucket.id}, device_type="cuda")
        self.assertEqual(dict(graph.tasks["reduce"].resources), {"shard": 1})
        self.assertEqual(dict(graph.tasks["sync"].resources), {"owners": 1})


if __name__ == "__main__":
    unittest.main()
