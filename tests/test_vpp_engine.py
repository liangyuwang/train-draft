"""Full VPP/owner/offload graphs certified without importing a tensor runtime."""
from dataclasses import replace
import json
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.compiler import describe_rank_graph, validate_joint_graphs
from tierweave.training.adapters.contracts import BlockCommunication, Invocation
from tierweave.core import FusedOpContract, ParallelMesh, PipelineLayout, SchedulingPolicy, TensorSpec
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.state.ownership import ParameterPlacement
from tierweave.training.planning.buckets import plan_bucket_layout
from tierweave.runtime import Communicator, ProcessGroups, Residency
from tierweave.training import (
    EngineConfig, InvocationDescription, Microbatch, OptimizerConfig, ParameterDescription,
    PipelineConfig, RankDescription, TrainingDescription, TrainingEngine,
    compile_training_preview, make_interleaved_1f1b_schedule,
)
from tierweave.training.inspection.preview import _BlockMetadata, _describe_store
from tierweave.training.compilation.blocks import FunctionalStageLowerer


def description(physical=2, chunks=2, microbatches=4, *, replicas=2,
                cpu_grad=False, components=False, communicating=False, retain=False):
    mesh = ParallelMesh.from_logical_shape(pp_degree=physical, expert_dp_degree=replicas,
        rank_order=tuple(reversed(range(physical * replicas))))
    parameters, metadata = [], []
    for stage in range(physical * chunks):
        group = mesh.group_for_rank("dense_dp", mesh.rank(0, stage % physical, 0))
        kind = "muon" if stage % 2 == 0 else "adamw"
        gradient = "cpu" if cpu_grad and stage % 2 == 0 else "device"
        resident = components and stage % 2 == 0
        dtype = "bfloat16" if components and gradient == "device" else "float32"
        residency = Residency.RESIDENT if resident else Residency.STREAMED
        master = state = "device" if resident else "cpu"
        placement = ParameterPlacement(f"p{stage}", stage, group.name, group.ranks[stage % replicas],
                                       (4, 4), "float32")
        parameters.append(ParameterDescription(placement, residency, OptimizerConfig(kind=kind),
            gradient_residency=gradient, master_weight_residency=master,
            optimizer_state_residency=state, grad_storage_dtype=dtype))
        metadata.append(ParameterLayoutSpec(placement.key, placement.shape, stage, group.name,
            dtype="float32", residency=residency.value, owner_rank=placement.owner_rank,
            state_names=("momentum",) if kind == "muon" else ("first_moment", "second_moment"),
            gradient_residency=gradient, master_weight_residency=master,
            optimizer_state_residency=state, grad_storage_dtype=dtype))
    layout = plan_bucket_layout(metadata, mesh.groups(),
        rank_stages={rank: tuple(range(mesh.stage_of(rank), physical * chunks, physical))
                     for rank in range(mesh.world_size)}, bucket_target_bytes=64,
        rank_hosts={rank: 0 for rank in range(mesh.world_size)})
    ranks, chunk_registry = [], []
    for rank in range(mesh.world_size):
        calls, row = [], []
        for stage in range(mesh.stage_of(rank), physical * chunks, physical):
            contract = None
            if communicating:
                group = mesh.group_for_rank("dense_dp", rank).name
                contract = BlockCommunication(FusedOpContract("vpp.forward", group, "4x4"),
                                               FusedOpContract("vpp.backward", group, "4x4"))
            # A parameterless trailing block ensures optimizer scratch waits
            # for records that do not occur in last_backward's parameter map.
            ids = (f"b{stage}", f"tail{stage}")
            calls.extend((InvocationDescription(ids[0], (f"p{stage}",), activation_bytes=32 + stage,
                activation_policy="retain" if retain and stage % 2 == 0 else "recompute",
                communication=contract), InvocationDescription(ids[1], (), activation_bytes=4)))
            row.append(ids)
        ranks.append(RankDescription(rank, tuple(calls)))
        chunk_registry.append(tuple(row))
    return TrainingDescription(mesh, tuple(parameters), tuple(ranks),
        (TensorSpec((2, 4), "float32"),) * (physical * chunks - 1),
        microbatches=microbatches, layout_plan=layout, virtual_chunks=chunks,
        chunks=tuple(chunk_registry), scheduling=SchedulingPolicy(max_in_flight=8))


def compile_engines(model, config=EngineConfig(), concurrent=True, *, pipeline=None):
    if pipeline is None:
        pipeline = PipelineConfig(model.boundaries, tuple(item.placement for item in model.parameters),
            virtual_chunks=model.virtual_chunks, chunks=model.chunks,
            layout=model.pipeline_layout, stage_costs=model.stage_costs)
    invocations = {rank.rank: tuple(Invocation(call.id,
        _BlockMetadata(call.parameter_keys, call.activation_policy),
        activation_bytes=call.activation_bytes, communication=call.communication)
        for call in rank.invocations) for rank in model.ranks}
    block_plans = ({rank: tuple(call.plan for call in calls) for rank, calls in invocations.items()}
                   if any(call.communication for row in invocations.values() for call in row) else None)
    engines, plans = {}, {}
    for rank in range(model.mesh.world_size):
        groups = ProcessGroups(model.mesh, rank, {group.name: None for group in model.mesh.groups()}, "nccl")
        groups.configure_cpu(model.layout_plan, create=False)
        engine = TrainingEngine(_describe_store(model, rank, 1 << 24), invocations[rank],
            SimpleNamespace(capacities={}, max_in_flight=8), config=config,
            communicator=Communicator(groups), pipeline=pipeline,
            scheduling=model.scheduling, block_plans=block_plans)
        engine._communication_concurrency = concurrent
        stage = model.mesh.stage_of(rank)
        batches = tuple(Microbatch(object() if stage == 0 else None,
                                  object() if stage == model.mesh.pp_degree - 1 else None)
                        for _ in range(model.microbatches))
        loss = (lambda *_: None) if stage == model.mesh.pp_degree - 1 else None
        engines[rank] = engine
        plans[rank] = engine.compile_step(batches, loss, capture_external_stream=False)
    validate_joint_graphs(model.mesh, {rank: describe_rank_graph(plan.graph) for rank, plan in plans.items()},
                          {rank: plan.manifest for rank, plan in plans.items()})
    return engines, plans


def ancestors(graph, key):
    dependencies = graph.effective_dependencies()
    result, pending = set(), list(dependencies[key])
    while pending:
        source = pending.pop()
        if source not in result:
            result.add(source)
            pending.extend(dependencies[source])
    return result


class VirtualPipelineEngineTests(unittest.TestCase):
    def test_joint_rank_graphs_cover_mixed_offload_and_fallback(self):
        for physical, chunks, batches in ((1, 2, 2), (2, 2, 2), (2, 3, 4), (4, 2, 8)):
            for window, concurrent in ((1, False), (2, True)):
                for finite, norm in ((False, None), (True, 1.0)):
                    with self.subTest(physical=physical, chunks=chunks, window=window, finite=finite):
                        model = description(physical, chunks, batches, cpu_grad=True,
                                            components=True, communicating=True, retain=True)
                        _, plans = compile_engines(model, EngineConfig(prefetch_depth=window,
                            optimizer_window=window, grad_transfer_window=window,
                            check_finite=finite, max_grad_norm=norm), concurrent)
                        reference = plans[0].joint_plan
                        for rank, plan in plans.items():
                            self.assertEqual(plan.manifest, reference.manifests[rank])
                            self.assertEqual(plan.joint_plan, reference)
                            self.assertEqual(sum(key == "step0/begin" for key in plan.graph.tasks), 1)
                            self.assertEqual(len(plan.pipeline_plan.backward_ids), chunks * batches)
                            for parameter in model.parameters:
                                key = parameter.placement.key
                                bucket = model.layout_plan.bucket_for_parameter(key)
                                optim = any(name.startswith(f"step0/optimizer/{bucket.id}/")
                                            for name in plan.graph.tasks)
                                self.assertEqual(optim, rank == parameter.placement.owner_rank)
                            if "step0/optimizer_phase_ready" in plan.graph.tasks:
                                deps = ancestors(plan.graph, "step0/optimizer_phase_ready")
                                for retired in plan.pipeline_plan.retirement_ids.values():
                                    self.assertIn(retired, deps)

    def test_clipping_waits_all_final_gradients_and_keeps_owner_norm(self):
        model = description(cpu_grad=True)
        _, plans = compile_engines(model, EngineConfig(max_grad_norm=0.5))
        for rank, plan in plans.items():
            deps = ancestors(plan.graph, "step0/global_statistics")
            for stage in range(model.mesh.stage_of(rank), 4, 2):
                bucket = model.layout_plan.bucket_for_parameter(f"p{stage}")
                boundary = f"pipeline.stage{stage}.mb3.backward"
                # CPU parameter gradients finish at accumulation. The public
                # backward task separately projects the PP input gradient.
                producer = (f"step0/chunk{stage}/mb3/b0/gradient_accumulate"
                            if bucket.gradient_residency == "cpu" else boundary)
                reduction = f"step0/reduce/{bucket.id}"
                self.assertIn(producer, plan.graph.tasks[reduction].dependencies)
                self.assertIn(producer, deps)
                self.assertIn(reduction, deps)
                self.assertIn(boundary, ancestors(plan.graph, plan.result_id))
            for key, task in plan.graph.tasks.items():
                if "/optimizer/" in key and key.endswith("/compute"):
                    self.assertIn("step0/global_statistics", ancestors(plan.graph, key))

    def test_config_is_frozen_picklable_and_validates_chunks(self):
        model = description()
        pipeline = PipelineConfig(model.boundaries, tuple(item.placement for item in model.parameters),
                                  virtual_chunks=2, chunks=model.chunks)
        self.assertEqual(pickle.loads(pickle.dumps(pipeline)), pipeline)
        for kwargs in ({"virtual_chunks": True}, {"virtual_chunks": 0},
                       {"virtual_chunks": 2, "chunks": ()},
                       {"chunks": ((("same",), ("same",)),)}):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                replace(pipeline, **kwargs)

    def test_invalid_microbatch_count_and_cross_chunk_alias_rejected(self):
        model = description()
        with self.assertRaisesRegex(ValueError, "divisible"):
            replace(model, microbatches=3)
        ranks = list(model.ranks)
        row = ranks[0]
        calls = list(row.invocations)
        calls[2] = replace(calls[2], parameter_keys=(calls[0].parameter_keys[0], calls[2].parameter_keys[0]))
        ranks[0] = replace(row, invocations=tuple(calls))
        with self.assertRaisesRegex(ValueError, "Cross-chunk"):
            replace(model, ranks=tuple(ranks))

    def test_preview_reports_vpp_and_retained_budget_across_chunks(self):
        model = description(retain=True)
        result = compile_training_preview(model, config=EngineConfig(max_retained_bytes=1 << 20))
        payload = json.loads(result.to_json())
        self.assertEqual(payload["metadata"]["virtual_pipeline"]["logical_stages"], 4)
        engines, _ = compile_engines(model)
        for rank, engine in engines.items():
            memory = engine.retained_memory(model.microbatches)
            schedule = make_interleaved_1f1b_schedule(model.mesh.pp_degree, model.microbatches,
                                                     model.virtual_chunks)
            physical = model.mesh.stage_of(rank)
            self.assertEqual(memory["max_live_microbatches"], schedule.max_live_on_rank(physical))
            slot_bytes = {}
            for (stage, _), slot in schedule.activation_slots(physical).items():
                slot_bytes[slot] = max(slot_bytes.get(slot, 0), 36 + stage)
            self.assertEqual(memory["saved_activation_bytes"], sum(slot_bytes.values()))
            self.assertEqual(memory["required_retained_bytes"],
                             memory["saved_activation_bytes"] + memory["retained_weight_bytes"])
        required = max(engine.retained_memory(model.microbatches)["required_retained_bytes"]
                       for engine in engines.values())
        with self.assertRaisesRegex(ValueError, "Saved activations"):
            compile_training_preview(model, config=EngineConfig(max_retained_bytes=required - 1))

    def test_unused_invalid_hosted_stage_is_rejected(self):
        model = description()
        hosted = dict(model.layout_plan.rank_stages)
        hosted[0] += (100,)
        layout = replace(model.layout_plan, rank_stages=hosted)
        with self.assertRaisesRegex(ValueError, "hosted stages"):
            replace(model, layout_plan=layout)

    def test_v1_config_keeps_original_graph(self):
        model = description(2, 1, 3)
        old = replace(model, chunks=())
        _, explicit = compile_engines(model)
        _, legacy = compile_engines(old)
        for rank in explicit:
            self.assertEqual(explicit[rank].graph.execution_signature(), legacy[rank].graph.execution_signature())
            self.assertEqual(explicit[rank].manifest, legacy[rank].manifest)

    def test_registered_phases_preserve_chunk_partition(self):
        engines, _ = compile_engines(description())
        engine = engines[0]
        engine.register_phase("same", config=replace(engine.config, optimizer_window=1))
        with self.assertRaisesRegex(ValueError, "concatenate"):
            engine.register_phase("swapped", tuple(reversed(engine.invocations)))

    def test_canonical_layout_and_legacy_inputs_compile_the_same_graph(self):
        model = description(communicating=True)
        layout = PipelineLayout(model.mesh, model.virtual_chunks, model.chunks)
        canonical = PipelineConfig(model.boundaries, tuple(item.placement for item in model.parameters),
                                   layout=layout)
        self.assertEqual(canonical.virtual_chunks, 2)
        self.assertEqual(canonical.chunks, model.chunks)
        self.assertEqual(pickle.loads(pickle.dumps(canonical)), canonical)
        _, legacy = compile_engines(model)
        engines, explicit = compile_engines(model, pipeline=canonical)
        for rank, plan in explicit.items():
            self.assertIs(engines[rank].pipeline_layout, layout)
            self.assertEqual(plan.graph.execution_signature(), legacy[rank].graph.execution_signature())
            self.assertEqual(plan.manifest, legacy[rank].manifest)
            self.assertEqual(plan.certificate, legacy[rank].certificate)

    def test_unequal_chunk_sizes_use_one_rank_context(self):
        model = description(retain=True, communicating=True)
        chunks = tuple((row[0][:1], (*row[0][1:], *row[1])) for row in model.chunks)
        layout = PipelineLayout(model.mesh, 2, chunks)
        model = replace(model, chunks=(), virtual_chunks=None, pipeline_layout=layout)
        captured = []

        def lowerer(*args, **kwargs):
            instance = FunctionalStageLowerer(*args, **kwargs)
            captured.append(instance)
            return instance

        with patch('tierweave.training.compilation.step.FunctionalStageLowerer', side_effect=lowerer):
            _, plans = compile_engines(model)
        self.assertEqual(len(captured), model.mesh.world_size)
        for rank_lowerer, plan in zip(captured, plans.values()):
            self.assertEqual([len(child.invocations) for child in rank_lowerer.chunk_lowerers.values()], [1, 3])
            self.assertTrue(all(child.rank_context is rank_lowerer.rank_context
                                for child in rank_lowerer.chunk_lowerers.values()))
            self.assertEqual(len(rank_lowerer.retirement_ids), 2 * model.microbatches)
            self.assertEqual([key for key in plan.graph.tasks if key.endswith("/begin")], ["step0/begin"])

    def test_layout_rejects_conflicting_legacy_settings_and_topology(self):
        model = description()
        layout = PipelineLayout(model.mesh, 2, model.chunks)
        parameters = tuple(item.placement for item in model.parameters)
        with self.assertRaisesRegex(ValueError, "Legacy chunk settings"):
            PipelineConfig(model.boundaries, parameters, virtual_chunks=1, layout=layout)
        with self.assertRaisesRegex(ValueError, "Legacy chunk settings"):
            PipelineConfig(model.boundaries, parameters, chunks=tuple(tuple(reversed(row)) for row in model.chunks),
                           layout=layout)
        wrong = PipelineLayout(ParallelMesh.from_logical_shape(pp_degree=2, expert_dp_degree=2),
                               2, model.chunks)
        config = PipelineConfig(model.boundaries, parameters, layout=wrong)
        with self.assertRaisesRegex(ValueError, "topology differs"):
            config.resolve_layout(model.mesh)
        with self.assertRaisesRegex(ValueError, "topology differs"):
            replace(model, pipeline_layout=wrong)

    def test_stage_costs_are_validated_and_participate_in_certification(self):
        model = description()
        parameters = tuple(item.placement for item in model.parameters)
        layout = PipelineLayout(model.mesh, 2, model.chunks)
        for costs in (((1.0, 2.0),), ((-1.0, 2.0),) * 4, ((float("nan"), 2.0),) * 4,
                      ((1.0, float("inf")),) * 4, ((True, 2.0),) * 4, ((1.0,),) * 4):
            with self.subTest(costs=costs), self.assertRaises(ValueError):
                PipelineConfig(model.boundaries, parameters, layout=layout, stage_costs=costs)
        base = PipelineConfig(model.boundaries, parameters, layout=layout,
                              stage_costs=((1, 2), (2, 3), (3, 5), (1, 1)))
        changed = replace(base, stage_costs=((2, 4), (4, 6), (6, 10), (2, 2)))
        self.assertEqual(base.stage_costs[0], (1.0, 2.0))
        _, first = compile_engines(model, pipeline=base)
        _, second = compile_engines(model, pipeline=changed)
        for rank in first:
            self.assertNotEqual(first[rank].certificate, second[rank].certificate)
            self.assertEqual(first[rank].pipeline_plan.global_communication,
                             second[rank].pipeline_plan.global_communication)


if __name__ == "__main__":
    unittest.main()
