"""Bucket training integration definitions for an external validation environment.

The metadata fixtures below allocate no tensors. None of these definitions was
executed during the source-only implementation pass.
"""
import builtins
from dataclasses import replace
import unittest
from unittest.mock import patch

from tierweave.training.adapters.contracts import Invocation
from tierweave.core import ParallelMesh, TensorSpec
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.planning.buckets import plan_bucket_layout
from tierweave.runtime import Communicator, ProcessGroups, Residency
from tierweave.training import EngineConfig, Microbatch, OptimizerConfig, PipelineConfig, TrainingEngine
from tierweave.training.inspection.preview import InvocationDescription, ParameterDescription, RankDescription, TrainingDescription, _BlockMetadata, _describe_store, compile_training_preview


def fixture(stages=1, replicas=2, microbatches=3):
    mesh = ParallelMesh(stages * replicas, 1, stages)
    specifications = []
    kinds = {}
    for stage in range(stages):
        for index, name in enumerate(("a", "b", "c", "d")):
            key = f"stage{stage}.{name}"
            kind = "adamw" if name == "b" else "muon"
            kinds[key] = kind
            specifications.append(ParameterLayoutSpec(
                key, (2, 2), stage, f"dense_dp/{stage}", "float32",
                "resident" if name in {"a", "b"} else "streamed",
                ("first_moment", "second_moment") if kind == "adamw" else ("momentum",),
                owner_rank=mesh.rank(0, stage, 0), ready_order=stage * 4 + index,
            ))
    layout = plan_bucket_layout(specifications, mesh.groups(),
        rank_stages={rank: mesh.coordinates(rank)[1] for rank in range(mesh.world_size)},
        bucket_target_bytes=32)
    by_key = {spec.key: spec for spec in specifications}
    parameters = tuple(ParameterDescription(placement, Residency(by_key[placement.key].residency),
                                            OptimizerConfig(kind=kinds[placement.key]))
                       for placement in layout.placements)
    ranks = []
    for rank in range(mesh.world_size):
        stage = mesh.coordinates(rank)[1]
        ranks.append(RankDescription(rank, (
            InvocationDescription("first", (f"stage{stage}.a", f"stage{stage}.c")),
            InvocationDescription("second", (f"stage{stage}.b", f"stage{stage}.d")),
            InvocationDescription("shared", (f"stage{stage}.a",)),
        )))
    description = TrainingDescription(mesh, parameters, tuple(ranks),
        tuple(TensorSpec((2, 2), "float32") for _ in range(stages - 1)),
        microbatches=microbatches, layout_plan=layout)
    return description


def engine_for(description, rank=0, *, pipeline=False, distributed=True, config=EngineConfig()):
    store = _describe_store(description, rank, 1 << 20)
    group_metadata = ProcessGroups(description.mesh, rank,
        {group.name: None for group in description.mesh.groups()}, "nccl")
    communicator = Communicator(group_metadata) if distributed else None
    local = next(item for item in description.ranks if item.rank == rank)
    invocations = tuple(Invocation(call.id, _BlockMetadata(call.parameter_keys)) for call in local.invocations)
    pipe = (PipelineConfig(description.boundaries, description.layout_plan.placements)
            if pipeline else None)
    engine = TrainingEngine(store, invocations, None, config=config,
                            communicator=communicator, pipeline=pipe)
    stage = description.mesh.coordinates(rank)[1]
    batches = tuple(Microbatch(object() if stage == 0 else None, object())
                    for _ in range(description.microbatches))
    return engine, batches


class BucketTrainingTests(unittest.TestCase):
    def test_local_and_dp_use_one_reduction_and_update_per_bucket(self):
        for replicas in (1, 2):
            model = fixture(replicas=replicas)
            engine, batches = engine_for(model, distributed=replicas > 1)
            plan = engine.compile_step(batches, lambda *_: None, capture_external_stream=False)
            self.assertEqual(engine.parameter_order, model.layout_plan.parameter_order)
            self.assertEqual(engine.bucket_order, model.layout_plan.bucket_ids)
            self.assertEqual(len(engine.buckets), 2)
            self.assertTrue(all(len(bucket.keys) == 2 for bucket in engine.buckets))
            for bucket in engine.buckets:
                self.assertIn(f"step0/reduce/{bucket.id}", plan.graph.tasks)
                self.assertIn(f"step0/optimizer/{bucket.id}/compute", plan.graph.tasks)
                self.assertNotIn(f"step0/publish/{bucket.id}/copy", plan.graph.tasks)
                for key in bucket.keys:
                    self.assertNotIn(f"step0/reduce/{key}", plan.graph.tasks)
            if replicas > 1:
                self.assertEqual(sum(call.operation == "reduce" for call in plan.manifest), 2)
                self.assertEqual(sum(call.operation == "broadcast" for call in plan.manifest), 2)
                self.assertIn(model.layout_plan.signature, plan.certificate)
                self.assertTrue(all(call.shape == (8,) for call in plan.manifest
                                    if call.operation in {"reduce", "broadcast"}))
            else:
                self.assertFalse(plan.manifest)

    def test_bucket_waits_for_every_member_and_reuses_one_window_after_commit(self):
        model = fixture(replicas=1)
        engine, batches = engine_for(model, distributed=False,
                                    config=EngineConfig(prefetch_depth=1, optimizer_window=1))
        plan = engine.compile_step(batches, lambda *_: None, capture_external_stream=False)
        first, second = engine.buckets
        self.assertEqual(set(plan.graph.tasks[f"step0/reduce/{first.id}"].dependencies),
                         {"step0/mb2/backward", "step0/mb2/b1"})
        apply = plan.graph.tasks[f"step0/optimizer/{first.id}/apply"]
        for microbatch in range(model.microbatches):
            for phase in ("f", "b"):
                for block in (0, 1, 2):
                    self.assertIn(f"step0/mb{microbatch}/{phase}{block}/release", apply.dependencies)
        self.assertEqual(plan.graph.tasks[f"step0/optimizer/{second.id}/stage"].dependencies,
                         (f"step0/publish/{first.id}/commit", "step0/optimizer_phase_ready"))
        self.assertIn(f"step0/optimizer/{first.id}/device_release", apply.dependencies)

    def test_nonowner_has_no_optimizer_and_keeps_the_backing_refresh(self):
        model = fixture()
        engine, batches = engine_for(model, rank=1)
        plan = engine.compile_step(batches, lambda *_: None, capture_external_stream=False)
        self.assertFalse(any("/optimizer/" in key for key in plan.graph.tasks))
        for bucket in engine.buckets:
            self.assertIn(f"step0/publish/{bucket.id}/copy", plan.graph.tasks)
            self.assertEqual(plan.graph.tasks[f"step0/publish/{bucket.id}/commit"].dependencies,
                             (f"step0/publish/{bucket.id}/copy",))

    def test_dp_rejects_store_rank_or_layout_stage_mismatching_communicator(self):
        model = fixture()
        engine, _ = engine_for(model)
        wrong_rank = Communicator(ProcessGroups(model.mesh, 1,
            {group.name: None for group in model.mesh.groups()}, "nccl"))
        with self.assertRaisesRegex(ValueError, "Store and communicator global ranks differ"):
            TrainingEngine(engine.store, engine.invocations, None, communicator=wrong_rank)
        layout = model.layout_plan
        wrong_stage = replace(layout,
            parameters=tuple(replace(spec, stage=1) for spec in layout.parameters),
            buckets=tuple(replace(bucket, stage=1) for bucket in layout.buckets),
            shards=tuple(replace(shard, stage=1) for shard in layout.shards))
        store = replace(engine.store, layout_plan=wrong_stage,
                        buckets={bucket.id: bucket for bucket in wrong_stage.buckets})
        with self.assertRaisesRegex(ValueError, "Bucket layout stage differs"):
            TrainingEngine(store, engine.invocations, None, communicator=engine.communicator)

    def test_pp_preview_uses_bucket_manifests_and_explicit_storage_without_torch(self):
        model = fixture(stages=2)
        original_import = builtins.__import__

        def reject_torch(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("Bucket preview must not import PyTorch")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", reject_torch), \
                patch.object(ProcessGroups, "create", side_effect=AssertionError("No process groups")):
            document = compile_training_preview(model).to_dict()
        self.assertEqual(document["metadata"]["bucket_layout_signature"], model.layout_plan.signature)
        self.assertEqual(document["metadata"]["optimizer_window_unit"], "buckets")
        for rank in document["ranks"]:
            self.assertEqual(sum(call["operation"] == "reduce" for call in rank["manifest"]), 2)
            self.assertEqual(sum(call["operation"] == "broadcast" for call in rank["manifest"]), 2)
        for resource in document["metadata"]["resources"]:
            self.assertEqual(len(resource["buckets"]), 2)
            self.assertTrue(resource["persistent_buffers"])
            self.assertIn("weights", resource["transfer_slots"]["host"])
            self.assertEqual(resource["copy_policy"]["gradient_bucket_pack"],
                             "none at reduction; device gradients are bucket views, "
                             "CPU gradients accumulate into shared bucket views")

    def test_preview_counts_allocated_arena_capacity_including_reserved_tail(self):
        model = fixture()
        layout = model.layout_plan
        backing = next(buffer for buffer in layout.buffers if buffer.kind == "backing")
        gradient = next(buffer for buffer in layout.buffers
                        if buffer.kind == "gradient" and buffer.regions == backing.regions)
        padded = replace(layout, buffers=tuple(
            replace(buffer, numel=buffer.numel + 4)
            if buffer.id in {backing.id, gradient.id} else buffer
            for buffer in layout.buffers))
        before = compile_training_preview(model).to_dict()
        after = compile_training_preview(replace(model, layout_plan=padded)).to_dict()
        self.assertNotEqual(before["plan_id"], after["plan_id"])
        for old, new in zip(before["metadata"]["resources"], after["metadata"]["resources"]):
            expected = 16 if old["rank"] in backing.ranks else 0
            self.assertEqual(new["cpu_backing_bytes"] - old["cpu_backing_bytes"], expected)
            self.assertEqual(new["compute_gradient_bytes"] - old["compute_gradient_bytes"], expected)

    def test_an_invocation_working_set_can_span_multiple_buckets(self):
        model = fixture(replicas=1)
        # Split the streamed domain into singleton buckets by lowering target
        # bytes. One invocation consumes both, so its slot must hold both.
        layout = plan_bucket_layout(model.layout_plan.parameters, model.mesh.groups(),
            rank_stages={0: 0}, bucket_target_bytes=16)
        rank = RankDescription(0, (InvocationDescription("all", layout.parameter_order),))
        model = replace(model, layout_plan=layout, parameter_order=None, ranks=(rank,))
        engine, _ = engine_for(model, distributed=False)
        host, _ = engine.slot_layouts()
        self.assertEqual(host["weights"][0], {"float32": 8})
        self.assertEqual(host["weights"][1], engine.config.prefetch_depth)


if __name__ == "__main__":
    unittest.main()
