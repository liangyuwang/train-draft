"""Compile stage-local AdamW slices through the PP and VPP joint schedulers."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from examples.benchmarking.workloads.parallel_training import _owner_intervals
from tierweave.compiler.validation import describe_rank_graph, validate_joint_graphs
from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology, ParameterShard, PipelinePath, TensorSpec
from tierweave.core.fused import SchedulingPolicy
from tierweave.training import (
    EngineConfig, InvocationDescription, OptimizerConfig, ParameterDescription, ParameterLayoutSpec,
    RankDescription, TrainingDescription, compile_training_preview,
)
from tierweave.training.inspection import preview
from tierweave.training.planning import plan_bucket_layout
from tierweave.training.state.sliced import plan_optimizer_partition
from tests.test_whole_owner_transfer import predecessors


def description(chunks=2, *, cpu_stages=()):
    paths = (PipelinePath((2, 1), "wire/a"), PipelinePath((0, 3), "wire/b"))
    groups = (GroupSpec("wire/a", "pp", (1, 2)), GroupSpec("wire/b", "pp", (0, 3)),
              GroupSpec("even", "dp", (0, 2)), GroupSpec("odd", "dp", (1, 3)),
              GroupSpec("alias", "dp", (0, 2)))
    mesh = ParallelTopology(GroupRegistry(4, groups), paths)
    stages = {r: tuple(range(mesh.stage_of(r), 2 * chunks, 2)) for r in range(4)}

    def fields(stage):
        location = "cpu" if stage in cpu_stages else "device"
        return dict(master_weight_residency=location, optimizer_state_residency=location)

    specs = tuple(ParameterLayoutSpec(
        f"w{i}", (1, 3 if i < 2 else 5), i, "even" if i % 2 == 0 else "odd",
        dtype="float32", state_names=("first_moment", "second_moment"), **fields(i),
    ) for i in range(2 * chunks))
    layout = plan_bucket_layout(specs, mesh.groups(), rank_stages=stages)
    params = tuple(ParameterDescription(p, optimizer=OptimizerConfig(kind="adamw"), **fields(p.stage))
                   for p in layout.placements)
    ranks = tuple(RankDescription(rank, tuple(InvocationDescription(f"block{i}", (f"w{i}",)) for i in hosted))
                  for rank, hosted in stages.items())
    registry = tuple(tuple((call.id,) for call in r.invocations) for r in ranks) if chunks > 1 else ()
    return TrainingDescription(mesh, params, ranks, (TensorSpec((2, 3), "float32"),) * (2 * chunks - 1),
                               microbatches=4, layout_plan=layout, virtual_chunks=chunks, chunks=registry,
                               device_type="cpu", include_field_map=True,
                               scheduling=SchedulingPolicy({"communication_temporary_bytes": 60}))


class SlicedPipelinePreviewTests(unittest.TestCase):
    def test_placement_can_differ_across_ranks_but_not_across_local_chunks(self):
        model = description(cpu_stages=(0, 2))
        result = compile_training_preview(model, optimizer_partition="sliced", max_pinned_bytes=20).to_dict()
        for rank, size in enumerate((20, 0, 12, 0)):
            resource = result["metadata"]["resources"][rank]
            self.assertEqual(resource["compiler_required_staging_bytes"], size)
            self.assertEqual(resource["sliced_optimizer_h2d_bytes"], size)
            self.assertEqual(resource["sliced_optimizer_d2h_bytes"], size)
            slots = resource["transfer_slots"]["host"]
            if size:
                self.assertEqual(slots["sliced_update"]["count"], 1)
            else:
                self.assertNotIn("sliced_update", slots)
        with self.assertRaisesRegex(ValueError, "uniform"):
            compile_training_preview(description(cpu_stages=(0,)), optimizer_partition="sliced")

    def test_pp_and_vpp_join_only_after_their_own_reductions_and_reader_releases(self):
        def wire(rank):
            return [{k: v for k, v in c.items() if k != "order"} for c in rank["manifest"]
                    if c["group"].startswith("wire/")]

        for chunks in (1, 2):
            model = description(chunks)
            for clip in (None, .5):
                config = EngineConfig(optimizer_window=1, check_finite=False, max_grad_norm=clip)
                ordinary = compile_training_preview(model, config=config).to_dict()
                report = compile_training_preview(model, config=config, optimizer_partition="sliced").to_dict()
                for rank, base in zip(report["ranks"], ordinary["ranks"], strict=True):
                    with self.subTest(chunks=chunks, clip=clip, rank=rank["rank"]):
                        self.assertTrue(wire(base))
                        self.assertEqual(wire(rank), wire(base))
                        tasks = {t["id"]: t for t in rank["tasks"]}
                        apply = "step0/optimizer/sliced/apply"
                        self.assertEqual([t for t in tasks if t.endswith("/apply")], [apply])
                        self.assertEqual("step0/accept_gradients" in predecessors(tasks, apply), clip is not None)
                        readers = {t for t in tasks if t.endswith("/release")}
                        self.assertEqual(len(readers), chunks * model.microbatches * 2)
                        self.assertTrue(readers <= predecessors(tasks, apply))
                        local = [t for t in report["metadata"]["sliced_transfers"] if rank["rank"] in t["rank_order"]]
                        self.assertEqual(len(local), chunks)
                        for segment in local:
                            stage = segment["stage"]
                            suffix = f"sliced/stage{stage}/{segment['group']}"
                            reduce, publish = f"step0/reduce/{suffix}", f"step0/publish/{suffix}"
                            self.assertEqual(tasks[reduce]["dependencies"], [f"pipeline.stage{stage}.mb3.backward"])
                            self.assertIn(reduce, predecessors(tasks, apply))
                            if clip is not None:
                                self.assertIn(reduce, predecessors(tasks, "step0/gradient_statistics"))
                            self.assertIn(apply, predecessors(tasks, publish))
                            for bucket in segment["bucket_ids"]:
                                commit = f"step0/publish/{bucket}/commit"
                                self.assertIn(publish, predecessors(tasks, commit))
                                self.assertIn(commit, predecessors(tasks, "step0/commit_fence"))
                        if chunks == 2 and rank["rank"] == 0:
                            early = tasks["step0/reduce/sliced/stage2/even"]
                            self.assertNotIn("pipeline.stage0.mb3.backward", early["effective_dependencies"])
                            self.assertLess(early["communication_order"], max(c["order"] for c in rank["manifest"]
                                                                           if c["group"] == "wire/b"))

    def test_stage_local_intervals_pack_across_chunks_without_wire_padding(self):
        model = description()
        meta = compile_training_preview(model, optimizer_partition="sliced").to_dict()["metadata"]
        segments = meta["sliced_transfers"]
        self.assertEqual([(s["stage"], s["group"], s["valid_elements_per_owner"]) for s in segments],
                         [(0, "even", [2, 1]), (1, "odd", [2, 1]), (2, "even", [3, 2]), (3, "odd", [3, 2])])
        self.assertEqual(len({s[phase] for s in segments for phase in ("reduce_order", "publish_order")}), 8)
        for s in segments:
            self.assertEqual(s["wire_offsets"], {f"w{s['stage']}": 0})
            self.assertEqual(s["padding_elements"], 1)
            for phase in ("reduce", "publish"):
                order = meta["field_map"]["update_orders"][f"{phase}/{s['bucket_ids'][0]}"]
                self.assertEqual(order, s[f"{phase}_order"])

        for rank, resource in enumerate(meta["resources"]):
            valid = [2, 3] if rank < 2 else [1, 2]
            self.assertEqual([s["offset"] for s in resource["optimizer_segments"]], [0, valid[0]])
            self.assertEqual([s["numel"] for s in resource["optimizer_segments"]], valid)
            self.assertEqual(resource["device_owner_master_bytes"], 4 * sum(valid))
            self.assertEqual(resource["device_owner_optimizer_state_bytes"], 8 * sum(valid))
            self.assertEqual(resource["wire_padding_bytes"], 0 if rank < 2 else 8)
            self.assertEqual(resource["temporary_device_transfer_slot_capacity_bytes"], 12 * sum(valid))
            self.assertEqual(resource["transfer_slots"]["device"]["optimizer_task_compute"]["count"], 1)

    def test_missing_member_or_wrong_group_is_rejected_by_joint_certification(self):
        model = description()
        with patch.object(preview, "describe_execution_plan", wraps=preview.describe_execution_plan) as capture:
            compile_training_preview(model, optimizer_partition="sliced")
        graphs = {rank: describe_rank_graph(graph) for rank, graph in capture.call_args.args[0].items()}
        manifests = capture.call_args.kwargs["manifests"]
        validate_joint_graphs(model.mesh, graphs, manifests)
        calls = manifests[0]
        reduce = next(c for c in calls if c.operation == "reduce_scatter")
        task = next(key for key, order in graphs[0].communication_tasks.items() if order == reduce.order)
        wrong_queue = replace(graphs[0], communication_queues={**graphs[0].communication_queues, task: "alias"})
        with self.assertRaisesRegex(ValueError, "communication queue differs"):
            validate_joint_graphs(model.mesh, {**graphs, 0: wrong_queue}, manifests)
        for replacement in ((), (replace(reduce, group="alias", communication_queue="alias"),)):
            changed = tuple(item for c in calls for item in (replacement if c is reduce else (c,)))
            with self.subTest(replacement=replacement), self.assertRaisesRegex(ValueError, "Collective count"):
                validate_joint_graphs(model.mesh, graphs, {**manifests, 0: changed})

    def test_observer_checks_stage_local_coverage_against_the_global_model(self):
        layout = description().layout_plan
        plan = plan_optimizer_partition("sliced", layout)
        offsets = {"w0": (0, 3), "w1": (3, 6), "w2": (6, 11), "w3": (11, 16)}
        shards = {"w0": ParameterShard("w0", (1, 3)), "w2": ParameterShard("w2", (1, 5))}
        store = SimpleNamespace(layout_plan=layout, sliced_plan=plan, entries=shards)
        self.assertEqual(_owner_intervals(store, shards, offsets, 2), {"w0": (2, 3), "w2": (3, 5)})
        with patch.object(type(plan), "slices", return_value=plan.slices(2)[:1]):
            with self.assertRaisesRegex(ValueError, "slice coverage"):
                _owner_intervals(store, shards, offsets, 2)
