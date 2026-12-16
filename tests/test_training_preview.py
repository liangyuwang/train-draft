"""Training-preview regression specifications; not executed during development."""
import builtins
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from tierweave.core.communication import GroupRegistry, ParallelMesh, ParallelTopology
from tierweave.core.parameter_sharding import ParameterShard
from tierweave.training.state.ownership import ParameterPlacement
from tierweave.core.tensors import TensorSpec
from tierweave.runtime.distributed import ProcessGroups
from tierweave.runtime.weights import Residency
from tierweave.training.engine.engine import EngineConfig, TrainingEngine
from tierweave.training import (LogicalParameter, OptimizerChoice, RuntimeOptimizerConfig,
                                StepBehavior, StepField, resolve_optimizer_policy)
from tierweave.training.optimizers import OptimizerConfig, OptimizerUnitLayout
from tierweave.training.inspection.preview import InvocationDescription, ParameterDescription, RankDescription, TrainingDescription, compile_training_preview


def description(stages=2, *, replicas=2, microbatches=3, device_type="cuda"):
    mesh = ParallelMesh(stages * replicas, 1, stages)
    parameters = []
    for stage in range(stages):
        for name, residency, kind in (("weight", Residency.RESIDENT, "muon"),
                                       ("other", Residency.STREAMED, "adamw")):
            parameters.append(ParameterDescription(
                ParameterPlacement(f"stage{stage}.{name}", stage, f"dense_dp/{stage}",
                                   mesh.rank(0, stage, 0), (4, 4), "float16"),
                residency, OptimizerConfig(kind=kind),
            ))
    ranks = []
    for rank in range(mesh.world_size):
        stage = mesh.coordinates(rank)[1]
        ranks.append(RankDescription(rank, (
            InvocationDescription("first", (f"stage{stage}.weight", f"stage{stage}.other"), 0.1, 0.2),
            InvocationDescription("shared_again", (f"stage{stage}.weight",), 0.03, 0.04),
        )))
    return TrainingDescription(mesh, parameters, ranks,
        tuple(TensorSpec((2, 4), "float16") for _ in range(stages - 1)),
        microbatches=microbatches, device_type=device_type)


class TrainingPreviewTests(unittest.TestCase):
    def test_changing_algorithm_preserves_weight_coordinates_but_changes_required_state(self):
        from tierweave.training import ParameterLayoutSpec
        from tierweave.training.planning import plan_bucket_layout

        mesh = ParallelMesh(1, 1)
        ranks = (RankDescription(0, (InvocationDescription("block", ("projection",)),)),)
        reports = {}
        for kind, states in (("adamw", ("first_moment", "second_moment")), ("muon", ("momentum",))):
            optimizer = OptimizerConfig(kind=kind)
            policy = resolve_optimizer_policy([LogicalParameter("projection", (4, 4))],
                                              {"projection": OptimizerChoice(optimizer)})
            spec = ParameterLayoutSpec("projection", (4, 4), 0, "dense_dp/0", state_names=states)
            plan = plan_bucket_layout((spec,), mesh.groups(), rank_stages={0: 0})
            parameter = ParameterDescription(plan.placements[0], optimizer=optimizer)
            model = TrainingDescription(mesh, (parameter,), ranks, (), device_type="cpu", layout_plan=plan,
                                        optimizer_policy=policy, include_field_map=True)
            report = compile_training_preview(model).to_dict()["metadata"]
            row = report["optimizer_policy"]["assignments"]["projection"]
            self.assertEqual((row["winner"], row["optimizer"]["kind"]), ("projection", kind))
            fields = reports[kind] = report["field_map"]
            self.assertEqual({a["state_name"] for a in fields["arenas"].values() if a["kind"] == "state"}, set(states))
        self.assertEqual(reports["adamw"]["parameters"]["projection"]["pieces"],
                         reports["muon"]["parameters"]["projection"]["pieces"])
        with self.assertRaisesRegex(ValueError, "state names"):
            replace(model, parameters=(replace(parameter, optimizer=OptimizerConfig(kind="adamw")),))

    def test_field_map_distinguishes_block_lifetimes_bucket_order_and_direct_arena_views(self):
        from tierweave.training import ParameterLayoutSpec
        from tierweave.training.planning import plan_bucket_layout

        mesh = ParallelMesh(2, 1)
        specs = [ParameterLayoutSpec(key, (4, 4), 0, "dense_dp/0", owner_rank=i, residency="streamed")
                 for i, key in enumerate(("a", "b"))]
        layout = plan_bucket_layout(specs, mesh.groups(), rank_stages={0: 0, 1: 0}, bucket_target_bytes=64)
        parameters = tuple(ParameterDescription(p, Residency.STREAMED) for p in layout.placements)
        signature = layout.signature
        for blocks in ((("a", "b"),), (("a",), ("b",))):
            calls = tuple(InvocationDescription(f"block{i}", keys) for i, keys in enumerate(blocks))
            ranks = tuple(RankDescription(rank, calls) for rank in range(2))
            model = TrainingDescription(mesh, parameters, ranks, (), layout_plan=layout, device_type="cpu")
            original = compile_training_preview(model).to_dict()
            self.assertNotIn("field_map", original["metadata"])
            preview = compile_training_preview(replace(model, include_field_map=True))
            document = json.loads(preview.to_json())
            self.assertEqual(document["ranks"], original["ranks"])
            self.assertEqual(document["metadata"]["bucket_layout_signature"], signature)
            report = document["metadata"]["field_map"]
            self.assertEqual([t["keys"] for t in report["transfers"]], [["a"], ["b"]])
            backing = layout.region("a", "backing")[0].id
            for i, key in enumerate(("a", "b")):
                row = report["parameters"][key]
                self.assertEqual(row["wire_offset"], 0)
                self.assertIn({"arena": backing, "offset": i * 16}, row["fields"])
                for token, op in (("reduce", "reduce"), ("publish", "broadcast")):
                    order = report["update_orders"][f"{token}/{row['bucket']}"]
                    for rank in document["ranks"]:
                        wire = next(item for item in rank["manifest"] if item["order"] == order)
                        self.assertEqual((wire["operation"], wire["root"]), (op, i))
            for rank in document["ranks"]:
                ids = {task["id"] for task in rank["tasks"]}
                for phase in ("f", "b"):
                    for action in ("load", "release"):
                        actual = {key for key in ids if key.startswith(f"step0/mb0/{phase}") and key.endswith("/" + action)}
                        self.assertEqual(actual, {f"step0/mb0/{phase}{i}/{action}" for i in range(len(blocks))})
        with self.assertRaisesRegex(ValueError, "layout_plan"):
            replace(description(), include_field_map=True)

    def test_optimizer_policy_reports_logical_names_and_checks_direct_recipes(self):
        model = description(1, microbatches=1, device_type="cpu")
        self.assertNotIn("optimizer_policy", compile_training_preview(model).to_dict()["metadata"])
        weight, other = model.parameters
        adam = OptimizerChoice(RuntimeOptimizerConfig(kind="adamw", bindings={"lr": "other.lr"}))
        policy = resolve_optimizer_policy(
            [LogicalParameter("stage0.weight", (4, 4)), LogicalParameter("global.other", (4, 4))],
            {"global.*": adam, "unused": adam}, default=OptimizerChoice(weight.optimizer))
        other = replace(other, optimizer=adam.optimizer, logical_shard=ParameterShard("global.other", (4, 4)))
        model = replace(model, parameters=(weight, other), optimizer_policy=policy)
        with self.assertRaisesRegex(ValueError, "Missing step control 'other.lr'"):
            compile_training_preview(model)
        model = replace(model, behavior=StepBehavior(runtime={"other.lr": StepField("float", 0.002)}))
        metadata = json.loads(compile_training_preview(model).to_json())["metadata"]
        self.assertEqual(metadata["step_behavior"]["runtime"]["other.lr"]["default"], 0.002)
        report = metadata["optimizer_policy"]
        self.assertEqual(report["logical_names"]["stage0.other"], "global.other")
        self.assertEqual(report["assignments"]["global.other"]["winner"], "global.*")
        self.assertEqual(report["assignments"]["global.other"]["optimizer"]["bindings"], {"lr": "other.lr"})
        self.assertEqual(report["unmatched"], ["unused"])
        with self.assertRaisesRegex(ValueError, "global.other.*stage0.other"):
            compile_training_preview(replace(model, parameters=(weight, replace(other, optimizer=weight.optimizer))))
        with self.assertRaisesRegex(ValueError, "local placement"):
            replace(other, logical_shard=ParameterShard("global.other", (8, 4)))

    def test_optimizer_policy_uses_global_shape_and_planned_units_for_managed_shards(self):
        from tests.optimizer_task_fixtures import fixture, plan

        parameters, groups, bindings = fixture(units=("qkv",))
        unit = OptimizerUnitLayout(0, 2)
        layout = plan(parameters, groups, bindings, optimizer_unit_layouts={"qkv": unit})
        ranks = tuple(RankDescription(r, (InvocationDescription("tp", (f"qkv/storage/{r}",)),)) for r in range(2))
        logical = LogicalParameter("qkv", (8, 4))
        policy = resolve_optimizer_policy([logical], {"qkv": OptimizerChoice(OptimizerConfig(), unit)})
        model = TrainingDescription(ParallelTopology(GroupRegistry(2, groups)),
            tuple(ParameterDescription(p) for p in layout.placements), ranks, (),
            layout_plan=layout, device_type="cpu", optimizer_policy=policy)
        report = compile_training_preview(model).to_dict()["metadata"]["optimizer_policy"]
        self.assertEqual(report["logical_names"], {"qkv/storage/0": "qkv", "qkv/storage/1": "qkv"})
        declared = tuple(replace(p, logical_shard=b.shard) for p, b in zip(model.parameters, bindings))
        meta = compile_training_preview(replace(model, parameters=declared, include_field_map=True)).to_dict()["metadata"]
        for parameter in meta["parameters"]:
            row = meta["field_map"]["parameters"][parameter["key"]]
            self.assertEqual(parameter["logical_shard"], row["logical_shard"])
            self.assertEqual(row["logical_shard"]["key"], "qkv")
        wrong = resolve_optimizer_policy([logical], {"qkv": OptimizerChoice(OptimizerConfig())})
        with self.assertRaisesRegex(ValueError, "qkv.*qkv/storage"):
            compile_training_preview(replace(model, optimizer_policy=wrong))

    def test_direct_shards_cannot_silently_split_a_matrix_update(self):
        model = description(1, microbatches=1, device_type="cpu")
        for kind in ("adamw", "muon"):
            optimizer = OptimizerConfig(kind=kind)
            policy = resolve_optimizer_policy([LogicalParameter("matrix", (8, 4))], {},
                                              default=OptimizerChoice(optimizer))
            parameters = tuple(replace(parameter, optimizer=optimizer,
                logical_shard=ParameterShard("matrix", (8, 4), 0, ((i * 4, i * 4 + 4),)))
                for i, parameter in enumerate(model.parameters))
            candidate = replace(model, parameters=parameters, optimizer_policy=policy)
            if kind == "muon":
                for declaration in (policy, None):
                    with self.assertRaisesRegex(ValueError, "matrix.*optimizer task.*stage0.weight"):
                        compile_training_preview(replace(candidate, optimizer_policy=declaration))
            else:
                report = compile_training_preview(candidate).to_dict()["metadata"]["optimizer_policy"]
                self.assertEqual(report["logical_names"], {"stage0.weight": "matrix", "stage0.other": "matrix"})
                other = replace(parameters[1], optimizer=replace(optimizer, lr=.003))
                with self.assertRaisesRegex(ValueError, "Conflicting optimizers.*matrix.*stage0.other"):
                    compile_training_preview(replace(model, parameters=(parameters[0], other)))

    def test_direct_shards_require_one_complete_nonoverlapping_parameter(self):
        model = description(1, microbatches=1, device_type="cpu")
        optimizer = OptimizerConfig(kind="adamw")
        for size, starts in ((8, (0, 0)), (12, (0, 8)), (4, (None, None))):
            shape = (size, 4)
            policy = resolve_optimizer_policy([LogicalParameter("matrix", shape)], {},
                                              default=OptimizerChoice(optimizer))
            parameters = tuple(replace(parameter, optimizer=optimizer, logical_shard=(
                ParameterShard("matrix", shape) if start is None else
                ParameterShard("matrix", shape, 0, ((start, start + 4),))))
                for parameter, start in zip(model.parameters, starts))
            for declaration in (policy, None):
                with self.subTest(size=size, policy=bool(declaration)), self.assertRaisesRegex(ValueError, "matrix.*cover"):
                    compile_training_preview(replace(model, parameters=parameters, optimizer_policy=declaration))

    def test_direct_shards_require_one_compute_dtype_even_without_field_inspection(self):
        from tierweave.training import ParameterLayoutSpec
        from tierweave.training.planning import plan_bucket_layout

        mesh = ParallelMesh(1, 1)
        specs = tuple(ParameterLayoutSpec(key, (4, 4), 0, "dense_dp/0", dtype=dtype,
                                           state_names=("first_moment", "second_moment"))
                      for key, dtype in (("a", "float32"), ("b", "bfloat16")))
        layout = plan_bucket_layout(specs, mesh.groups(), rank_stages={0: 0})
        parameters = tuple(ParameterDescription(p, optimizer=OptimizerConfig(kind="adamw"),
            logical_shard=ParameterShard("matrix", (8, 4), 0, ((i * 4, i * 4 + 4),)))
            for i, p in enumerate(layout.placements))
        ranks = (RankDescription(0, (InvocationDescription("block", ("a", "b")),)),)
        for plan, inspect in ((None, False), (layout, False), (layout, True)):
            model = TrainingDescription(mesh, parameters, ranks, (), device_type="cpu",
                                        layout_plan=plan, include_field_map=inspect)
            with self.subTest(layout=plan is not None, inspect=inspect), self.assertRaisesRegex(ValueError, "dtype.*matrix"):
                compile_training_preview(model)

    def test_cpu_and_cuda_previews_resolve_transport_without_torch_or_process_groups(self):
        original_compile, original_import = TrainingEngine.compile_step, builtins.__import__

        def no_torch(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("Transport selection in a preview must remain metadata-only")
            return original_import(name, *args, **kwargs)

        for device_type, backend in (("cpu", "gloo"), ("cuda", "nccl")):
            observed = []

            def capture(engine, *args, **kwargs):
                observed.append(engine.communicator.groups.backend)
                return original_compile(engine, *args, **kwargs)

            with self.subTest(device_type=device_type), patch("builtins.__import__", no_torch), \
                    patch.object(ProcessGroups, "create", side_effect=AssertionError("No process groups")), \
                    patch.object(TrainingEngine, "compile_step", capture):
                model = description(1, replicas=2, microbatches=1, device_type=device_type)
                compile_training_preview(model)
            self.assertEqual(observed, [backend] * model.mesh.world_size)

    def test_coalescing_preview_exposes_candidates_and_joint_pp_rewrite_certifies(self):
        from tierweave.compiler import describe_rank_graph, validate_joint_graphs
        from tierweave.training.engine.coalescing import agreed_batches, apply_batches

        model = description()
        original = TrainingEngine.compile_step
        for mode in ("safe", "ready"):
            plans, communicators = {}, {}

            def capture(engine, *args, **kwargs):
                plan = original(engine, *args, **kwargs)
                plans[engine.store.rank] = plan
                communicators[engine.store.rank] = engine.communicator
                return plan

            with self.subTest(mode=mode), patch.object(TrainingEngine, "compile_step", capture):
                payload = compile_training_preview(model, config=EngineConfig(coalescing_mode=mode)).to_dict()
                policy = payload["metadata"]["coalescing"]
                self.assertEqual(policy["selected"], "unresolved")
                self.assertFalse(policy["runtime_verified"])
                self.assertTrue(any(policy["candidates_by_rank"].values()))
                selected = agreed_batches(model.mesh,
                    {rank: plan.manifest for rank, plan in plans.items()},
                    {rank: plan.coalescing_candidates for rank, plan in plans.items()})
                self.assertEqual(any(selected.values()), mode == "ready")
                lowered = {rank: apply_batches(plan, selected[rank], communicators[rank])
                           for rank, plan in plans.items()}
                validate_joint_graphs(model.mesh,
                    {rank: describe_rank_graph(plan.graph) for rank, plan in lowered.items()},
                    {rank: plan.manifest for rank, plan in lowered.items()})
                for rank, plan in lowered.items():
                    self.assertIn(plan.result_id, plan.graph.tasks)
                    for call in plan.manifest:
                        if call.coalesced:
                            self.assertTrue(all(member.operation == "reduce" for member in call.coalesced))

    def test_pp_offload_preview_contains_only_inert_serializable_metadata(self):
        for stages, microbatches in ((1, 3), (2, 5), (4, 1), (4, 3)):
            with self.subTest(stages=stages, microbatches=microbatches):
                model = description(stages, microbatches=microbatches)
                preview = compile_training_preview(model)
                payload = preview.to_dict()
                self.assertEqual(json.loads(preview.to_json()), payload)
                self.assertEqual(len(payload["ranks"]), model.mesh.world_size)
                self.assertFalse(payload["metadata"]["runtime_verified"])
                self.assertTrue(payload["metadata"]["limitations"])
                for rank in payload["ranks"]:
                    stage = model.mesh.coordinates(rank["rank"])[1]
                    ids = {task["id"] for task in rank["tasks"]}
                    self.assertIn(f"pipeline.stage{stage}.mb0.forward", ids)
                    self.assertIn("step0/mb0/f0/load", ids)
                    self.assertIn("step0/mb0/b0/release", ids)
                    self.assertIn("step0/commit_fence", ids)
                    for parameter in model.parameters:
                        action = "adamw_apply" if parameter.optimizer.kind == "adamw" else "apply"
                        apply_id = f"step0/optimizer/{parameter.placement.key}/{action}"
                        self.assertEqual(apply_id in ids, parameter.placement.owner_rank == rank["rank"])
                pending = [payload]
                while pending:
                    value = pending.pop()
                    self.assertFalse(callable(value))
                    if isinstance(value, dict):
                        self.assertNotIn("action", value)
                        pending.extend(value.values())
                    elif isinstance(value, list):
                        pending.extend(value)
                    else:
                        self.assertIsInstance(value, (str, int, float, bool, type(None)))

    def test_same_compiler_is_used_without_importing_torch_or_creating_groups(self):
        model = description(4, microbatches=1)
        original_compile = TrainingEngine.compile_step
        original_import = builtins.__import__
        calls = []

        def checked_compile(engine, batches, loss_fn, **kwargs):
            calls.append((engine.store.rank, batches, loss_fn, kwargs))
            return original_compile(engine, batches, loss_fn, **kwargs)

        def no_torch(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("Offline CUDA preview must not import PyTorch")
            return original_import(name, *args, **kwargs)

        with patch.object(TrainingEngine, "compile_step", checked_compile), \
                patch.object(ProcessGroups, "create", side_effect=AssertionError("No process groups")), \
                patch("builtins.__import__", no_torch):
            compile_training_preview(model)
        self.assertEqual(len(calls), model.mesh.world_size)
        for rank, batches, loss_fn, arguments in calls:
            stage = model.mesh.coordinates(rank)[1]
            self.assertIs(arguments["capture_external_stream"], False)
            self.assertEqual(callable(loss_fn), stage == model.mesh.pp_degree - 1)
            for batch in batches:
                self.assertEqual(batch.input is None, stage != 0)
                self.assertEqual(batch.target is None, stage != model.mesh.pp_degree - 1)

    def test_resource_metadata_uses_real_state_counts_dtypes_and_admission_bound(self):
        preview = compile_training_preview(description(1), max_pinned_bytes=4096)
        payload = preview.to_dict()
        owner, replica = payload["metadata"]["resources"]
        # Two 4x4 FP16 backing tensors; FP32 master/gradients; one Muon
        # momentum tensor plus AdamW's first and second moment tensors.
        self.assertEqual(owner["cpu_backing_bytes"], 64)
        self.assertEqual(owner["cpu_owner_master_bytes"], 128)
        self.assertEqual(owner["cpu_owner_optimizer_state_bytes"], 192)
        self.assertEqual(owner["resident_compute_weight_bytes"], 32)
        self.assertEqual(owner["compute_gradient_bytes"], 128)
        self.assertEqual(owner["known_persistent_compute_bytes"], 160)
        self.assertEqual(owner["compiler_required_staging_bytes"], 704)
        self.assertEqual(replica["cpu_owner_master_bytes"], 0)
        self.assertEqual(replica["cpu_owner_optimizer_state_bytes"], 0)
        # Nonowners reserve weight/publication slots, never optimizer packets.
        self.assertEqual(replica["compiler_required_staging_bytes"], 192)
        for resource in (owner, replica):
            self.assertEqual(resource["pinned_staging_budget_bytes"], 4096)
            self.assertTrue(all(value is None for value in resource["unknown_bytes"].values()))
        with self.assertRaisesRegex(ValueError, "Pinned staging budget"):
            compile_training_preview(description(1), max_pinned_bytes=703)

    def test_effective_configuration_is_reported_and_plan_identity_is_stable(self):
        model = description(2)
        config = EngineConfig(prefetch_depth=1, optimizer_window=2, check_finite=False, max_grad_norm=0.5)
        first = compile_training_preview(model, config=config, max_pinned_bytes=8192)
        second = compile_training_preview(model, config=config, max_pinned_bytes=8192)
        self.assertEqual(first.plan_id, second.plan_id)
        self.assertEqual(first.to_dict()["configuration"], {
            "engine.prefetch_depth": 1,
            "engine.optimizer_window": 2,
            "engine.grad_transfer_window": 2,
            "engine.check_finite": False,
            "engine.max_grad_norm": 0.5,
            "engine.max_retained_bytes": None,
            "runtime.max_pinned_bytes": 8192,
        })
        changed = compile_training_preview(model, config=replace(config, prefetch_depth=2), max_pinned_bytes=8192)
        self.assertNotEqual(first.plan_id, changed.plan_id)

    def test_per_block_policy_reports_cache_and_saved_state_budget(self):
        model = description(1)
        model = replace(model, ranks=tuple(replace(rank, invocations=(
            replace(rank.invocations[0], activation_policy="retain", activation_bytes=128),
            replace(rank.invocations[1], activation_bytes=64),
        )) for rank in model.ranks))
        original_import = builtins.__import__

        def no_torch(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("Policy preview must not allocate tensors")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", no_torch):
            payload = compile_training_preview(model, config=EngineConfig(max_retained_bytes=224)).to_dict()
        for resource in payload["metadata"]["resources"]:
            memory = resource["retained_memory"]
            self.assertEqual(memory["retained_weight_bytes"], 32)
            self.assertEqual(memory["saved_activation_bytes"], 192)
            self.assertEqual(memory["required_retained_bytes"], 224)
            self.assertEqual(resource["transfer_slots"]["device"]["retained_weights"]["count"], 1)
            self.assertNotIn("saved_activations", resource["unknown_bytes"])
        for rank in payload["ranks"]:
            tasks = {task["id"]: task for task in rank["tasks"]}
            self.assertIn("step0/retained_weights/load", tasks["step0/mb0/f0/load"]["effective_dependencies"])
            self.assertNotIn("step0/mb0/f0/stage", tasks)
            self.assertNotIn("step0/mb0/b0/load", tasks)
            self.assertIn("step0/mb0/b1/load", tasks)
            self.assertNotIn("step0/mb0/b1/stage", tasks)
        with self.assertRaisesRegex(ValueError, "[Rr]etained"):
            compile_training_preview(model, config=EngineConfig(max_retained_bytes=223))

    def test_resident_retain_preview_reuses_the_forward_reader_without_staging(self):
        model = description(2, microbatches=2)
        ranks = tuple(replace(rank, invocations=(rank.invocations[0],
            replace(rank.invocations[1], activation_policy="retain"))) for rank in model.ranks)
        preview = compile_training_preview(replace(model, ranks=ranks)).to_dict()
        for rank in preview["ranks"]:
            tasks = {task["id"]: task for task in rank["tasks"]}
            for microbatch in range(2):
                prefix = f"step0/mb{microbatch}"
                self.assertIn(f"{prefix}/f0/stage", tasks)
                self.assertIn(f"{prefix}/f0/load", tasks)
                reader = f"{prefix}/f1/load"
                self.assertNotIn(f"{prefix}/f1/stage", tasks)
                self.assertIn(reader, tasks[f"{prefix}/f1"]["effective_dependencies"])
                self.assertIn(reader, tasks[f"{prefix}/b1"]["effective_dependencies"])
                self.assertNotIn(f"{prefix}/b1/load", tasks)
                release = tasks[f"{prefix}/b1/release"]["effective_dependencies"]
                self.assertTrue({reader, f"{prefix}/f1", f"{prefix}/b1"}.issubset(release))

    def test_unknown_saved_state_is_explicit_and_cannot_pass_a_budget(self):
        model = description(1)
        model = replace(model, ranks=tuple(replace(rank, invocations=tuple(
            replace(call, activation_policy="retain") for call in rank.invocations
        )) for rank in model.ranks))
        payload = compile_training_preview(model).to_dict()
        for resource in payload["metadata"]["resources"]:
            self.assertIsNone(resource["retained_memory"]["saved_activation_bytes"])
            self.assertIsNone(resource["retained_memory"]["required_retained_bytes"])
            self.assertIn("saved_activations", resource["unknown_bytes"])
        with self.assertRaisesRegex(ValueError, "activation_bytes"):
            compile_training_preview(model, config=EngineConfig(max_retained_bytes=1024))

    def test_activation_metadata_rejects_invalid_policies_and_byte_bounds(self):
        for keywords in ({"activation_policy": "automatic"}, {"activation_bytes": -1},
                         {"activation_bytes": True}, {"activation_bytes": 1.5}):
            with self.subTest(keywords=keywords), self.assertRaises(ValueError):
                InvocationDescription("bad", ("weight",), **keywords)

    def test_replica_membership_selects_dense_and_local_expert_keys(self):
        mesh = ParallelMesh(4, 2, 2)
        parameters = []
        ranks = []
        for stage in range(2):
            parameters.append(ParameterDescription(ParameterPlacement(
                f"dense{stage}", stage, f"dense_dp/{stage}", mesh.rank(0, stage, 0), (4, 4))))
            for local in range(2):
                parameters.append(ParameterDescription(ParameterPlacement(
                    f"expert{stage}.{local}", stage, f"expert_dp/{stage}/{local}",
                    mesh.rank(0, stage, local), (4, 4)), Residency.STREAMED))
        for rank in range(mesh.world_size):
            _, stage, local = mesh.coordinates(rank)
            ranks.append(RankDescription(rank, (InvocationDescription(
                "block", (f"dense{stage}", f"expert{stage}.{local}")),)))
        model = TrainingDescription(mesh, parameters, ranks, (TensorSpec((2, 4)),), microbatches=3)
        payload = compile_training_preview(model).to_dict()
        for resource in payload["metadata"]["resources"]:
            _, stage, local = mesh.coordinates(resource["rank"])
            self.assertEqual(set(resource["local_parameter_keys"]), {f"dense{stage}", f"expert{stage}.{local}"})

    def test_descriptors_snapshot_mutable_input_sequences(self):
        keys = ["stage0.weight", "stage0.other"]
        call = InvocationDescription("block", keys)
        keys.clear()
        self.assertEqual(call.parameter_keys, ("stage0.weight", "stage0.other"))
        model = description(1, replicas=1)
        ranks = [RankDescription(0, [call])]
        parameters = list(model.parameters)
        copied = TrainingDescription(model.mesh, parameters, ranks, [])
        parameters.clear()
        ranks.clear()
        self.assertEqual(len(copied.parameters), 2)
        self.assertEqual(len(copied.ranks), 1)

    def test_invalid_aliases_ranks_parameter_membership_and_registry_are_rejected(self):
        model = description(2)
        with self.assertRaisesRegex(ValueError, "unique parameter key"):
            InvocationDescription("alias", ("weight", "weight"))
        with self.assertRaisesRegex(ValueError, "exactly once"):
            replace(model, ranks=(model.ranks[0],) * model.mesh.world_size)
        with self.assertRaisesRegex(ValueError, "parameter uses differ"):
            bad = RankDescription(0, (InvocationDescription("unknown", ("missing",)),))
            replace(model, ranks=(bad, *model.ranks[1:]))
        with self.assertRaisesRegex(ValueError, "every global parameter"):
            replace(model, parameter_order=(model.parameters[0].placement.key,))
        with self.assertRaisesRegex(ValueError, "unique"):
            replace(model, parameters=(*model.parameters, model.parameters[0]))
        with self.assertRaisesRegex(ValueError, "span pipeline stages"):
            changed = replace(model.parameters[0], placement=replace(model.parameters[0].placement, group="world"))
            replace(model, parameters=(changed, *model.parameters[1:]))

    def test_optimizer_shape_and_primitive_types_are_validated(self):
        vector = ParameterPlacement("vector", 0, "dense_dp/0", 0, (4,))
        with self.assertRaisesRegex(ValueError, "complete matrices"):
            ParameterDescription(vector)
        ParameterDescription(vector, optimizer=OptimizerConfig(kind="adamw"))
        with self.assertRaises(TypeError):
            ParameterDescription(vector, residency="streamed", optimizer=OptimizerConfig(kind="adamw"))
        for invalid in (True, 0, -1, 2.5):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                compile_training_preview(description(1), max_pinned_bytes=invalid)
        for invalid in (True, -1, float("inf")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                InvocationDescription("invalid", (), forward_seconds=invalid)


if __name__ == "__main__":
    unittest.main()
