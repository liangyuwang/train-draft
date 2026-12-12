"""Offline previews preserve component placement and gradient storage metadata."""
import builtins
from dataclasses import replace
import itertools
import unittest
from unittest.mock import patch

from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.state.ownership import ParameterPlacement
from tierweave.core import ParallelMesh, TensorSpec
from tierweave.training.planning.buckets import plan_bucket_layout
from tierweave.training import (
    EngineConfig, InvocationDescription, OptimizerConfig, ParameterDescription, RankDescription,
    TrainingDescription, compile_training_preview,
)


def description(*, master="cpu", state="cpu", gradient_dtype="float32", stages=1):
    mesh = ParallelMesh(stages * 2, 1, stages)
    specs = tuple(ParameterLayoutSpec(
        f"weight{stage}", (2, 2), stage, f"dense_dp/{stage}",
        owner_rank=mesh.rank(0, stage, 0), state_names=("first_moment", "second_moment"),
        master_weight_residency=master, optimizer_state_residency=state,
        grad_storage_dtype=gradient_dtype,
    ) for stage in range(stages))
    layout = plan_bucket_layout(specs, mesh.groups(),
        rank_stages={rank: mesh.coordinates(rank)[1] for rank in range(mesh.world_size)},
        bucket_target_bytes=1024, topology=mesh.topology)
    parameters = tuple(ParameterDescription(
        placement, optimizer=OptimizerConfig(kind="adamw"),
        master_weight_residency=master, optimizer_state_residency=state,
        grad_storage_dtype=gradient_dtype,
    ) for placement in layout.placements)
    ranks = tuple(RankDescription(rank, (InvocationDescription(
        "block", (f"weight{mesh.coordinates(rank)[1]}",)),)) for rank in range(mesh.world_size))
    return TrainingDescription(mesh, parameters, ranks,
                               tuple(TensorSpec((2, 2)) for _ in range(stages - 1)), layout_plan=layout)


class ComponentPreviewTests(unittest.TestCase):
    def test_optimizer_capacity_is_distinct_from_preallocated_device_storage(self):
        owner, replica = compile_training_preview(description()).to_dict()["metadata"]["resources"]
        # The owner receives four FP32 gradients per window slot. BF16
        # publication is the only device staging allocation on either rank.
        self.assertEqual(owner["transfer_slots"]["host"]["optimizer_gradient"]["element_capacity_by_dtype"],
                         {"float32": 4})
        self.assertNotIn("optimizer_gradient", replica["transfer_slots"]["host"])
        self.assertEqual(owner["temporary_device_transfer_slot_capacity_bytes"], 0)
        self.assertEqual(owner["preallocated_device_transfer_slot_bytes"], 16)
        self.assertEqual(owner["reserved_device_transfer_slot_bytes"], 16)
        self.assertEqual(replica["temporary_device_transfer_slot_capacity_bytes"], 0)
        self.assertEqual(replica["preallocated_device_transfer_slot_bytes"], 16)
        for resource in (owner, replica):
            self.assertEqual(resource["reserved_device_transfer_slot_bytes"],
                resource["preallocated_device_transfer_slot_bytes"]
                + resource["temporary_device_transfer_slot_capacity_bytes"])
            self.assertEqual(resource["transfer_slots"]["device"]["optimizer_in"]["allocation"],
                             "lease_scoped")
            self.assertEqual(resource["transfer_slots"]["device"]["optimizer_out"]["allocation"],
                             "lease_scoped")
            self.assertEqual(resource["transfer_slots"]["device"]["publication"]["allocation"],
                             "preallocated")
            self.assertEqual(resource["transfer_slots"]["host"]["optimizer_in"]["allocation"],
                             "preallocated")

    def test_temporary_component_scratch_does_not_hide_persistent_device_state(self):
        owner = compile_training_preview(description(master="device", state="device")).to_dict()[
            "metadata"]["resources"][0]
        self.assertEqual(owner["device_owner_master_bytes"], 16)
        self.assertEqual(owner["device_owner_optimizer_state_bytes"], 32)
        self.assertEqual(owner["known_persistent_compute_bytes"], 72)
        self.assertEqual(owner["temporary_device_transfer_slot_capacity_bytes"], 96)
        self.assertEqual(owner["transfer_slots"]["device"]["component_out"]["allocation"],
                         "lease_scoped")

    def test_owner_storage_is_attributed_to_actual_location_and_dtype(self):
        for master, state, dtype in itertools.product(
            ("cpu", "device"), ("cpu", "device"), ("float32", "bfloat16")
        ):
            with self.subTest(master=master, state=state, dtype=dtype):
                payload = compile_training_preview(description(
                    master=master, state=state, gradient_dtype=dtype)).to_dict()
                owner, replica = payload["metadata"]["resources"]
                self.assertEqual(owner["cpu_owner_master_bytes"], 16 if master == "cpu" else 0)
                self.assertEqual(owner["device_owner_master_bytes"], 16 if master == "device" else 0)
                self.assertEqual(owner["cpu_owner_optimizer_state_bytes"], 32 if state == "cpu" else 0)
                self.assertEqual(owner["device_owner_optimizer_state_bytes"], 32 if state == "device" else 0)
                gradient_bytes = 8 if dtype == "bfloat16" else 16
                for resource in (owner, replica):
                    self.assertEqual(resource["compute_gradient_bytes"], gradient_bytes)
                    self.assertEqual(resource["cpu_backing_bytes"], 8)
                self.assertEqual(owner["known_persistent_compute_bytes"], 8 + gradient_bytes +
                                 owner["device_owner_master_bytes"] + owner["device_owner_optimizer_state_bytes"])
                self.assertEqual(replica["known_persistent_compute_bytes"], 8 + gradient_bytes)
                for key in ("cpu_owner_master_bytes", "device_owner_master_bytes",
                            "cpu_owner_optimizer_state_bytes", "device_owner_optimizer_state_bytes"):
                    self.assertEqual(replica[key], 0)
                parameter = payload["metadata"]["parameters"][0]
                self.assertEqual((parameter["master_weight_residency"], parameter["optimizer_state_residency"],
                                  parameter["grad_storage_dtype"]), (master, state, dtype))

    def test_pp_preview_keeps_bf16_collectives_and_never_imports_torch(self):
        model = description(master="device", state="device", gradient_dtype="bfloat16", stages=2)
        original_import = builtins.__import__

        def no_torch(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("Component previews must remain metadata-only")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", no_torch):
            payload = compile_training_preview(model).to_dict()
        self.assertEqual(payload["validation"]["joint_graphs"], "passed")
        for rank in payload["ranks"]:
            reductions = [call for call in rank["manifest"] if call["operation"] == "reduce"]
            self.assertTrue(reductions)
            self.assertTrue(all(call["dtype"] == "bfloat16" for call in reductions))

    def test_device_arena_padding_is_included_in_resource_counts(self):
        model = description(master="device")
        master, _ = model.layout_plan.region("weight0", "master")
        layout = replace(model.layout_plan,
            buffers=tuple(replace(buffer, numel=8) if buffer.id == master.id else buffer
                          for buffer in model.layout_plan.buffers),
            state_bytes_by_rank={0: 64, 1: 0})
        owner = compile_training_preview(replace(model, layout_plan=layout)).to_dict()["metadata"]["resources"][0]
        self.assertEqual(owner["device_owner_master_bytes"], 32)
        self.assertEqual(owner["cpu_owner_master_bytes"], 0)
        self.assertEqual(owner["known_persistent_compute_bytes"], 8 + 16 + 32)

    def test_single_rank_cpu_gradient_can_describe_components_without_layout(self):
        model = TrainingDescription(ParallelMesh(1, 1), (ParameterDescription(
            ParameterPlacement("weight", 0, "dense_dp/0", 0, (2, 2)),
            optimizer=OptimizerConfig(kind="adamw"), gradient_residency="cpu",
            master_weight_residency="device", optimizer_state_residency="device"),),
            (RankDescription(0, (InvocationDescription("block", ("weight",)),)),), ())
        payload = compile_training_preview(model).to_dict()
        self.assertEqual(payload["metadata"]["communication_scope"], "local-no-collectives")
        resources = payload["metadata"]["resources"][0]
        self.assertEqual(resources["cpu_gradient_visible_bytes"], 16)
        self.assertEqual(resources["compute_gradient_bytes"], 0)
        self.assertEqual(resources["known_persistent_compute_bytes"], 8 + 16 + 32)
        self.assertEqual(resources["cpu_owner_master_bytes"], 0)
        self.assertEqual(resources["cpu_owner_optimizer_state_bytes"], 0)

    def test_mixed_pp_dp_gradients_certify_shared_publication_after_component_commit(self):
        mesh = ParallelMesh(4, 2, 2)
        for master, state in (("device", "cpu"), ("cpu", "device"), ("device", "device")):
            with self.subTest(master=master, state=state):
                specs = tuple(ParameterLayoutSpec(
                    f"stage{stage}.{gradient}", (2, 2), stage, f"dense_dp/{stage}",
                    owner_rank=mesh.rank(0, stage, 0), state_names=("first_moment", "second_moment"),
                    gradient_residency=gradient, master_weight_residency=master,
                    optimizer_state_residency=state,
                ) for stage in range(2) for gradient in ("cpu", "device"))
                layout = plan_bucket_layout(specs, mesh.groups(),
                    rank_stages={rank: mesh.coordinates(rank)[1] for rank in range(mesh.world_size)},
                    bucket_target_bytes=1024, topology=mesh.topology)
                by_key = {spec.key: spec for spec in specs}
                parameters = tuple(ParameterDescription(
                    placement, optimizer=OptimizerConfig(kind="adamw"),
                    gradient_residency=by_key[placement.key].gradient_residency,
                    master_weight_residency=master, optimizer_state_residency=state,
                ) for placement in layout.placements)
                ranks = tuple(RankDescription(rank, (InvocationDescription("block", tuple(
                    f"stage{mesh.coordinates(rank)[1]}.{gradient}" for gradient in ("cpu", "device")
                )),)) for rank in range(mesh.world_size))
                model = TrainingDescription(mesh, parameters, ranks, (TensorSpec((2, 2)),), layout_plan=layout)
                payload = compile_training_preview(model, config=EngineConfig(max_grad_norm=1.0)).to_dict()
                self.assertEqual(payload["validation"]["joint_graphs"], "passed")
                graphs = {rank["rank"]: {task["id"]: task for task in rank["tasks"]}
                          for rank in payload["ranks"]}
                for hierarchy in layout.hierarchies:
                    self.assertEqual(tuple(len(group.ranks) for group in hierarchy.local_groups), (2, 2))
                for rank in payload["ranks"]:
                    self.assertEqual({call["domain"] for call in rank["manifest"]
                                      if call["operation"] == "reduce"}, {"cpu", "device"})
                for bucket in layout.buckets:
                    if bucket.gradient_residency != "cpu":
                        continue
                    graph = graphs[bucket.owner_rank]

                    def ancestors(key):
                        found, pending = set(), list(graph[key]["effective_dependencies"])
                        while pending:
                            dependency = pending.pop()
                            if dependency not in found:
                                found.add(dependency)
                                pending.extend(graph[dependency]["effective_dependencies"])
                        return found

                    prefix = f"step0/optimizer/{bucket.id}"
                    committed = f"{prefix}/component_device_commit"
                    publication = f"step0/publish/{bucket.id}/cpu_broadcast"
                    self.assertIn("step0/accept_gradients", ancestors(committed))
                    self.assertIn("step0/mb0/b0/release", ancestors(committed))
                    self.assertIn(committed, ancestors(publication))
                    self.assertIn(f"{prefix}/component_apply", ancestors(publication))

    def test_pp_dense_and_expert_replica_groups_preserve_component_ownership_and_wire_dtypes(self):
        # Expert lanes identify distinct parameter shards; these metadata
        # blocks do not implement MoE token routing or all-to-all dispatch.
        mesh = ParallelMesh(4, 2, 2)
        specs = []
        for stage in range(2):
            specs.append(ParameterLayoutSpec(
                f"dense{stage}", (2, 2), stage, f"dense_dp/{stage}",
                owner_rank=mesh.rank(0, stage, 0), gradient_residency="cpu",
                state_names=("first_moment", "second_moment"),
                master_weight_residency="device", optimizer_state_residency="device"))
            for lane in range(2):
                specs.append(ParameterLayoutSpec(
                    f"expert{stage}.{lane}", (2, 2), stage, f"expert_dp/{stage}/{lane}",
                    owner_rank=mesh.rank(0, stage, lane), grad_storage_dtype="bfloat16",
                    state_names=("first_moment", "second_moment"),
                    master_weight_residency="device", optimizer_state_residency="device"))
        layout = plan_bucket_layout(specs, mesh.groups(),
            rank_stages={rank: mesh.coordinates(rank)[1] for rank in range(mesh.world_size)},
            bucket_target_bytes=1024, topology=mesh.topology)
        by_key = {spec.key: spec for spec in specs}
        parameters = tuple(ParameterDescription(
            placement, optimizer=OptimizerConfig(kind="adamw"),
            gradient_residency=by_key[placement.key].gradient_residency,
            grad_storage_dtype=by_key[placement.key].grad_storage_dtype,
            master_weight_residency="device", optimizer_state_residency="device",
        ) for placement in layout.placements)
        ranks = tuple(RankDescription(rank, (InvocationDescription("block", (
            f"dense{mesh.coordinates(rank)[1]}",
            f"expert{mesh.coordinates(rank)[1]}.{mesh.coordinates(rank)[2]}",
        )),)) for rank in range(mesh.world_size))
        model = TrainingDescription(mesh, parameters, ranks, (TensorSpec((2, 2)),), layout_plan=layout)
        payload = compile_training_preview(model, config=EngineConfig(max_grad_norm=1.0)).to_dict()
        self.assertEqual(payload["validation"]["joint_graphs"], "passed")
        groups = {group["name"]: group["ranks"] for group in payload["mesh"]["groups"]}
        resources = {resource["rank"]: resource for resource in payload["metadata"]["resources"]}
        statistics_orders = set()
        for rank in payload["ranks"]:
            replica, stage, lane = mesh.coordinates(rank["rank"])
            dense_group, expert_group = f"dense_dp/{stage}", f"expert_dp/{stage}/{lane}"
            self.assertEqual(len(groups[dense_group]), 4)
            self.assertEqual(len(groups[expert_group]), 2)
            resource = resources[rank["rank"]]
            self.assertEqual(set(resource["local_parameter_keys"]), {f"dense{stage}", f"expert{stage}.{lane}"})
            owned = 0 if replica else 2 if lane == 0 else 1
            self.assertEqual(resource["device_owner_master_bytes"], owned * 16)
            self.assertEqual(resource["device_owner_optimizer_state_bytes"], owned * 32)
            self.assertEqual(resource["cpu_owner_master_bytes"], 0)
            self.assertEqual(resource["cpu_owner_optimizer_state_bytes"], 0)
            self.assertEqual(resource["compute_gradient_bytes"], 8)
            self.assertEqual(resource["cpu_gradient_visible_bytes"], 16)
            commits = [task for task in rank["tasks"] if task["id"].endswith("/component_device_commit")]
            self.assertEqual(len(commits), owned)
            reductions = {(call["group"], call["domain"], call["dtype"], call["root"])
                          for call in rank["manifest"] if call["operation"] == "reduce"}
            self.assertEqual(reductions, {
                (dense_group, "cpu", "float32", mesh.rank(0, stage, 0)),
                (expert_group, "device", "bfloat16", mesh.rank(0, stage, lane)),
            })
            stats = [call for call in rank["manifest"] if call["group"] == "world"
                     and call["operation"] == "all_reduce_sum" and call["shape"] == [2]]
            self.assertEqual(len(stats), 1)
            self.assertEqual((stats[0]["domain"], stats[0]["dtype"]), ("cpu", "float32"))
            self.assertFalse(any(call["group"] == "world" and call["operation"] == "all_reduce_max"
                                 for call in rank["manifest"]))
            statistics_orders.add(stats[0]["order"])
            self.assertTrue(any(call["operation"] in {"send", "recv", "batch_p2p"}
                                for call in rank["manifest"]))
        self.assertEqual(len(statistics_orders), 1)

    def test_new_fields_affect_stable_plan_identity(self):
        baseline = compile_training_preview(description())
        for kwargs in ({"master": "device"}, {"state": "device"}, {"gradient_dtype": "bfloat16"}):
            with self.subTest(kwargs=kwargs):
                model = description(**kwargs)
                first, second = compile_training_preview(model), compile_training_preview(model)
                self.assertEqual(first.plan_id, second.plan_id)
                self.assertNotEqual(first.plan_id, baseline.plan_id)

    def test_missing_or_mismatched_explicit_layout_is_rejected(self):
        baseline = description()
        for field, value in (("master_weight_residency", "device"),
                             ("optimizer_state_residency", "device"),
                             ("grad_storage_dtype", "bfloat16")):
            with self.subTest(field=field):
                parameters = (replace(baseline.parameters[0], **{field: value}),)
                with self.assertRaisesRegex(ValueError, "Bucket layout"):
                    replace(baseline, parameters=parameters)
                with self.assertRaisesRegex(ValueError, "explicit layout_plan"):
                    replace(baseline, parameters=parameters, layout_plan=None)

    def test_invalid_component_descriptions_fail_before_compilation(self):
        parameter = description().parameters[0]
        for values in ({"master_weight_residency": "other"}, {"optimizer_state_residency": "other"},
                       {"grad_storage_dtype": "float16"},
                       {"grad_storage_dtype": "bfloat16", "gradient_residency": "cpu"}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                replace(parameter, **values)


if __name__ == "__main__":
    unittest.main()
