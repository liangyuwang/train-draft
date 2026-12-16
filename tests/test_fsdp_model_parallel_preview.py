"""Project per-invocation weight uses across overlapping replica and model groups."""
from dataclasses import replace
import unittest

from tierweave.core import FusedOpContract, GroupRegistry, GroupSpec, ParallelTopology, ParameterShard, SchedulingPolicy
from tierweave.training import (
    InvocationDescription, OptimizerConfig, ParameterDescription, ParameterLayoutSpec, RankDescription,
    TrainingDescription, compile_training_preview,
)
from tierweave.training.adapters.contracts import BlockCommunication, BlockPlan
from tierweave.training.planning import plan_bucket_layout


def _description(*, communicating=True, policy="recompute"):
    ranks = (0, 1, 2, 3)
    groups = [GroupSpec("dense", "replica", ranks)]
    specs, shards = [], {}
    fields = dict(master_weight_residency="device", optimizer_state_residency="device")
    options = dict(dtype="float32", state_names=("first_moment", "second_moment"), **fields)
    for i in range(2):
        groups.extend((GroupSpec(f"copies{i}", "replica", (i, i + 2)),
                       GroupSpec(f"tp{i}", "tensor", (2 * i, 2 * i + 1))))
        key = f"weight/tp/{i}"
        specs.append(ParameterLayoutSpec(key, (3, 2), 0, f"copies{i}", owner_rank=i, **options))
        shards[key] = ParameterShard("weight", (3, 4), 1, ((2 * i, 2 * i + 2),))
    for key in ("bias", "scale"):
        specs.append(ParameterLayoutSpec(key, (3,), 0, "dense", owner_rank=0, **options))
    mesh = ParallelTopology(GroupRegistry(4, tuple(groups)))
    layout = plan_bucket_layout(specs, mesh.groups(), rank_stages=dict.fromkeys(ranks, 0))
    params = tuple(ParameterDescription(p, optimizer=OptimizerConfig(kind="adamw"),
                                        logical_shard=shards.get(p.key), **fields) for p in layout.placements)

    def calls(rank):
        group = f"tp{rank // 2}"
        operations = BlockCommunication(
            forward=FusedOpContract("linear.forward", group, "3x2"),
            backward=FusedOpContract("linear.backward", group, "3x2"),
        ) if communicating else None
        keys = (f"weight/tp/{rank % 2}", "bias", "scale")
        return (InvocationDescription("linear", keys, activation_policy=policy, communication=operations),)

    return TrainingDescription(mesh, params, tuple(RankDescription(r, calls(r)) for r in ranks), (),
        layout_plan=layout, device_type="cpu", microbatches=2, include_field_map=True,
        scheduling=SchedulingPolicy({"communication_temporary_bytes": 256}))


def _preview(model):
    return compile_training_preview(model, optimizer_partition="sliced", weight_partition="sharded").to_dict()


class ShardedModulePreviewTests(unittest.TestCase):
    def test_overlapping_groups_follow_each_use_and_its_activation_policy(self):
        for policy in ("recompute", "retain"):
            report = _preview(_description(policy=policy))
            fields = report["metadata"]["field_map"]["parameters"]
            for rank in range(4):
                local = f"weight/tp/{rank % 2}"
                owners = fields[local]["owner_slices"]
                self.assertEqual([p["rank"] for p in owners], [rank % 2, rank % 2 + 2])
                self.assertEqual(fields[local]["logical_shard"]["key"], "weight")
                calls = report["ranks"][rank]["manifest"]
                per_batch = ["all_gather_into_tensor"] * 3 + ["fused"]
                if policy == "recompute":
                    per_batch += ["all_gather_into_tensor"] * 3
                per_batch += ["fused"] + ["reduce_scatter"] * 3
                operations = [c["operation"] for c in calls if c["group"] != "world"]
                self.assertEqual(operations, per_batch * 2)
                for call in calls:
                    if call["operation"] == "fused":
                        self.assertEqual(call["group"], f"tp{rank // 2}")
                    elif call["group"] != "world":
                        self.assertIn(call["group"], ("dense", f"copies{rank % 2}"))

    def test_without_block_communication_shards_still_follow_local_keys(self):
        report = _preview(_description(communicating=False))
        for rank in report["ranks"]:
            calls = [c for c in rank["manifest"] if c["operation"] == "reduce_scatter"]
            self.assertEqual(len(calls), 6)
            self.assertEqual({c["group"] for c in calls}, {"dense", f"copies{rank['rank'] % 2}"})

    def test_unique_experts_have_local_tasks_and_only_the_router_uses_shard_collectives(self):
        groups = (GroupSpec("router", "replica", (0, 1)), GroupSpec("ep", "ep", (0, 1)),
                  GroupSpec("lane0", "replica", (0,)), GroupSpec("lane1", "replica", (1,)))
        mesh = ParallelTopology(GroupRegistry(2, groups))
        fields = dict(master_weight_residency="device", optimizer_state_residency="device")
        specs = [ParameterLayoutSpec(key, (3, 2), 0, group, dtype="float32", owner_rank=owner,
                     state_names=("first_moment", "second_moment"), **fields)
                 for key, group, owner in (("gate", "router", 0), ("e0", "lane0", 0), ("e1", "lane1", 1))]
        layout = plan_bucket_layout(specs, groups, rank_stages={0: 0, 1: 0})
        params = tuple(ParameterDescription(p, optimizer=OptimizerConfig(kind="adamw"), **fields)
                       for p in layout.placements)
        ops = BlockCommunication(forward=FusedOpContract("dispatch", "ep", "moe"),
                                 backward=FusedOpContract("return", "ep", "moe"))
        ranks = tuple(RankDescription(i, (InvocationDescription("moe", ("gate", f"e{i}"), communication=ops),))
                      for i in range(2))
        result = _preview(TrainingDescription(mesh, params, ranks, (), layout_plan=layout, device_type="cpu",
            microbatches=1, scheduling=SchedulingPolicy({"communication_temporary_bytes": 256})))
        for i, rank in enumerate(result["ranks"]):
            key = result["metadata"]["fsdp"]["keys"][f"e{i}"]
            self.assertEqual(key["valid_elements_per_owner"], [6])
            self.assertEqual(key["implementations"], {})
            self.assertEqual(key["reduce_temporary_bytes"], 0)
            groups = [c["group"] for c in rank["manifest"] if c["group"] != "world"]
            self.assertEqual(groups, ["router", "ep", "router", "ep", "router"])

    def test_group_members_must_agree_on_order_even_for_equal_shapes(self):
        model = _description()
        last = model.ranks[-1]
        call = last.invocations[0]
        wrong = replace(call, parameter_keys=(call.parameter_keys[0], "scale", "bias"))
        with self.assertRaisesRegex(ValueError, "order|uses|keys"):
            _preview(replace(model, ranks=(*model.ranks[:-1], replace(last, invocations=(wrong,)))))

    def test_registry_keys_are_immutable_and_ordered(self):
        for keys in (("w", "w"), ["w"], ("",), "w"):
            with self.assertRaisesRegex(ValueError, "parameter_keys"):
                BlockPlan("linear", parameter_keys=keys)
        plan = BlockPlan("linear", parameter_keys=("bias", "scale"))
        self.assertNotEqual(plan.signature, replace(plan, parameter_keys=("scale", "bias")).signature)
