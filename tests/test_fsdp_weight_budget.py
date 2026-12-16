"""Rank-local admission for padded weight leases, independent of transfer scratch."""
from dataclasses import replace
import unittest

from tierweave.runtime import Communicator, ProcessGroups
from tierweave.training import (
    EngineConfig, Invocation, InvocationDescription, TrainingEngine, compile_training_preview, get_training_registry,
)
from tierweave.training.inspection.preview import _BlockMetadata, _NoExecution, _describe_store
from tierweave.training.planning import InvocationProfile, ShardedWeightPlanner
from tierweave.training.state.sliced import plan_optimizer_partition
from tests.test_fsdp_preview import preview
from tests.test_hsdp_preview import hybrid_mesh
from tests.test_sliced_preview import description


class ShardedWeightBudgetTests(unittest.TestCase):
    def test_option_is_nullable_and_only_applies_to_sharded_weights(self):
        name = "engine.max_sharded_weight_bytes"
        registry = get_training_registry()
        self.assertEqual(registry.get(name).scope, "rank")
        for value, expected in (("null", None), ("0", 0), ("128", 128)):
            self.assertEqual(registry.parse_args([f"--{name}", value]).resolved[name], expected)
        for value in (-1, True, 0.5):
            with self.assertRaises(ValueError):
                EngineConfig(max_sharded_weight_bytes=value)
        for partition in ("bucket", "sliced"):
            with self.assertRaisesRegex(ValueError, "max_sharded_weight_bytes requires weight_partition"):
                compile_training_preview(description((5, 3)), optimizer_partition=partition,
                                         config=EngineConfig(max_sharded_weight_bytes=128))

    def test_unequal_recompute_blocks_share_one_slot_while_tied_leases_add(self):
        model = description((1, 3), (5, 3), (3, 3))
        calls = (InvocationDescription("left", ("w0",), activation_policy="retain"),
                 InvocationDescription("right", ("w0",), activation_policy="retain"),
                 InvocationDescription("large", ("w1",)), InvocationDescription("small", ("w2",)))
        model = replace(model, ranks=tuple(replace(rank, invocations=calls) for rank in model.ranks))
        # Two FP32 leases of 4 elements plus one slot for max(16, 10), padded for two ranks.
        profiles = tuple(InvocationProfile(c.id, c.parameter_keys, 0, 0, activation_policy=c.activation_policy)
                         for c in calls)
        required = ShardedWeightPlanner(model.layout_plan).plan(profiles, rank=0).peak_live_weight_bytes
        self.assertEqual(required, 96)
        ordinary = preview(model)
        self.assertNotIn("engine.max_sharded_weight_bytes", ordinary["configuration"])
        result = preview(model, max_sharded_weight_bytes=required)
        self.assertEqual(result["configuration"]["engine.max_sharded_weight_bytes"], required)
        self.assertEqual(result["ranks"], ordinary["ranks"])
        for resource in result["metadata"]["resources"]:
            self.assertEqual(resource["required_sharded_weight_bytes"], required)
            self.assertGreater(resource["temporary_device_transfer_slot_capacity_bytes"], required)
        with self.assertRaisesRegex(ValueError, "rank 0.*96 bytes.*95 bytes"):
            preview(model, max_sharded_weight_bytes=required - 1)

    def test_hybrid_padding_uses_the_row_width(self):
        for degree, required in ((1, 20), (2, 24), (4, 32)):
            parent, hybrid, mesh = hybrid_mesh(degree)
            model = replace(description((1, 5), size=4), mesh=mesh)
            result = compile_training_preview(model, optimizer_partition="sliced", weight_partition="sharded",
                hybrid_groups={parent.name: hybrid}, config=EngineConfig(max_sharded_weight_bytes=required))
            for resource in result.to_dict()["metadata"]["resources"]:
                self.assertEqual(resource["required_sharded_weight_bytes"], required)

    def test_failed_phase_admission_leaves_its_name_and_reserved_slots_available(self):
        model = description((5, 3), (1, 3))
        plan = plan_optimizer_partition("sliced", model.layout_plan, weight_partition="sharded")
        store = _describe_store(model, 1, 0, plan)
        groups = ProcessGroups(model.mesh, 1, {group.name: None for group in model.mesh.groups()}, "gloo")
        joined = Invocation("joined", _BlockMetadata(("w0", "w1")))
        engine = TrainingEngine(store, (joined,), _NoExecution(), communicator=Communicator(groups),
                                scheduling=model.scheduling)
        with self.assertRaisesRegex(ValueError, "rank 1.*80 bytes.*64 bytes"):
            engine.register_phase("compact", config=EngineConfig(max_sharded_weight_bytes=64))
        split = tuple(Invocation(key, _BlockMetadata((key,))) for key in ("w0", "w1"))
        engine.register_phase("compact", split, config=EngineConfig(max_sharded_weight_bytes=64))
        self.assertEqual(engine.slot_layouts(phase="compact")[1]["sharded_weights"], ({"float32": 16}, 1))
        self.assertEqual(engine.slot_layouts()[1]["sharded_weights"], ({"float32": 20}, 1))
